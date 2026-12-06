import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import weather_gen as wg
from app.main import app


@pytest.fixture(autouse=True)
def fake_depth(monkeypatch):
    """CI has no GPU and no model downloads: replace the depth model with a ramp
    (far at the top, near at the bottom)."""

    def ramp(img, device=None, source_timeofday=None):
        return wg._ramp_disparity(img.size)

    monkeypatch.setattr(wg, "estimate_disparity", ramp)
    # No network in tests: behave like a host where the SegFormer download failed.
    monkeypatch.setattr(wg, "_seg_model", None)
    monkeypatch.setattr(wg, "_seg_model_error", "disabled in tests")


@pytest.fixture
def client():
    return TestClient(app)


def jpeg_bytes(w=320, h=180, color=(120, 130, 140)):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="JPEG")
    return buf.getvalue()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_generate_physics_only_keeps_size(client):
    r = client.post(
        "/api/generate",
        files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
        data={"fog_density": 60, "precipitation": 50, "use_diffusion": "false"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    out = Image.open(io.BytesIO(base64.b64decode(body["image"])))
    assert out.size == (320, 180)  # same size -> original boxes stay valid
    assert body["meta"]["fog_density"] == 60
    assert body["meta"]["used_diffusion"] is False


def test_rejects_out_of_range(client):
    r = client.post(
        "/api/generate",
        files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
        data={"cloudiness": 150},
    )
    assert r.status_code == 422


def test_rejects_non_image(client):
    r = client.post("/api/generate", files={"image": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_fog_brightens_far_pixels():
    img = np.full((100, 100, 3), 20, np.uint8)
    dist = np.tile(np.linspace(0, 1, 100, dtype=np.float32)[:, None], (1, 100))
    out = wg.apply_fog(img, dist, fog_density=80)
    assert out[0].mean() < out[-1].mean()  # row 0 near (dist 0), last row far


def test_build_prompt_night():
    w = wg.Weather(sun_altitude_angle=-30, source_timeofday="daytime")
    prompt, _, strength, _ = wg.build_prompt(w)
    assert "night" in prompt
    assert strength == pytest.approx(0.50)


def test_build_prompt_weather_words_first():
    # CLIP reads only 77 tokens and long prompts are cut from the end, so the target
    # condition must lead the prompt and the photo-style phrases come after it
    w = wg.Weather(cloudiness=80, precipitation=60, wetness=70, source_timeofday="daytime")
    prompt, negative, _, _ = wg.build_prompt(w, scene="city street")
    assert prompt.index("rain") < prompt.index("dashcam")
    assert negative.startswith("dry road")


def test_fit_tokens_drops_whole_phrases_from_the_end():
    class WordTokenizer:  # one token per word, like a tiny CLIP tokenizer
        def __call__(self, text):
            return type("T", (), {"input_ids": text.replace(",", " ").split()})()

    text, dropped = wg._fit_tokens(
        WordTokenizer(), "rain falling, wet road, sharp photo", max_len=4
    )
    assert text == "rain falling, wet road"
    assert dropped == ["sharp photo"]


def test_rain_prior_leaves_boxes_untouched_by_reflections():
    h, w = 120, 200
    px = np.full((h, w, 3), 150, np.float32)
    px[: h // 2] = (120, 160, 220)
    road = np.zeros((h, w), np.uint8)
    road[h // 2 :] = 1
    seg = {"road_mask": road, "fg_object_mask": np.zeros((h, w), np.uint8)}
    out, wet_road = wg._rain_prior(px, wg.Weather(precipitation=70), seg, [(120, 70, 160, 110)])
    assert wet_road
    box = out[75:105, 125:155]
    assert np.allclose(box, box[0, 0])  # only the uniform colour grade inside the box
    assert out[h // 2 :].mean() < px[h // 2 :].mean()  # wet road is darker


def test_generate_accepts_snow(client):
    r = client.post(
        "/api/generate",
        files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
        data={"snow": 60, "cloudiness": 80, "use_diffusion": "false"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["meta"]["snow"] == 60


def test_source_timeofday_is_passed_through(client):
    r = client.post(
        "/api/generate",
        files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
        data={"source_timeofday": "night", "use_diffusion": "false"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["meta"]["source_timeofday"] == "night"


def test_rejects_unknown_source_timeofday(client):
    r = client.post(
        "/api/generate",
        files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
        data={"source_timeofday": "noon"},
    )
    assert r.status_code == 422


def test_physics_only_runs_without_torch(monkeypatch):
    def no_torch(*args, **kwargs):
        raise ImportError("No module named 'torch'")

    monkeypatch.setattr(wg, "estimate_disparity", no_torch)
    img = Image.new("RGB", (160, 90), (120, 130, 140))
    out, meta = wg.generate(img, wg.Weather(fog_density=50), use_diffusion=False)
    assert out.size == img.size
    assert meta["depth_source"] == "ramp"
    assert meta["used_depth"] is False
    assert meta["segmentation"] is False
    assert meta["segmentation_error"] == "disabled in tests"
    assert meta["strength"] is None  # no diffusion ran
    assert meta["box_pin"] is False
    with pytest.raises(RuntimeError, match="torch"):
        wg.generate(img, wg.Weather(fog_density=50), use_diffusion=True)


def test_segmentation_failure_is_not_retried(monkeypatch):
    calls = []

    def offline():
        calls.append(1)
        raise OSError("network unreachable")

    monkeypatch.setattr(wg, "_seg_model", None)
    monkeypatch.setattr(wg, "_seg_model_error", None)
    monkeypatch.setattr(wg, "_build_seg_model", offline)
    with pytest.raises(OSError):
        wg._load_seg_model()
    for _ in range(2):  # later calls fail fast with the remembered error
        with pytest.raises(wg.SegModelUnavailable, match="network unreachable"):
            wg._load_seg_model()
    assert len(calls) == 1


def test_preview_falls_back_to_ramp_when_depth_model_is_offline(monkeypatch):
    def offline(*args, **kwargs):
        raise OSError("couldn't connect to huggingface.co")

    monkeypatch.setattr(wg, "estimate_disparity", offline)
    img = Image.new("RGB", (160, 90), (120, 130, 140))
    _, meta = wg.generate(img, wg.Weather(fog_density=50), use_diffusion=False)
    assert meta["depth_source"] == "ramp"
    assert "huggingface" in meta["depth_error"]
    with pytest.raises(OSError):
        wg.generate(img, wg.Weather(fog_density=50), use_diffusion=True)


def test_weather_defaults_to_clear_day_source():
    assert wg.Weather().source_timeofday == "daytime"
    assert wg.Weather(sun_altitude_angle=-30).day_to_night


def test_generate_accepts_boxes(client):
    r = client.post(
        "/api/generate",
        files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
        data={"precipitation": 60, "boxes": "[[10, 100, 60, 150], [200, 90, 260, 140]]"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["meta"]["box_pin_large"] is None  # preview: nothing pinned


@pytest.mark.parametrize(
    "boxes",
    [
        "[[1, 2, 3]]",
        "not json",
        "[[60, 100, 10, 150]]",  # x2 < x1 (swapped corners)
        "[[10, 100, 60, 100]]",  # zero height
        "[[400, 10, 450, 50]]",  # outside the 320x180 image
    ],
)
def test_rejects_bad_boxes(client, boxes):
    r = client.post(
        "/api/generate",
        files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
        data={"boxes": boxes},
    )
    assert r.status_code == 422


def test_tuple_and_bdd_boxes_parse_the_same():
    bdd = {"category": "car", "box2d": {"x1": 1, "y1": 2, "x2": 3, "y2": 4}}
    assert wg._box_xyxy((1, 2, 3, 4)) == wg._box_xyxy(bdd) == (1.0, 2.0, 3.0, 4.0)
    assert wg._box_dict({"category": "car"}) == {}


def test_box_slices_round_outward_pad_and_clip():
    shape = (100, 200)
    rows, cols = wg._box_slices((10.4, 20.6, 30.2, 40.9), shape)
    assert (rows.start, rows.stop, cols.start, cols.stop) == (20, 41, 10, 31)
    rows, cols = wg._box_slices((1, 1, 199.5, 99.5), shape, pad=4)
    assert (rows.start, rows.stop, cols.start, cols.stop) == (0, 100, 0, 200)
    rows, cols = wg._box_slices((10, 20, 30, 40), shape, scale=(0.5, 0.5))
    assert (rows.start, rows.stop, cols.start, cols.stop) == (10, 20, 5, 15)
    assert wg._box_slices((50, 50, 50, 60), shape) is None


def test_generations_run_one_at_a_time(client, monkeypatch):
    import threading
    import time

    running, peak = [0], [0]
    real_generate = wg.generate

    def tracked(*args, **kwargs):
        running[0] += 1
        peak[0] = max(peak[0], running[0])
        time.sleep(0.05)
        try:
            return real_generate(*args, **kwargs)
        finally:
            running[0] -= 1

    monkeypatch.setattr(wg, "generate", tracked)

    def post():
        r = client.post(
            "/api/generate",
            files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
            data={"fog_density": 40},
        )
        assert r.status_code == 200

    threads = [threading.Thread(target=post) for _ in range(3)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert peak[0] == 1


def test_preview_meta_says_why_nothing_was_pinned():
    img = Image.new("RGB", (160, 90), (120, 130, 140))
    _, meta = wg.generate(
        img, wg.Weather(fog_density=40), use_diffusion=False, protected_boxes=[(10, 10, 50, 50)]
    )
    assert meta["box_pin"] is False
    assert meta["box_pin_skipped"] == "no diffusion"
    assert meta["work_resolution"] is None
    assert meta["snow_skipped"] is None


def test_tunnel_scene_skips_snow_and_says_so(monkeypatch):
    real = wg._segment_scene_ade20k

    def tunnel(img, **kwargs):
        seg = real(img, **kwargs)
        return {**seg, "scene": "tunnel"}

    monkeypatch.setattr(wg, "_segment_scene_ade20k", tunnel)
    img = Image.new("RGB", (160, 90), (120, 130, 140))
    out, meta = wg.generate(img, wg.Weather(snow=60), use_diffusion=False)
    assert meta["scene"] == "tunnel"
    assert meta["snow_skipped"] == "tunnel"


@pytest.mark.parametrize(
    ("weather", "applied"),
    [
        (dict(sun_altitude_angle=45), 0.22),
        (dict(sun_altitude_angle=-30), 0.0),  # night: no sun
        (dict(cloudiness=100, precipitation=100), 0.0),  # too weak to apply
    ],
)
def test_preview_meta_reports_sun_shading_actually_applied(weather, applied):
    img = Image.new("RGB", (160, 90), (120, 130, 140))
    _, meta = wg.generate(img, wg.Weather(**weather), use_diffusion=False)
    assert meta["sun_shading"] == pytest.approx(applied)
