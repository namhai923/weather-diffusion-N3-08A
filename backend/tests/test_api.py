import base64
import io
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import verify as vf
import weather_gen as wg
from app.main import app, get_models, get_verifier
from verify.adapters import Detection
from weather_gen.boxes import box_dict, box_slices, box_xyxy
from weather_gen.prompt import SCENE_ANCHORS, fit_tokens
from weather_gen.scene import _rain_prior


@pytest.fixture
def offline():
    """CI has no GPU and no model downloads: a depth ramp (far at the top, near at the
    bottom), no SegFormer (like a host where its download failed) and no diffusion."""
    return wg.Models.offline("disabled in tests")


class OneCar:
    """Detector stand-in: the same car on every image."""

    def detect(self, img):
        return [Detection((10.0, 100.0, 60.0, 150.0), "car", 0.9)]


class Judge:
    def agreement(self, img, target_text, baseline_text):
        return 0.8


@pytest.fixture
def verifier():
    return vf.Verifier(OneCar(), Judge())


@pytest.fixture(autouse=True)
def offline_api(offline, verifier):
    app.dependency_overrides[get_models] = lambda: offline
    app.dependency_overrides[get_verifier] = lambda: verifier
    yield
    app.dependency_overrides.clear()


class FailingDepth:
    """Depth adapter whose model cannot load (no torch, or no network)."""

    model_id = None

    def __init__(self, error):
        self.error = error

    def estimate(self, img, device=None, source_timeofday=None):
        raise self.error

    def release(self, device):
        pass


class TunnelSegmentation(wg.NoSegmentation):
    """Segmentation stand-in that classifies every image as a road tunnel."""

    def segment(self, img, *, daylight_source=False):
        return replace(super().segment(img, daylight_source=daylight_source), scene="tunnel")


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
    prompt, _, strength, _ = wg.build_prompt(wg.EditPlan.for_weather(w))
    assert "night" in prompt
    assert strength == pytest.approx(0.50)


def test_build_prompt_weather_words_first():
    # CLIP reads only 77 tokens and long prompts are cut from the end, so the target
    # condition must lead the prompt and the photo-style phrases come after it
    w = wg.Weather(cloudiness=80, precipitation=60, wetness=70, source_timeofday="daytime")
    prompt, negative, _, _ = wg.build_prompt(wg.EditPlan.for_weather(w).with_scene("city street"))
    assert prompt.index("rain") < prompt.index("dashcam")
    assert negative.startswith("dry road")


def test_night_to_day_prompt_keeps_scene_anchor_within_token_limit():
    w = wg.Weather(source_timeofday="night")
    plan = wg.EditPlan.for_weather(w).with_scene("city street")
    prompt, negative, _, _ = wg.build_prompt(plan)

    class WordTokenizer:
        def __call__(self, text):
            return type("T", (), {"input_ids": text.replace(",", " ").split()})()

    fitted_prompt, prompt_dropped = fit_tokens(WordTokenizer(), prompt)
    fitted_negative, negative_dropped = fit_tokens(WordTokenizer(), negative)

    assert len(WordTokenizer()(fitted_prompt).input_ids) <= 77
    assert len(WordTokenizer()(fitted_negative).input_ids) <= 77
    assert "bright sunny daytime, soft natural daylight with gentle shadows, street lights off" in fitted_prompt
    assert SCENE_ANCHORS["city street"] in fitted_prompt
    assert "changed buildings, open countryside, dirt road, forest" in fitted_negative
    assert "bright sunny daytime, soft natural daylight with gentle shadows, street lights off" not in prompt_dropped
    assert SCENE_ANCHORS["city street"] not in prompt_dropped
    assert "changed buildings, open countryside, dirt road, forest" not in negative_dropped


def test_fit_tokens_drops_whole_phrases_from_the_end():
    class WordTokenizer:  # one token per word, like a tiny CLIP tokenizer
        def __call__(self, text):
            return type("T", (), {"input_ids": text.replace(",", " ").split()})()

    text, dropped = fit_tokens(WordTokenizer(), "rain falling, wet road, sharp photo", max_len=4)
    assert text == "rain falling, wet road"
    assert dropped == ["sharp photo"]


def test_rain_prior_leaves_boxes_untouched_by_reflections():
    h, w = 120, 200
    px = np.full((h, w, 3), 150, np.float32)
    px[: h // 2] = (120, 160, 220)
    road = np.zeros((h, w), np.uint8)
    road[h // 2 :] = 1
    seg = replace(wg.SceneSegmentation.unavailable((w, h), "test"), road_mask=road)
    out, wet_road = _rain_prior(px, wg.Weather(precipitation=70), seg, [(120, 70, 160, 110)])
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


class NightRainClip(Judge):
    """CLIP stand-in: every photo looks like a rainy night."""

    def classify(self, img, texts):
        n = len(texts)
        best = 2  # "night" among the 3 times, "rainy" among the 5 weathers
        return [0.8 if k == best else 0.2 / (n - 1) for k in range(n)]


def test_auto_source_time_uses_the_clip_detection(client):
    app.dependency_overrides[get_verifier] = lambda: vf.Verifier(OneCar(), NightRainClip())
    r = client.post(
        "/api/generate",
        files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
        data={"source_timeofday": "auto", "use_diffusion": "false"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["meta"]["source_timeofday"] == "night"
    src = body["source"]
    assert src["method"] == "clip" and src["timeofday"] == "night" and src["weather"] == "rainy"
    assert src["used_timeofday"] == "night" and src["not_clear"] is True
    assert src["timeofday_scores"]["night"] == 0.8


def test_a_chosen_source_time_wins_over_the_detection(client):
    app.dependency_overrides[get_verifier] = lambda: vf.Verifier(OneCar(), NightRainClip())
    r = client.post(
        "/api/generate",
        files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
        data={"source_timeofday": "daytime", "use_diffusion": "false"},
    )
    body = r.json()
    assert body["meta"]["source_timeofday"] == "daytime"
    assert body["source"]["timeofday"] == "night"  # still reported, e.g. for a warning
    assert body["source"]["used_timeofday"] == "daytime"


def test_no_source_description_without_verify_or_auto(client):
    r = client.post(
        "/api/generate",
        files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
        data={"verify": "false", "use_diffusion": "false"},
    )
    assert r.json()["source"] is None


def test_auto_falls_back_to_brightness_without_clip(client):
    r = client.post(
        "/api/generate",
        files={"image": ("a.jpg", jpeg_bytes(color=(10, 10, 12)), "image/jpeg")},
        data={"source_timeofday": "auto", "use_diffusion": "false"},
    )
    src = r.json()["source"]
    assert src["method"] == "brightness" and src["weather"] is None
    assert src["timeofday"] == "night" == r.json()["meta"]["source_timeofday"]


def test_rejects_unknown_source_timeofday(client):
    r = client.post(
        "/api/generate",
        files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
        data={"source_timeofday": "noon"},
    )
    assert r.status_code == 422


def test_physics_only_runs_without_torch(offline):
    models = replace(offline, depth=FailingDepth(ImportError("No module named 'torch'")))
    img = Image.new("RGB", (160, 90), (120, 130, 140))
    out, meta = wg.generate(img, wg.Weather(fog_density=50), use_diffusion=False, models=models)
    assert out.size == img.size
    assert meta["depth_source"] == "ramp"
    assert meta["used_depth"] is False
    assert meta["segmentation"] is False
    assert meta["segmentation_error"] == "disabled in tests"
    assert meta["strength"] is None  # no diffusion ran
    assert meta["box_pin"] is False
    with pytest.raises(RuntimeError, match="torch"):
        wg.generate(img, wg.Weather(fog_density=50), use_diffusion=True, models=models)


def test_segmentation_failure_is_not_retried():
    calls = []

    def offline_build():
        calls.append(1)
        raise OSError("network unreachable")

    seg = wg.SegFormer(build=offline_build)
    with pytest.raises(OSError):
        seg.load()
    for _ in range(2):  # later calls fail fast with the remembered error
        with pytest.raises(wg.SegModelUnavailable, match="network unreachable"):
            seg.load()
    assert len(calls) == 1
    # segment() still answers, with empty masks and the reason
    scene = seg.segment(Image.new("RGB", (32, 18)))
    assert not scene.available and "network unreachable" in scene.error
    assert scene.road_mask.shape == (18, 32) and scene.vehicle_mask is None and scene.scene is None


def test_preview_falls_back_to_ramp_when_depth_model_is_offline(offline):
    models = replace(offline, depth=FailingDepth(OSError("couldn't connect to huggingface.co")))
    img = Image.new("RGB", (160, 90), (120, 130, 140))
    _, meta = wg.generate(img, wg.Weather(fog_density=50), use_diffusion=False, models=models)
    assert meta["depth_source"] == "ramp"
    assert "huggingface" in meta["depth_error"]
    with pytest.raises(OSError):
        wg.generate(img, wg.Weather(fog_density=50), use_diffusion=True, models=models)


def test_offline_models_never_run_diffusion(offline):
    img = Image.new("RGB", (160, 90), (120, 130, 140))
    with pytest.raises(RuntimeError, match="no diffusion model"):
        wg.generate(img, wg.Weather(fog_density=50), use_diffusion=True, models=offline)


def test_weather_defaults_to_clear_day_source():
    assert wg.Weather().source_timeofday == "daytime"
    assert wg.EditPlan.for_weather(wg.Weather(sun_altitude_angle=-30)).day_to_night


@pytest.mark.parametrize(
    ("source", "altitude", "path"),
    [
        ("daytime", 45, "same_time"),
        ("daytime", -30, "day_to_night"),
        ("daytime", -5, "day_to_dusk"),
        ("night", 45, "night_to_day"),
        ("night", -5, "time_change"),
        ("dawn/dusk", 45, "time_change"),
        (None, 45, "same_time"),  # unresolved source: no change of time
    ],
)
def test_edit_plan_path(source, altitude, path):
    plan = wg.EditPlan.for_weather(wg.Weather(sun_altitude_angle=altitude, source_timeofday=source))
    assert plan.path == path


def test_edit_plan_flags():
    winter = wg.EditPlan.for_weather(wg.Weather(snow=60))
    assert winter.winter and winter.snow_cover and winter.locks_scene
    assert winter.with_scene("highway").prompt_scene == "highway"
    tunnel = winter.with_scene("tunnel")
    assert tunnel.tunnel and not tunnel.snow_cover
    # cloudiness alone triggers the overcast sky grade but not the heavy-weather prompt
    cloudy = wg.EditPlan.for_weather(wg.Weather(cloudiness=60))
    assert cloudy.heavy_day_weather and not cloudy.heavy_weather
    night_to_day = wg.EditPlan.for_weather(wg.Weather(snow=60, source_timeofday="night"))
    assert not night_to_day.winter and night_to_day.prompt_scene is None


def test_generate_accepts_boxes(client):
    r = client.post(
        "/api/generate",
        files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
        data={"precipitation": 60, "boxes": "[[10, 100, 60, 150], [200, 90, 260, 140]]"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["meta"]["box_pin_large"] is None  # preview: nothing pinned


def test_generate_returns_the_verification(client):
    r = client.post(
        "/api/generate",
        files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
        data={
            "precipitation": 30,
            "boxes": '[{"box": [10, 100, 60, 150], "category": "car"}, [200, 90, 260, 140]]',
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    ver = body["verification"]
    assert body["verification_error"] is None
    assert ver["label_source"] == "labels" and ver["gt_boxes"] == 2 and ver["checkable"] == 1
    assert ver["decision"] == "pass" and ver["reasons"] == []
    assert ver["target_text"] == "a photo of a street in the rain"
    assert ver["objects"][0]["box"] == [10, 100, 60, 150]


def test_verification_without_categories_uses_the_detector(client):
    r = client.post(
        "/api/generate",
        files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
        data={"boxes": "[[10, 100, 60, 150]]"},  # clear day: no weather to check
    )
    ver = r.json()["verification"]
    assert ver["label_source"] == "detector" and ver["decision"] == "review"
    assert ver["reasons"] == ["weather not checked: no weather or time-of-day change to check"]


def test_image_is_returned_when_the_check_cannot_run(client):
    class NoYolo:
        def detect(self, img):
            raise ImportError("No module named 'ultralytics'")

    app.dependency_overrides[get_verifier] = lambda: vf.Verifier(NoYolo())
    r = client.post(
        "/api/generate", files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")}, data={}
    )
    assert r.status_code == 200 and r.json()["image"]
    assert r.json()["verification"] is None
    assert "ultralytics" in r.json()["verification_error"]
    r = client.post(
        "/api/generate",
        files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
        data={"verify": "false"},
    )
    assert r.json()["verification_error"] == "not requested (verify=false)"


@pytest.mark.parametrize(
    "boxes",
    [
        '[{"box": [1, 2, 3, 4], "category": 5}]',  # category must be text
        '[{"category": "car"}]',  # no box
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
    assert box_xyxy((1, 2, 3, 4)) == box_xyxy(bdd) == (1.0, 2.0, 3.0, 4.0)
    assert box_dict({"category": "car"}) == {}


def test_box_slices_round_outward_pad_and_clip():
    shape = (100, 200)
    rows, cols = box_slices((10.4, 20.6, 30.2, 40.9), shape)
    assert (rows.start, rows.stop, cols.start, cols.stop) == (20, 41, 10, 31)
    rows, cols = box_slices((1, 1, 199.5, 99.5), shape, pad=4)
    assert (rows.start, rows.stop, cols.start, cols.stop) == (0, 100, 0, 200)
    rows, cols = box_slices((10, 20, 30, 40), shape, scale=(0.5, 0.5))
    assert (rows.start, rows.stop, cols.start, cols.stop) == (10, 20, 5, 15)
    assert box_slices((50, 50, 50, 60), shape) is None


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


def test_preview_meta_says_why_nothing_was_pinned(offline):
    img = Image.new("RGB", (160, 90), (120, 130, 140))
    _, meta = wg.generate(
        img,
        wg.Weather(fog_density=40),
        use_diffusion=False,
        protected_boxes=[(10, 10, 50, 50)],
        models=offline,
    )
    assert meta["box_pin"] is False
    assert meta["box_pin_skipped"] == "no diffusion"
    assert meta["work_resolution"] is None
    assert meta["snow_skipped"] is None


def test_tunnel_scene_skips_snow_and_says_so(offline):
    models = replace(offline, segmentation=TunnelSegmentation("disabled in tests"))
    img = Image.new("RGB", (160, 90), (120, 130, 140))
    out, meta = wg.generate(img, wg.Weather(snow=60), use_diffusion=False, models=models)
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
def test_preview_meta_reports_sun_shading_actually_applied(weather, applied, offline):
    img = Image.new("RGB", (160, 90), (120, 130, 140))
    _, meta = wg.generate(img, wg.Weather(**weather), use_diffusion=False, models=offline)
    assert meta["sun_shading"] == pytest.approx(applied)
