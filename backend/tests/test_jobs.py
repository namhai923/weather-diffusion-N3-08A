import io
import threading
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import verify as vf
import weather_gen as wg
from app.jobs import JobQueue, details_zoom
from app.main import app, get_models, get_verifier
from verify.adapters import Detection
from verify.source import describe_source
from weather_gen import progress


class OneCar:
    def detect(self, img):
        return [Detection((10.0, 100.0, 60.0, 150.0), "car", 0.9)]


class Judge:
    def agreement(self, img, target_text, baseline_text):
        return 0.8


class BrokenVerifier:
    def describe_source(self, original):
        return describe_source(original, None)

    def check(self, original, generated, weather, labels):
        raise RuntimeError("detector crashed")


@pytest.fixture(autouse=True)
def offline_api():
    app.dependency_overrides[get_models] = lambda: wg.Models.offline("disabled in tests")
    app.dependency_overrides[get_verifier] = lambda: vf.Verifier(OneCar(), Judge())
    yield
    app.dependency_overrides.clear()


@pytest.fixture
def client():
    return TestClient(app)


def jpeg_bytes(w=320, h=180):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 130, 140)).save(buf, format="JPEG")
    return buf.getvalue()


def start(client, **fields):
    return client.post(
        "/api/jobs",
        files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")},
        data={"precipitation": "80", **fields},
    )


def wait_until_finished(client, job_id, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish")


def test_preview_job_reports_every_step_and_returns_the_result(client):
    r = start(client)
    assert r.status_code == 202
    started = r.json()
    assert started["status"] in ("queued", "running")
    assert started["mode"] == "preview"

    job = wait_until_finished(client, started["id"])
    assert job["status"] == "done", job["error"]
    states = {s["id"]: s["state"] for s in job["steps"]}
    assert [s["id"] for s in job["steps"]][0] == "source"  # the step order is the server's
    assert states == {
        "source": "done",
        "depth": "done",
        "scene": "done",
        "controls": "done",
        "prompt": "done",
        "diffusion": "skipped",  # the preview never runs the model
        "physics": "done",
        "details": "done",
        "check": "done",
    }
    art = job["artifacts"]
    assert art["depth"] and art["canny"]  # base64 JPEG thumbnails
    Image.open(io.BytesIO(__import__("base64").b64decode(art["canny"]))).verify()
    assert "rain" in art["prompt"]["text"]
    assert art["prompt"]["strength"] is None  # preview: no diffusion strength
    assert len(art["prompt"]["work_size"]) == 2  # [w, h] diffusion would run at
    assert art["physics"]  # the picture with the weather on
    assert art["details"]  # the final picture
    assert job["result"]["meta"]["implementation"] == "E"
    assert art["source"]["method"] == "brightness"  # the fake judge cannot classify
    assert "segmentation" not in art  # offline models: no SegFormer, so no scene picture
    assert art["segmentation_error"] == "disabled in tests"
    assert job["eta_s"] is None
    # same body as POST /api/generate
    assert set(job["result"]) == {"image", "meta", "verification", "verification_error", "source"}
    assert job["result"]["verification"]["decision"] in ("pass", "review", "reject")


def test_details_zoom_shows_the_spot_that_changed_most():
    before = Image.new("RGB", (1280, 720), (90, 90, 90))
    after = before.copy()
    for x in range(900, 1000, 8):  # sharp stripes come back in one place
        after.paste((200, 200, 200), (x, 300, x + 4, 380))
    zoom = details_zoom(before, after)
    left, top, width = zoom["at"]
    assert left * 1280 <= 900 and (left + width) * 1280 >= 996
    assert top * 720 <= 300 and top * 720 + 144 >= 380
    assert zoom["before"] != zoom["after"]
    # the whole picture getting lighter is not a detail
    assert details_zoom(before, Image.new("RGB", (1280, 720), (140, 140, 140))) is None


def test_steps_that_do_not_run_are_skipped(client):
    job = wait_until_finished(client, start(client, verify="false").json()["id"])
    states = {s["id"]: s["state"] for s in job["steps"]}
    assert states["source"] == "skipped"  # a chosen time of day and no check: nothing to describe
    assert states["check"] == "skipped"
    assert states["physics"] == "done"


def test_unknown_job_is_404(client):
    assert client.get("/api/jobs/nope").status_code == 404


def test_bad_input_fails_before_a_job_exists(client):
    r = start(client, boxes="[[10, 20, 5, 40]]")
    assert r.status_code == 422
    r = start(client, use_diffusion="true")  # no GPU in tests
    assert r.status_code == 503


def test_a_crashing_check_still_returns_the_image(client):
    app.dependency_overrides[get_verifier] = lambda: BrokenVerifier()
    job = wait_until_finished(client, start(client).json()["id"])
    assert job["status"] == "done"
    assert job["result"]["image"]
    assert job["result"]["verification"] is None
    assert job["result"]["verification_error"] == "check failed: RuntimeError: detector crashed"


def test_a_failing_generation_marks_the_job_failed():
    jobs = JobQueue()

    def crash():
        raise RuntimeError("out of memory")

    job = jobs.submit(crash, mode="preview")
    deadline = time.monotonic() + 5
    while jobs.snapshot(job)["status"] in ("queued", "running") and time.monotonic() < deadline:
        time.sleep(0.01)
    snap = jobs.snapshot(job)
    assert snap["status"] == "failed"
    assert snap["error"] == "RuntimeError: out of memory"
    assert snap["result"] is None


def test_queued_jobs_wait_their_turn_with_an_estimate():
    jobs = JobQueue()
    release = threading.Event()
    first = jobs.submit(lambda: release.wait(5) and {"ok": 1}, mode="diffusion")
    second = jobs.submit(lambda: {"ok": 2}, mode="preview")
    deadline = time.monotonic() + 5
    while first.status != "running" and time.monotonic() < deadline:
        time.sleep(0.01)

    waiting = jobs.snapshot(second)
    assert waiting["status"] == "queued"
    assert waiting["queue_position"] == 1
    # the running diffusion job (~15 s typical) plus its own preview (~3 s)
    assert waiting["eta_s"] > 3
    assert jobs.snapshot(first)["steps"][0]["state"] == "running"

    release.set()
    while second.status != "done" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert second.result == {"ok": 2}
    assert jobs.snapshot(second)["queue_position"] is None


def test_progress_reports_reach_only_the_listening_thread():
    seen = []
    img = Image.new("RGB", (160, 90), (120, 130, 140))
    models = wg.Models.offline("disabled in tests")
    with progress.reporting(lambda step, data: seen.append(step)):
        wg.generate(img, wg.Weather(fog_density=60), use_diffusion=False, models=models)
    assert seen == ["depth", "scene", "prompt", "controls", "physics", "details"]

    seen.clear()
    wg.generate(img, wg.Weather(fog_density=60), use_diffusion=False, models=models)
    assert seen == [] and not progress.active()


def test_a_diffusion_step_reports_its_own_step_number():
    # runs without torch: step 2 of 30 makes no latent preview
    from types import SimpleNamespace

    from weather_gen.diffusion import _progress_callback

    seen = []
    with progress.reporting(lambda step, data: seen.append((step, data))):
        _progress_callback()(SimpleNamespace(_num_timesteps=30), 1, 0, {"latents": None})
    assert seen == [("diffusion", {"step": 2, "steps": 30})]


def test_diffusion_steps_are_reported_after_box_pinning():
    torch = pytest.importorskip("torch")  # GPU hosts only; CI has no torch
    from types import SimpleNamespace

    from weather_gen.diffusion import _progress_callback

    calls, seen = [], []

    def pin(p, step, timestep, tensors):
        calls.append(step)
        return tensors

    callback = _progress_callback(pin)
    pipe = SimpleNamespace(_num_timesteps=4)
    with progress.reporting(lambda step, data: seen.append(data)):
        for step in range(4):
            callback(pipe, step, 0, {"latents": torch.zeros(1, 4, 8, 8)})
    assert calls == [0, 1, 2, 3]
    assert [d["step"] for d in seen] == [1, 2, 3, 4]
    assert all(d["steps"] == 4 for d in seen)
    # a preview on the first step, every PREVIEW_EVERY steps and on the last one
    assert ["preview" in d for d in seen] == [True, False, False, True]
    assert seen[0]["preview"].size == (8, 8)


def test_scene_picture_paints_what_segmentation_found():
    from dataclasses import replace

    import numpy as np

    import weather_gen as wg
    from weather_gen.segmentation import colorize_segmentation

    img = Image.new("RGB", (8, 6), (200, 200, 200))
    empty = wg.SceneSegmentation.unavailable((8, 6), "no model")
    assert colorize_segmentation(empty, img) is None
    road = np.zeros((6, 8), dtype=np.uint8)
    road[4:, :] = 1
    seg = replace(empty, road_mask=road, error=None)
    picture = np.asarray(colorize_segmentation(seg, img))
    assert picture.shape == (6, 8, 3)
    assert tuple(picture[5, 0]) != tuple(picture[0, 0])  # road painted, the rest only dimmed
    assert picture[0, 0, 0] < 200  # dimmed
