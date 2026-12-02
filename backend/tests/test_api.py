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

    def ramp(img, device=None):
        w, h = img.size
        return np.tile(np.linspace(0, 1, h, dtype=np.float32)[:, None], (1, w))

    monkeypatch.setattr(wg, "estimate_disparity", ramp)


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
    prompt, _, strength, _ = wg.build_prompt(wg.Weather(sun_altitude_angle=-30))
    assert "night" in prompt
    assert strength == pytest.approx(0.65)
