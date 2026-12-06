from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from bdd_augment import web
from bdd_augment.comfy import ComfyClient, ComfyModels
from bdd_augment.comfy_mvp import ComfyWeather, _apply_physics
from bdd_augment.quality import retention
from bdd_augment.snow_cover import paint_snow_cover, retain_snow_cover, snow_cover_mask
from bdd_augment.wet_road import overcast_sky, paint_wet_road, rain_masks


class FakeDepth:
    model_id = "test-depth"

    def estimate(self, image, target_size):
        pixels = np.linspace(20, 240, target_size[1], dtype=np.uint8)[:, None]
        return Image.fromarray(np.repeat(pixels, target_size[0], axis=1)).convert("RGB")


class FakeComfy(ComfyClient):
    def __init__(self):
        super().__init__("http://comfy.invalid")
        self.images = {}
        self.graph = None

    def check(self, models, lock_boxes=True):
        return None

    def _request(self, method, path, **kwargs):
        if path == "/upload/image":
            filename, data, _ = kwargs["files"]["image"]
            folder = kwargs["data"]["subfolder"]
            self.images[f"{folder}/{filename}"] = data
            return {"name": filename, "subfolder": folder}
        if path == "/prompt":
            self.graph = kwargs["json"]["prompt"]
            return {"prompt_id": "test-prompt"}
        if path == "/history/test-prompt":
            return {"test-prompt": {"outputs": {"19": {"images": [{"filename": "test.png"}]}}}}
        if path == "/view":
            return self.images[self.graph["2"]["inputs"]["image"]]
        raise AssertionError(path)


@pytest.mark.parametrize("weather", ["rainy", "snowy"])
def test_html_conversion_and_review_zip_preserve_bdd_labels(tmp_path, monkeypatch, weather):
    client = FakeComfy()
    pipeline = ComfyWeather(client, ComfyModels(), FakeDepth())

    def inspect_prompt(prompt):
        if weather == "snowy":
            assert "thick snow banks" in prompt.positive_prompt
            assert "falling snow" not in prompt.positive_prompt
            assert "falling snowflakes" in prompt.negative_prompt
        else:
            assert "wet asphalt" in prompt.positive_prompt
            assert "thick white rain lines" in prompt.negative_prompt
        return weather, "art"

    monkeypatch.setattr("bdd_augment.comfy_mvp.weather_prompt", inspect_prompt)
    monkeypatch.setattr("bdd_augment.snow_cover.surface_masks", _test_road_surfaces)
    monkeypatch.setattr("bdd_augment.wet_road.surface_masks", _test_road_surfaces)
    monkeypatch.setattr(web, "ROOT", tmp_path)
    monkeypatch.setattr(web, "engine", lambda: pipeline)
    monkeypatch.delenv("BDD_YOLO_WEIGHTS", raising=False)
    monkeypatch.delenv("BDD_CLIP_MODEL", raising=False)
    source = Image.new("RGB", (513, 291), "#aaccee")
    draw = ImageDraw.Draw(source)
    draw.rectangle((0, 180, 513, 291), fill="#333333")
    draw.rectangle((200, 190, 265, 233), fill="#ee6633")
    buffer = BytesIO()
    source.save(buffer, format="PNG")
    annotation = {
        "name": "sample.png",
        "attributes": {
            "weather": "clear",
            "timeofday": "daytime",
            "scene": "undefined",
            "custom": "keep",
        },
        "timestamp": 123,
        "labels": [
            {
                "id": 9,
                "category": "car",
                "attributes": {"occluded": False},
                "box2d": {"x1": 200, "y1": 190, "x2": 265, "y2": 233},
            },
            {
                "id": 10,
                "category": "lane",
                "poly2d": [
                    {"closed": False, "types": "LL", "vertices": [[1.25, 180], [100, 290]]},
                ],
            },
        ],
    }
    files = {
        "image": ("sample.png", buffer.getvalue(), "image/png"),
        "labels": ("bdd.json", json.dumps([annotation]), "application/json"),
    }

    with TestClient(web.app) as app:
        assert app.get("/").status_code == 200
        bad_files = dict(
            files, labels=("bdd.json", json.dumps([dict(annotation, name="other.png")]))
        )
        assert app.post("/api/jobs", data={"weather": weather}, files=bad_files).status_code == 422
        response = app.post("/api/jobs", data={"weather": weather, "density": "heavy"}, files=files)
        assert response.status_code == 201, response.text
        job = response.json()
        assert job["manifest"]["size"] == [513, 291]
        assert job["manifest"]["canvas_size"] == [520, 296]
        assert job["manifest"]["locked_small_boxes"] == 1
        assert job["manifest"]["quality"]["gate"] == "review"
        if weather == "snowy":
            assert job["manifest"]["snow_cover"]["coverage_fraction"] > 0
            assert job["manifest"]["wet_road"] is None
        else:
            assert job["manifest"]["snow_cover"] is None
            assert job["manifest"]["wet_road"]["coverage_fraction"] > 0
        assert client.graph["14"]["class_type"] == "ControlNetApplyAdvanced"
        assert client.graph["17"]["class_type"] == "DifferentialDiffusion"
        base = f"/api/jobs/{job['id']}"
        assert app.get(f"{base}/files/dataset").status_code == 409
        assert app.post(f"{base}/review", data={"status": "approved"}).status_code == 200
        package = app.get(f"{base}/files/dataset")
        assert package.status_code == 200
        with ZipFile(BytesIO(package.content)) as archive:
            [output] = json.loads(archive.read("labels_augmented.json"))
            assert output["labels"] == annotation["labels"]
            assert output["attributes"] == dict(annotation["attributes"], weather=weather)
            assert output["timestamp"] == annotation["timestamp"]
            with Image.open(BytesIO(archive.read(f"images/{output['name']}"))) as result:
                assert result.size == source.size
        assert app.post(f"{base}/review", data={"status": "rejected"}).status_code == 200
        assert app.get(f"{base}/files/dataset").status_code == 409
        assert (Path(tmp_path) / job["id"] / "workflow_api.json").is_file()


def test_retention_matches_one_to_one_and_counts_only_supported_classes():
    first = (10.0, 10.0, 50.0, 50.0)
    second = (15.0, 10.0, 55.0, 50.0)
    ground_truth = [("car", first), ("car", second), ("traffic sign", first)]
    result = retention(ground_truth, [("car", first), ("person", second)])
    assert result["supported_boxes"] == 2
    assert result["matched_boxes"] == 1
    assert result["small_kept_rate"] == 0.5


@pytest.mark.parametrize("density", ["light", "medium", "heavy"])
def test_snow_does_not_add_particles_after_comfyui(density):
    size = (160, 96)
    image = Image.new("RGB", size, (130, 145, 155))
    depth = Image.new("L", size, 160)
    protection = np.zeros((size[1], size[0]), dtype=np.float32)
    output = _apply_physics(image, depth, protection, "snowy", "daytime", density, seed=42)
    assert np.array_equal(np.asarray(output), np.asarray(image))


def _test_road_surfaces(image):
    width, height = image.size
    road = np.zeros((height, width), dtype=bool)
    ground = road.copy()
    road[height // 2 :, width // 3 : 2 * width // 3] = True
    ground[height // 2 :, : width // 3] = True
    border = np.zeros_like(road)
    x, y = width // 2, 3 * height // 4
    road[y : y + 3, x : x + 3] = False
    border[y : y + 3, x : x + 3] = True
    sky = np.zeros_like(road)
    sky[: height // 3] = True
    return road, ground, border, sky


def test_snow_cover_stays_on_ground_and_survives_diffusion(monkeypatch):
    monkeypatch.setattr("bdd_augment.snow_cover.surface_masks", _test_road_surfaces)
    size = (640, 360)
    image = Image.new("RGB", size, (80, 90, 100))
    depth = Image.new("L", size, 168)
    protection = np.zeros((360, 640), dtype=np.float32)
    protection[240:290, 58:112] = 1
    masks = [
        snow_cover_mask(image, depth, protection, level, 42)
        for level in ("light", "medium", "heavy")
    ]
    assert 0 < masks[0].mean() < masks[1].mean() < masks[2].mean()
    mask = masks[1]
    prior = paint_snow_cover(image, mask, "daytime")
    final = retain_snow_cover(image, prior, mask)
    assert prior.getpixel((145, 232))[0] > final.getpixel((145, 232))[0] > 110
    for x, y in ((145, 80), (88, 270), (340, 310), (145, 352), (320, 271), (321, 265)):
        assert final.getpixel((x, y)) == image.getpixel((x, y))
    assert np.array_equal(np.asarray(retain_snow_cover(prior, prior, mask)), np.asarray(prior))


def test_wet_road_keeps_lane_markings_and_protected_objects(monkeypatch):
    monkeypatch.setattr("bdd_augment.wet_road.surface_masks", _test_road_surfaces)
    size = (640, 360)
    image = Image.new("RGB", size, (90, 97, 104))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 639, 140), fill=(145, 196, 215))
    draw.line((365, 190, 378, 325), fill=(247, 201, 34), width=3)
    protection = np.zeros((360, 640), dtype=np.float32)
    protection[230:260, 250:290] = 1
    depth = Image.new("L", size, 168)
    mask, sky = rain_masks(image, protection)
    result = paint_wet_road(image, mask, depth, "medium", 42)
    for point in ((320, 80), (155, 260), (370, 245), (270, 244), (320, 350)):
        assert result.getpixel(point) == image.getpixel(point)
    assert mask[280, 330] > 0
    assert result.getpixel((330, 280)) != image.getpixel((330, 280))
    assert np.array_equal(result, paint_wet_road(image, mask, depth, "medium", 42))
    overcast = overcast_sky(image, sky, "medium")
    assert np.ptp(overcast.getpixel((320, 80))) < np.ptp(image.getpixel((320, 80)))
    assert overcast.getpixel((330, 280)) == image.getpixel((330, 280))
