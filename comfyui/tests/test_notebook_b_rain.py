from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from bdd_augment.comfy_batch import run_batch
from bdd_augment.comfy_mvp import WeatherEdit
from bdd_augment.notebook_b_rain import NotebookBRain


def test_notebook_b_rain_uses_b_recipe_in_kaggle_batch(monkeypatch, tmp_path):
    image = Image.new("RGB", (160, 96), (112, 135, 141))
    ImageDraw.Draw(image).rectangle((55, 55, 96, 80), fill="#a3a3a3")
    inputs = tmp_path / "source"
    inputs.mkdir()
    image.save(inputs / "frame.png")
    labels = [
        {"id": 1, "category": "car", "box2d": {"x1": 48, "y1": 49, "x2": 102, "y2": 84}},
        {
            "id": 2,
            "category": "lane",
            "poly2d": [{"vertices": [[40.2, 60], [30, 93]], "types": "LL", "closed": False}],
        },
    ]
    record = {
        "name": "frame.png",
        "attributes": {"weather": "clear", "timeofday": "daytime", "scene": "highway"},
        "labels": labels,
        "timestamp": 1024,
    }
    annotation = tmp_path / "labels.json"
    annotation.write_text(json.dumps([record]), encoding="utf-8")

    pipeline = NotebookBRain()
    monkeypatch.setattr("bdd_augment.notebook_b_rain._classify_scene", lambda _: "city street")
    monkeypatch.setattr(
        pipeline.depth, "estimate", lambda frame, size: Image.new("RGB", size, (180,) * 3)
    )
    calls = []

    def inference(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(images=[kwargs["image"]])

    monkeypatch.setattr(pipeline.pipeline, "load_pipeline", lambda: inference)
    run_folder = tmp_path / "rain"
    run_batch(
        inputs,
        annotation,
        run_folder,
        WeatherEdit(weather="rainy", density="medium", steps=30),
        engine=pipeline,
        save_controls=True,
    )
    [args] = calls
    assert args["num_inference_steps"] == 30
    assert args["guidance_scale"] == 6.0
    assert args["strength"] == 0.618
    assert args["controlnet_conditioning_scale"] == [0.755, 0.647]
    assert args["control_guidance_end"] == 0.961
    assert args["generator"].initial_seed() == 42
    assert "wet asphalt road with realistic reflections" in args["prompt"]
    assert "same urban city street" in args["prompt"]
    assert np.asarray(args["control_image"][1]).any()
    assert not np.array_equal(image, args["image"])

    [output] = json.loads((run_folder / "labels_candidates.json").read_text(encoding="utf-8"))
    assert output == {
        **record,
        "name": "frame_to_daytime_rainy.jpg",
        "attributes": {**record["attributes"], "weather": "rainy"},
    }
    candidate = run_folder / "candidates/00001"
    with Image.open(candidate / output["name"]) as rendered:
        assert rendered.size == image.size
        assert np.abs(np.asarray(rendered, dtype="float32") - np.asarray(args["image"])).mean() < 2
    metadata = json.loads((candidate / "workflow_api.json").read_text(encoding="utf-8"))
    assert metadata["scheduler"] == "UniPCMultistepScheduler"
    assert metadata["checkpoint"] == "SG161222/Realistic_Vision_V5.1_noVAE"
    assert metadata["vae"] == "stabilityai/sd-vae-ft-mse"
