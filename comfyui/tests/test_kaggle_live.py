from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageEnhance

pytest.importorskip("gradio")

from bdd_augment.comfy_mvp import Candidate
from bdd_augment.data_loader import SampleRecord
from bdd_augment.exporter import build_augmented_record, build_output_filename
from bdd_augment.kaggle_live import build_live_demo


def test_kaggle_live_runs_selected_conversion_and_returns_files(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    name = "frame.jpg"
    Image.new("RGB", (128, 72), "#a0bfd0").save(frames / name)
    record = {
        "name": name,
        "attributes": {"weather": "clear", "timeofday": "night", "scene": "highway"},
        "labels": [{"id": 9, "category": "car", "box2d": {"x1": 2, "x2": 38, "y1": 6, "y2": 46}}],
    }
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps([record]), encoding="utf-8")
    calls = []

    class Engine:
        def __init__(self, mode):
            self.mode = mode

        def check(self):
            pass

        def convert(self, source, filename, edit, annotation, attrs):
            calls.append((self.mode, filename, edit))
            result = ImageEnhance.Brightness(source).enhance(0.7)
            stem = Path(filename).stem
            sample = SampleRecord(
                filename, stem, frames / filename, attrs, record["labels"], record
            )
            output = build_output_filename(stem, edit.timeofday, edit.weather)
            target = {"weather": edit.weather, "timeofday": edit.timeofday}
            manifest = {
                "source_name": filename,
                "output_name": output,
                "source": attrs,
                "target": target,
                "size": list(result.size),
                "elapsed_seconds": 9.25,
                "density": edit.density,
                "workflow_version": self.mode,
                "quality": {
                    "edge_f1": 0.91,
                    "labeled_objects": 1,
                    "valid_boxes": 1,
                    "detector": None,
                    "clip_pairwise": None,
                    "gate": "review",
                },
            }
            output_record = build_augmented_record(
                sample, output, edit.timeofday, edit.weather, preserve_scene=True
            )
            return Candidate(result, output, output_record, manifest, {}, {})

    app = build_live_demo(
        frames,
        labels,
        tmp_path / "runs",
        make_rain=lambda: Engine("notebook-b-rain"),
        make_comfy=lambda: Engine("d-plus-2"),
    )
    convert = next(event.fn for event in app.fns.values() if event.api_name == "convert")
    assert not calls

    source, result, status, downloads = convert(name, "rainy", "", "heavy", "notebook_b")
    mode, chosen, edit = calls[-1]
    assert (mode, chosen) == ("notebook-b-rain", name)
    assert (edit.weather, edit.timeofday, edit.density, edit.steps) == (
        "rainy",
        "night",
        "heavy",
        30,
    )
    assert source.size == result.size == (128, 72)
    assert source.getpixel((0, 0)) != result.getpixel((0, 0))
    assert "9.25 giây" in status
    assert "Chờ duyệt" in status
    image_file, json_file, demo_file = map(Path, downloads)
    assert image_file.is_file()
    [converted] = json.loads(json_file.read_text(encoding="utf-8"))
    assert converted["labels"] == record["labels"]
    assert converted["attributes"] == {**record["attributes"], "weather": "rainy"}
    assert "notebook-b-rain" in demo_file.read_text(encoding="utf-8")

    convert(name, "snowy", "dawn/dusk", "light", "notebook_b")
    mode, _, edit = calls[-1]
    assert (mode, edit.weather, edit.timeofday, edit.steps) == (
        "d-plus-2",
        "snowy",
        "dawn/dusk",
        24,
    )

    with pytest.raises(Exception, match="đã có điều kiện này"):
        convert(name, "clear", "", "medium", "notebook_b")
