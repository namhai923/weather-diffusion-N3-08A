import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
from PIL import Image

from verify.adapters import YoloDetector, _resolve_model_path


def test_missing_relative_yolo_weight_uses_configured_cache(monkeypatch, tmp_path):
    working_dir = tmp_path / "input"
    working_dir.mkdir()
    cache_dir = tmp_path / "writable" / "weights"
    monkeypatch.chdir(working_dir)
    monkeypatch.setenv("YOLO_CACHE_DIR", str(cache_dir))

    assert _resolve_model_path("yolo11s.pt") == cache_dir / "yolo11s.pt"


def test_existing_relative_yolo_weight_is_not_relocated(monkeypatch, tmp_path):
    weight = tmp_path / "yolo11s.pt"
    weight.touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("YOLO_CACHE_DIR", str(tmp_path / "cache"))

    assert _resolve_model_path("yolo11s.pt") == Path("yolo11s.pt")


def test_detector_creates_and_uses_cache_path_for_relative_weights(monkeypatch, tmp_path):
    working_dir = tmp_path / "input"
    working_dir.mkdir()
    cache_dir = tmp_path / "writable" / "weights"
    monkeypatch.chdir(working_dir)
    monkeypatch.setenv("YOLO_CACHE_DIR", str(cache_dir))
    loaded_paths = []

    class Tensor:
        def __init__(self, value):
            self.value = value

        def cpu(self):
            return self

        def numpy(self):
            return self.value

    class FakeModel:
        def predict(self, *args, **kwargs):
            boxes = SimpleNamespace(
                xyxy=Tensor(np.empty((0, 4))),
                cls=Tensor(np.empty((0,))),
                conf=Tensor(np.empty((0,))),
            )
            return [SimpleNamespace(names={}, boxes=boxes)]

    def fake_yolo(path):
        loaded_paths.append(Path(path))
        return FakeModel()

    fake_ultralytics = ModuleType("ultralytics")
    fake_ultralytics.__dict__["YOLO"] = fake_yolo
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    assert YoloDetector().detect(Image.new("RGB", (32, 32))) == []
    assert loaded_paths == [cache_dir / "yolo11s.pt"]
    assert cache_dir.is_dir()
