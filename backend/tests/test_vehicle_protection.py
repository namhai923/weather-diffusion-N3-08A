import sys
from types import ModuleType, SimpleNamespace

from PIL import Image

import weather_gen.pipeline as pipeline


def test_auto_detection_supplies_only_confident_vehicle_boxes(monkeypatch):
    detections = [
        SimpleNamespace(box=(1.0, 2.0, 30.0, 40.0), label="car", score=0.9),
        SimpleNamespace(box=(40.0, 5.0, 80.0, 35.0), label="bus", score=0.25),
        SimpleNamespace(box=(5.0, 5.0, 15.0, 20.0), label="person", score=0.99),
        SimpleNamespace(box=(20.0, 5.0, 35.0, 25.0), label="truck", score=0.2),
    ]
    fake_verify = ModuleType("verify")
    detector = SimpleNamespace(detect=lambda img: detections)
    shared = SimpleNamespace(detector=detector)
    fake_verify.__dict__["shared_verifier"] = lambda: shared
    monkeypatch.setitem(sys.modules, "verify", fake_verify)

    boxes = pipeline._detect_vehicle_boxes(Image.new("RGB", (100, 60)))

    assert boxes == [(1.0, 2.0, 30.0, 40.0), (40.0, 5.0, 80.0, 35.0)]


def test_night_to_day_uses_detection_only_when_no_boxes_are_given(monkeypatch):
    calls = []
    image = Image.new("RGB", (100, 60))
    plan = SimpleNamespace(night_to_day=True)
    detected = [(1.0, 2.0, 30.0, 40.0)]

    def detect(img):
        calls.append(img)
        return detected

    monkeypatch.setattr(pipeline, "_detect_vehicle_boxes", detect)

    boxes = pipeline._boxes_for_diffusion(
        image, plan, [], use_diffusion=True, box_pin=True, fast_lcm=False
    )
    supplied = [(10.0, 10.0, 20.0, 20.0)]
    existing = pipeline._boxes_for_diffusion(
        image, plan, supplied, use_diffusion=True, box_pin=True, fast_lcm=False
    )

    assert boxes == detected
    assert existing == supplied
    assert calls == [image]
