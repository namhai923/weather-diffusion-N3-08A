"""Tests of the benchmark notebook's own code (run by backend's pytest)."""

import numpy as np
from PIL import Image


def test_vehicle_repair_accepts_local_gain_and_rejects_an_existing_object_loss():
    from types import SimpleNamespace

    from weather_e.night_repair import repair_night_vehicles

    raw = np.full((80, 110, 3), 15, dtype=np.uint8)
    raw[22:46, 36:61] = 85
    raw[28:38, 39:48] = 240
    source = Image.fromarray(raw)
    initial = Image.new("RGB", source.size, (108, 130, 151))
    labels = [
        {"category": "car", "box2d": {"x1": 31, "y1": 18, "x2": 65, "y2": 49}},
        {"category": "traffic light", "box2d": {"x1": 7, "y1": 10, "x2": 13, "y2": 18}},
    ]

    def verification(image, lose_light=False):
        changed = image is not initial
        return SimpleNamespace(
            objects=(
                SimpleNamespace(index=0, category="car", kept=changed),
                SimpleNamespace(
                    index=1, category="traffic light", kept=not (changed and lose_light)
                ),
            ),
            invented=0,
            weather_ok=True,
        )

    repaired, checked, indices = repair_night_vehicles(source, initial, labels, verification)
    assert indices == (0,) and checked.objects[0].kept
    np.testing.assert_array_equal(np.asarray(repaired)[:8], np.asarray(initial)[:8])
    rejected, checked, indices = repair_night_vehicles(
        source,
        initial,
        labels,
        lambda image: verification(image, lose_light=True),
    )
    assert rejected is initial and not indices and checked.objects[1].kept


def test_night_scene_foreground_recovers_visible_markings_and_preserves_object_support():
    from weather_e.night_scene import finish_night_scene, night_foreground_only

    raw = np.full((120, 160, 3), 25, dtype=np.uint8)
    raw[96:100, 22:138] = 200
    daylight = Image.new("RGB", (160, 120), (105, 116, 129))
    labels = [{"category": "car", "box2d": {"x1": 60, "y1": 76, "x2": 100, "y2": 113}}]
    polished = finish_night_scene(Image.fromarray(raw), daylight, labels)
    foreground = np.asarray(night_foreground_only(daylight, polished))
    np.testing.assert_array_equal(foreground[:68], np.asarray(daylight)[:68])
    np.testing.assert_array_equal(foreground[97, 80], np.asarray(daylight)[97, 80])
    assert int(foreground[97, 36, 0]) > int(foreground[93, 36, 0]) + 18


def test_night_scene_does_not_trade_a_verified_vehicle_for_another():
    from types import SimpleNamespace

    from weather_e.night_repair import polish_night_scene

    image = Image.new("RGB", (40, 40), (95, 105, 118))
    baseline = SimpleNamespace(
        objects=(SimpleNamespace(index=0, kept=True),),
        invented=0,
        weather_ok=True,
        layout_ssim=0.6,
    )
    replacement = SimpleNamespace(
        objects=(SimpleNamespace(index=1, kept=True),),
        invented=0,
        weather_ok=True,
        layout_ssim=0.8,
    )
    result, checked, mode = polish_night_scene(
        image,
        image,
        [],
        baseline,
        lambda _: replacement,
        lambda _: 0.7,
    )
    assert result is image and checked is baseline and mode == "off"


def test_night_label_recovery_marks_class_position_and_unsupported_labels():
    from verify.adapters import Detection
    from verify.labels import GTBox
    from weather_e.night_labels import refine_night_labels

    original = Image.new("RGB", (80, 70), (26, 26, 26))
    reference = Image.new("RGB", original.size, (91, 91, 91))
    generated = Image.new("RGB", original.size, (120, 120, 120))
    coords = (18, 21, 42, 46)
    labels = [
        {"category": "car", "box2d": dict(zip(("x1", "y1", "x2", "y2"), coords, strict=True))},
        {"category": "traffic sign", "box2d": {"x1": 48, "y1": 12, "x2": 60, "y2": 24}},
    ]
    boxes = [GTBox(coords, "car"), GTBox((48, 12, 60, 24), "traffic sign")]

    class Detector:
        def detect(self, image):
            if image is original or image.getpixel((30, 34))[0] <= 100:
                return [Detection(coords, "car", 0.8)]
            return [Detection(coords, "bus", 0.9), Detection((18, 50, 42, 68), "car", 0.8)]

    result, audit = refine_night_labels(
        original,
        reference,
        generated,
        labels,
        boxes,
        (Detector(), Detector()),
        lambda _: 0.8,
        lambda _: True,
    )
    assert audit["method"] == "daylight_patches"
    assert [item["status"] for item in audit["labels"]] == ["matched_by_all", "unsupported_class"]
    assert audit["labels"][0]["iou_votes"] == [1.0, 1.0]
    assert result.getpixel((0, 0)) == generated.getpixel((0, 0))
