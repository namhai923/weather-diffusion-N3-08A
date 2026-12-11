import numpy as np
import pytest
from PIL import Image

import weather_gen as wg
from verify.detail import traffic_control_edges
from weather_gen.plan import EditPlan
from weather_gen.preservation import relight_details


@pytest.mark.parametrize(
    ("preset", "source_time", "target_time"),
    [
        ("clear", "daytime", "night"),
        ("clear", "daytime", "dawn/dusk"),
        ("clear", "night", "daytime"),
        ("heavy_rain", "daytime", "daytime"),
        ("foggy", "daytime", "daytime"),
        ("snowy", "daytime", "daytime"),
        ("overcast", "daytime", "daytime"),
    ],
)
def test_e_matches_the_paired_d_baseline_and_relights_box(preset, source_time, target_time):
    pixels = np.full((80, 112, 3), 95, dtype=np.uint8)
    pixels[20:30, 37:42] = [170, 145, 112]
    pixels[20:30, 42:47] = [210, 205, 195]
    sign = {"category": "traffic sign", "box2d": {"x1": 37, "y1": 20, "x2": 47, "y2": 30}}
    image = Image.fromarray(pixels)
    weather = wg.Weather.from_preset(preset, source_time=source_time, target_time=target_time)
    options = {
        "device": "cpu",
        "use_diffusion": False,
        "models": wg.Models.offline(),
        "protected_boxes": [sign],
    }
    d, d_meta = wg.generate(image, weather, **options)
    e, e_meta, stages = wg.generate_e(image, weather, return_intermediates=True, **options)
    np.testing.assert_array_equal(np.asarray(d), np.asarray(stages["d_final"]))
    assert d_meta["implementation"] == "D"
    assert e_meta["implementation"] == "E"
    assert e_meta["preservation"]["detail_box_count"] == 1
    assert e.size == image.size
    assert np.any(np.asarray(e)[20:30, 37:47] != pixels[20:30, 37:47])


def test_relight_recovers_sign_edges_without_returning_source_light_or_color():
    original = np.full((60, 88, 3), 180, dtype=np.uint8)
    original[18:37, 33:49] = [225, 170, 80]
    original[20:34, 40:42] = 45
    target = np.full_like(original, [44, 58, 92])
    sign = {"category": "traffic sign", "box2d": {"x1": 33, "y1": 18, "x2": 49, "y2": 37}}
    source_image = Image.fromarray(original)
    d = Image.fromarray(target)
    plan = EditPlan.for_weather(wg.Weather.from_preset("clear", target_time="night"))
    e, _ = relight_details(source_image, d, [sign], plan=plan)
    pixels = np.asarray(e)
    sign_pixels = pixels[18:37, 33:49].astype(float)
    np.testing.assert_allclose(sign_pixels.mean(axis=(0, 1)), [44, 58, 92], atol=12)
    assert np.std(sign_pixels[..., 0]) > 2
    assert traffic_control_edges(source_image, d, [sign])["traffic_edges"] == 0
    assert traffic_control_edges(source_image, e, [sign])["traffic_edges"] > 0.4


def test_relighting_honors_fog_visibility():
    original = np.full((44, 58, 3), 95, dtype=np.uint8)
    original[12:31, 22:36] = 210
    source = Image.fromarray(original)
    result = Image.new("RGB", source.size, (145, 145, 145))
    box = [(21, 11, 37, 32)]
    clear = EditPlan.for_weather(wg.Weather.from_preset("clear"))
    fog = EditPlan.for_weather(wg.Weather.from_preset("foggy"))
    clear_image, _ = relight_details(source, result, box, plan=clear)
    fog_image, _ = relight_details(source, result, box, plan=fog)
    assert np.asarray(fog_image).std() < np.asarray(clear_image).std() * 0.65


def test_night_signal_correction_keeps_green_lens_at_its_source_position():
    from weather_gen.night_finish import suppress_signal_bloom

    y, x = np.ogrid[:85, :105]
    center = (42, 54)
    distance = np.hypot(y - center[0], x - center[1])
    raw = np.full((85, 105, 3), 24, dtype=np.float32)
    raw += np.exp(-(distance[..., None] ** 2) / 38) * np.array([200, 228, 219], dtype=np.float32)
    d = np.broadcast_to([155, 171, 190], raw.shape).astype(np.float32).copy()
    d += np.exp(-(distance[..., None] ** 2) / 150) * np.array([-75, 62, 48], dtype=np.float32)
    label = {
        "category": "traffic light",
        "box2d": {"x1": 45, "y1": 31, "x2": 65, "y2": 54},
        "attributes": {"trafficLightColor": "green"},
    }

    e, count = suppress_signal_bloom(raw, d, [label])
    assert count == 1
    np.testing.assert_array_equal(e[0], d[0])
    assert e[center][1] > e[center][0] + 45
    assert e[center][1] > e[center][2] + 8
    assert e[42, 62][1] - e[42, 62][0] < d[42, 62][1] - d[42, 62][0]


def test_vehicle_repair_accepts_local_gain_and_rejects_an_existing_object_loss():
    from types import SimpleNamespace

    from verify.night_repair import repair_night_vehicles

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
    from weather_gen.night_scene import finish_night_scene, night_foreground_only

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

    from verify.night_repair import polish_night_scene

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
    from verify.night_labels import refine_night_labels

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
