import numpy as np
import pytest
from PIL import Image

import weather_gen as wg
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
def test_generate_ends_by_relighting_the_labeled_box(preset, source_time, target_time):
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
    out, meta, stages = wg.generate(image, weather, return_intermediates=True, **options)
    assert meta["implementation"] == "E"
    assert meta["preservation"]["detail_box_count"] == 1
    assert out.size == image.size
    before = np.asarray(stages["before_details"])
    assert np.any(np.asarray(out)[20:30, 37:47] != before[20:30, 37:47])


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
    # the flat target has no edges; the sign's own are back, in the same places
    edges = [
        np.diff(p[18:37, 33:49].astype(float).mean(axis=2), axis=1).ravel()
        for p in (original, pixels)
    ]
    assert np.corrcoef(*edges)[0, 1] > 0.4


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
