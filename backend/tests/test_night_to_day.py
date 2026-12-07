from dataclasses import replace

import numpy as np
from PIL import Image

import weather_gen as wg
from weather_gen.scene import (
    _grade_daytime_sky_halo_free,
    _retinex_night_to_day_tone,
    precondition_scene,
    suppress_night_point_lamps,
)
from weather_gen.segmentation import SceneSegmentation
from weather_gen.sky import sky_mask


def test_daylight_tone_keeps_black_level_and_orders_visible_lightness():
    levels = np.repeat(np.array([0, 12, 34, 95, 190], dtype=np.uint8), 48)
    rgb = np.broadcast_to(levels[None, :, None], (120, 240, 3))
    sky = np.zeros(rgb.shape[:2], dtype=np.float32)
    relit, _ = _retinex_night_to_day_tone(Image.fromarray(rgb), sky)

    result = relit[60, 24::48, 0]
    assert result[0] < 35
    assert np.all(result[1:] > levels[24::48][1:])
    assert np.all(np.diff(result) > 4)
    assert result[-1] < 250


def test_lamp_cleanup_does_not_bleed_into_box_or_remove_green_signal():
    rgb = np.full((80, 120, 3), 20, dtype=np.uint8)
    rgb[23:27, 27:31] = 245  # overhead lamp beside the box
    rgb[18:35, 36] = (150, 105, 55)  # thin labeled edge
    rgb[20:31, 65:76] = (5, 170, 30)  # traffic signal with a clipped center
    rgb[24:27, 69:72] = 255

    cleaned, halo = suppress_night_point_lamps(
        Image.fromarray(rgb), protected_boxes=[(36, 16, 50, 36)]
    )
    result = np.asarray(cleaned)

    assert result[25, 29].max() < 100
    np.testing.assert_array_equal(result[16:36, 36:50], rgb[16:36, 36:50])
    np.testing.assert_array_equal(result[20:31, 65:76], rgb[20:31, 65:76])
    assert not halo[16:36, 36:50].any()


def test_sky_grade_keeps_opaque_building_pixels():
    relit = np.full((60, 90, 3), (65, 57, 50), dtype=np.float32)
    original = np.full_like(relit, 14)
    sky = np.zeros(relit.shape[:2], dtype=np.float32)
    sky[:20] = 1
    sky[20] = 0.5

    result = _grade_daytime_sky_halo_free(relit, original, sky, cloud=0.0)
    np.testing.assert_array_equal(result[21:], relit[21:])
    assert result[20, 45].mean() > relit[20, 45].mean()


def test_sky_matte_can_cover_a_cleaned_lamp_with_sky_support():
    rgb = np.full((120, 160, 3), 12, dtype=np.uint8)
    rgb[17:27, 65:75] = 110
    seg = SceneSegmentation.unavailable((160, 120), "test")
    sky_margin = np.zeros(seg.sky_margin.shape, dtype=np.float32)
    sky_margin[:48] = 1
    seg = replace(seg, sky_margin=sky_margin)
    img = Image.fromarray(rgb)
    lamps = np.zeros(sky_margin.shape, dtype=np.uint8)
    lamps[14:30, 62:78] = 255

    before = sky_mask(img, (), seg=seg)
    after = sky_mask(img, (), seg=seg, lamp_mask=lamps)
    assert before[22, 70] < 0.25
    assert after[22, 70] > 0.75


def test_night_to_day_sky_region_excludes_boxes_after_feathering():
    img = Image.new("RGB", (160, 120), (12, 15, 18))
    weather = wg.Weather(source_timeofday="night")
    result = precondition_scene(
        img,
        wg.EditPlan.for_weather(weather),
        sky_region=(0, 0, 100, 60),
        protected_boxes=[(51, 20, 90, 50)],
        models=wg.Models.offline(),
        for_diffusion=False,
    )
    assert result.image.size == img.size
    assert result.masks.sky_alpha[20:50, 51:90].max() == 0
    assert result.masks.sky_alpha[34, 30] > 0.9


def test_night_to_day_prompt_respects_weather_and_scene():
    rain = wg.Weather(source_timeofday="night", precipitation=80, cloudiness=90)
    plan = wg.EditPlan.for_weather(rain).with_scene("highway")
    prompt, negative, _, _ = wg.build_prompt(plan)
    assert "diffuse daytime light" in prompt
    assert "heavy rain" in prompt
    assert "same vehicles" in prompt
    assert "headlight beams" in negative
    assert "sunlight" not in prompt

    clear = wg.EditPlan.for_weather(wg.Weather(source_timeofday="night"))
    tunnel_prompt, tunnel_negative, _, _ = wg.build_prompt(clear.with_scene("tunnel"))
    assert "daylight through the tunnel entrance" in tunnel_prompt
    assert "sky" not in tunnel_prompt
    assert "open sky" in tunnel_negative
