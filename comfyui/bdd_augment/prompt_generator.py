"""Step 2: Dynamic prompt and negative prompt generator for BDD100K augmentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .config import (
    DEFAULT_SCENE,
    is_undefined_attribute,
    normalize_timeofday,
    normalize_weather,
)

TIME_DESCRIPTIONS: dict[str, str] = {
    "daytime": "during bright daytime",
    "night": "pitch-dark midnight, at night",
    "dawn/dusk": "during dim twilight at dusk",
}

WEATHER_DESCRIPTIONS: dict[str, str] = {
    "clear": "clear weather",
    "overcast": "overcast weather",
    "rainy": "rainy weather",
    "snowy": "snowy winter weather",
    "foggy": "thick foggy weather",
    "partly cloudy": "partly cloudy sky",
}

RAIN_DENSITY_DETAILS: dict[str, str] = {
    "light": (
        "light drizzle, sparse falling rain droplets, damp asphalt road with subtle reflections"
    ),
    "medium": (
        "wet asphalt road with realistic reflections, falling rain droplets, rainwater puddles"
    ),
    "heavy": (
        "heavy torrential downpour, dense falling rain streaks, "
        "wet asphalt road with realistic reflections, water spray"
    ),
}

WET_ROAD_RAIN_DETAILS: dict[str, str] = {
    "light": "damp asphalt, soft sky reflections along the road, sparse light drizzle",
    "medium": "rain-darkened asphalt, subtle wet road reflections, light tire spray",
    "heavy": "dark wet asphalt, shallow puddles along the road edges, rain haze and tire spray",
}

SNOW_DENSITY_DETAILS: dict[str, str] = {
    "light": (
        "light snowfall, sparse falling snowflakes, "
        "lightly dusted snow-covered sidewalks and roadside"
    ),
    "medium": "snow-covered sidewalks and roadside, slushy wet road, falling snow",
    "heavy": (
        "heavy blizzard snowfall, dense falling snow, "
        "thick snow-covered sidewalks and roadside, slushy wet road"
    ),
}

SNOW_COVER_DETAILS: dict[str, str] = {
    "light": "thin patches of settled snow on road shoulders and sidewalks, clear air",
    "medium": "snow-covered road shoulders and sidewalks, cleared driving lanes, cold winter light",
    "heavy": "thick snow banks along road shoulders, plowed driving lanes, overcast winter light",
}

TIME_LIGHTING_DETAILS: dict[str, str] = {
    "night": (
        "glowing streetlights, bright white car headlights illuminating the road, "
        "glowing red taillights, dark night sky"
    ),
    "daytime": (
        "natural bright sunlight, clear visibility, crisp shadows, no car headlights, "
        "even daylight illumination"
    ),
    "dawn/dusk": (
        "warm low-angle twilight light, soft elongated shadows, dim glowing streetlights"
    ),
}

WEATHER_SURFACE_DETAILS: dict[str, str] = {
    "rainy": RAIN_DENSITY_DETAILS["medium"],
    "snowy": SNOW_DENSITY_DETAILS["medium"],
    "foggy": "dense mist, low visibility in the distance, hazy atmosphere",
    "clear": "dry asphalt road, clean air",
    "overcast": "diffused soft ambient light under grey clouds, matte asphalt road",
    "partly cloudy": "scattered clouds in the sky, natural balanced ambient light",
}

BASE_NEGATIVE_PROMPT = (
    "cartoon, anime, 3d render, painting, illustration, blurry, distorted cars, "
    "deformed traffic signs, warped lane lines, lowres, watermark, artifacts"
)
DAYTIME_NEGATIVE_ADDITION = (
    "night, dark sky, glowing headlights, streetlights turned on, "
    "headlight beams, taillight glow, orange streetlamp cast"
)
NIGHT_NEGATIVE_ADDITION = (
    "daytime, daylight, sunlight, bright sky, white sky, blue sky, overcast daylight, sunny"
)
WEATHER_NEGATIVE_ADDITIONS: dict[str, str] = {
    "rainy": "dry road, dry asphalt, clear dry weather",
    "snowy": "dry road, green grass, summer",
    "foggy": "clear visibility, sharp distant horizon, cloudless sky",
}


@dataclass(frozen=True)
class PromptPair:
    """Generated positive/negative prompts along with resolved domain attributes."""

    positive_prompt: str
    negative_prompt: str
    scene: str
    source_time: str
    source_weather: str
    target_time: str
    target_weather: str


def _resolve_target_attribute(
    requested: str | None,
    source_value: Any,
    attr_name: str,
    normalizer: Any,
) -> str:
    """Use explicit target if provided, otherwise fall back to valid source attribute."""
    if requested is not None:
        return normalizer(requested)
    if not is_undefined_attribute(source_value):
        return normalizer(str(source_value))
    raise ValueError(
        f"Target '{attr_name}' was not specified and source '{attr_name}' is undefined."
    )


def generate_prompts(
    source_attributes: Mapping[str, Any],
    target_time: str | None = None,
    target_weather: str | None = None,
    rain_density: str = "medium",
    snow_density: str = "medium",
    *,
    falling_snow: bool = True,
    wet_road_rain: bool = False,
) -> PromptPair:
    """Generate dynamic positive and negative prompts from source and target conditions.

    Parameters
    ----------
    source_attributes:
        Dictionary containing source BDD100K attributes (``scene``, ``timeofday``,
        ``weather``).
    target_time:
        Target ``timeofday`` (``daytime``, ``night``, ``dawn/dusk``). If ``None``,
        keeps the source ``timeofday``.
    target_weather:
        Target ``weather`` (``clear``, ``overcast``, ``rainy``, ``snowy``, ``foggy``,
        ``partly cloudy``). If ``None``, keeps the source ``weather``.
    """
    raw_scene = source_attributes.get("scene")
    scene = DEFAULT_SCENE if is_undefined_attribute(raw_scene) else str(raw_scene).strip()

    raw_src_time = source_attributes.get("timeofday")
    source_time = (
        "undefined" if is_undefined_attribute(raw_src_time) else str(raw_src_time).strip().lower()
    )
    raw_src_weather = source_attributes.get("weather")
    source_weather = (
        "undefined"
        if is_undefined_attribute(raw_src_weather)
        else str(raw_src_weather).strip().lower()
    )

    resolved_time = _resolve_target_attribute(
        target_time, raw_src_time, "timeofday", normalize_timeofday
    )
    resolved_weather = _resolve_target_attribute(
        target_weather, raw_src_weather, "weather", normalize_weather
    )

    time_desc = TIME_DESCRIPTIONS[resolved_time]
    weather_desc = WEATHER_DESCRIPTIONS[resolved_weather]
    ground_snow = resolved_weather == "snowy" and not falling_snow
    rain_surface = resolved_weather == "rainy" and wet_road_rain
    if resolved_weather == "rainy":
        weather_desc = f"{rain_density} {weather_desc}"
        rain_details = WET_ROAD_RAIN_DETAILS if rain_surface else RAIN_DENSITY_DETAILS
        surface_detail = rain_details.get(rain_density, rain_details["medium"])
    elif resolved_weather == "snowy":
        snow_details = SNOW_COVER_DETAILS if ground_snow else SNOW_DENSITY_DETAILS
        surface_detail = snow_details.get(snow_density, snow_details["medium"])
        if not ground_snow:
            weather_desc = f"{snow_density} {weather_desc}"
    else:
        surface_detail = WEATHER_SURFACE_DETAILS[resolved_weather]

    lighting = TIME_LIGHTING_DETAILS[resolved_time]
    if rain_surface and resolved_time == "daytime":
        lighting = "soft overcast daylight, readable lane markings"
    lighting_and_surface_details = (
        f"{surface_detail}, {lighting}"
        if ground_snow or rain_surface
        else f"{lighting}, {surface_detail}"
    )

    positive_prompt = (
        f"dashcam view, driving on a {scene}, {time_desc}, {weather_desc}, "
        f"{lighting_and_surface_details}, photorealistic, raw photo, "
        f"realistic street photography, 8k uhd, sharp focus"
    )

    negative_parts = [BASE_NEGATIVE_PROMPT]
    if ground_snow:
        negative_parts.insert(0, "falling snowflakes, blizzard, white specks on windshield")
    if rain_surface:
        negative_parts.insert(0, "thick white rain lines, smeared windshield, mirror-like asphalt")
    if resolved_time == "daytime":
        negative_parts.append(DAYTIME_NEGATIVE_ADDITION)
    elif resolved_time == "night":
        negative_parts.append(NIGHT_NEGATIVE_ADDITION)

    weather_neg = WEATHER_NEGATIVE_ADDITIONS.get(resolved_weather)
    if weather_neg:
        negative_parts.append(weather_neg)

    negative_prompt = ", ".join(negative_parts)

    return PromptPair(
        positive_prompt=positive_prompt,
        negative_prompt=negative_prompt,
        scene=scene,
        source_time=source_time,
        source_weather=source_weather,
        target_time=resolved_time,
        target_weather=resolved_weather,
    )
