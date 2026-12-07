"""Target conditions of a verification batch: the Weather to generate and the CLIP text that
should describe the result."""

from dataclasses import dataclass

import weather_gen as wg


@dataclass(frozen=True)
class Condition:
    tag: str  # file name tag and report key, e.g. "rain"
    weather: wg.Weather
    target_text: str  # what the generated image should look like to CLIP


# tag -> (preset, target time of day, CLIP target text)
_CONDITIONS = {
    "night": ("clear", "night", "a photo of a street at night"),
    "dusk": ("clear", "dawn/dusk", "a photo of a street at dusk"),
    "rain": ("heavy_rain", "daytime", "a photo of a street in heavy rain"),
    "fog": ("foggy", "daytime", "a photo of a street in dense fog"),
    "snow": ("snowy", "daytime", "a photo of a snowy street"),
}
CONDITION_TAGS = tuple(_CONDITIONS)


def condition(tag: str, *, seed: int = 42) -> Condition:
    """The Condition for tag (one of CONDITION_TAGS), from a clear-day source."""
    if tag not in _CONDITIONS:
        raise ValueError(f"unknown condition '{tag}'; choose from {', '.join(CONDITION_TAGS)}")
    preset, target_time, text = _CONDITIONS[tag]
    weather = wg.Weather.from_preset(
        preset, target_time=target_time, source_time="daytime", seed=seed
    )
    return Condition(tag, weather, text)
