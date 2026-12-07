"""Target conditions of a verification batch: the Weather to generate and the CLIP text that
should describe the result. target_text() gives that text for any Weather (API requests)."""

from dataclasses import dataclass
from typing import Optional

import weather_gen as wg

# minimum normalised strength (same scale as the generator's "change") for a weather to count
_WEATHER_MIN = 0.25


def target_text(w: wg.Weather) -> Optional[str]:
    """CLIP text the generated image should match better than a clear sunny day, e.g.
    "a photo of a street at night in heavy rain". None when there is nothing to check: a
    daytime target with no noticeable weather looks like the baseline text itself."""
    time = {"night": " at night", "dawn/dusk": " at dusk"}.get(w.target_timeofday, "")
    # the strongest weather, scaled like the generator's change (build_prompt)
    scores = {
        "snow": w.snow / 90,
        "rain": w.precipitation / 100,
        "fog": w.fog_density / 110,
        "wet": w.wetness / 130,
        "overcast": w.cloudiness / 180,
    }
    kind, score = max(scores.items(), key=lambda kv: kv[1])
    if score < _WEATHER_MIN:
        return f"a photo of a street{time}" if time else None
    if kind == "snow":
        return f"a photo of a snowy street{time}"
    if kind == "wet":
        return f"a photo of a wet street{time}"
    phrase = {
        "rain": "in heavy rain" if w.precipitation >= 60 else "in the rain",
        "fog": "in dense fog" if w.fog_density >= 60 else "in fog",
        "overcast": "under an overcast sky",
    }[kind]
    return f"a photo of a street{time} {phrase}"


@dataclass(frozen=True)
class Condition:
    tag: str  # file name tag and report key, e.g. "rain"
    weather: wg.Weather
    target_text: str  # what the generated image should look like to CLIP


# tag -> (preset, target time of day)
_CONDITIONS = {
    "night": ("clear", "night"),
    "dusk": ("clear", "dawn/dusk"),
    "rain": ("heavy_rain", "daytime"),
    "fog": ("foggy", "daytime"),
    "snow": ("snowy", "daytime"),
}
CONDITION_TAGS = tuple(_CONDITIONS)


def condition(tag: str, *, seed: int = 42) -> Condition:
    """The Condition for tag (one of CONDITION_TAGS), from a clear-day source."""
    if tag not in _CONDITIONS:
        raise ValueError(f"unknown condition '{tag}'; choose from {', '.join(CONDITION_TAGS)}")
    preset, target_time = _CONDITIONS[tag]
    weather = wg.Weather.from_preset(
        preset, target_time=target_time, source_time="daytime", seed=seed
    )
    return Condition(tag, weather, target_text(weather))
