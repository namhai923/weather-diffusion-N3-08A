"""What the uploaded photo looks like before generation: its time of day and weather.

The generator needs to know the photo's time of day (a night photo turned into "clear day"
takes the night -> day path), and it expects clear-weather photos. OpenCLIP answers both
zero-shot: the softmax over one text per class. Without CLIP the time of day falls back to
weather_gen's brightness rule and the weather stays unknown.

Classes follow BDD100K's attributes, so `python -m verify source` can measure the accuracy
against BDD labels (partly cloudy counts as clear, undefined is skipped).
"""

import csv
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Protocol, Sequence

from PIL import Image

from weather_gen.imaging import infer_timeofday

TIME_TEXTS = {
    "daytime": "a photo of a street in daylight",
    "dawn/dusk": "a photo of a street at dusk",
    "night": "a photo of a street at night",
}

WEATHER_TEXTS = {
    "clear": "a photo of a street in clear weather",
    "overcast": "a photo of a street under an overcast sky",
    "rainy": "a photo of a street in the rain",
    "foggy": "a photo of a street in dense fog",
    "snowy": "a photo of a street in snow",
}

# weather the generator does not expect on its input (it adds weather to a clear photo)
NOT_CLEAR = ("rainy", "foggy", "snowy")

# BDD100K attribute values -> the classes above (None: not comparable)
BDD_WEATHER = {
    "clear": "clear",
    "partly cloudy": "clear",
    "overcast": "overcast",
    "rainy": "rainy",
    "foggy": "foggy",
    "snowy": "snowy",
}
BDD_TIME = {"daytime": "daytime", "dawn/dusk": "dawn/dusk", "night": "night"}


class Classifier(Protocol):
    def classify(self, img: Image.Image, texts: Sequence[str]) -> list[float]: ...


@dataclass
class SourceLook:
    timeofday: str  # daytime | dawn/dusk | night
    weather: Optional[str]  # clear | overcast | rainy | foggy | snowy, None when unknown
    method: str  # "clip" or "brightness" (CLIP unavailable)
    timeofday_scores: dict[str, float] = field(default_factory=dict)
    weather_scores: dict[str, float] = field(default_factory=dict)
    error: Optional[str] = None  # why CLIP was not used

    @property
    def not_clear(self) -> bool:
        return self.weather in NOT_CLEAR

    def to_dict(self) -> dict:
        return {**asdict(self), "not_clear": self.not_clear}


def _pick(scores: dict[str, float]) -> str:
    return max(scores, key=scores.get)


def describe_source(img: Image.Image, judge: Optional[Classifier]) -> SourceLook:
    """Time of day and weather of `img` by CLIP zero-shot (brightness rule without CLIP)."""
    if judge is None or not hasattr(judge, "classify"):
        return SourceLook(
            infer_timeofday(img), None, "brightness", error="no CLIP model configured"
        )
    rgb = img.convert("RGB")
    time_p = judge.classify(rgb, list(TIME_TEXTS.values()))
    weather_p = judge.classify(rgb, list(WEATHER_TEXTS.values()))
    time_scores = {k: round(float(p), 3) for k, p in zip(TIME_TEXTS, time_p, strict=True)}
    weather_scores = {k: round(float(p), 3) for k, p in zip(WEATHER_TEXTS, weather_p, strict=True)}
    return SourceLook(
        _pick(time_scores), _pick(weather_scores), "clip", time_scores, weather_scores
    )


def evaluate(
    items: Iterable[tuple[Path, Optional[str], Optional[str]]],
    judge: Optional[Classifier],
    out_csv: Optional[Path] = None,
) -> dict:
    """Accuracy of describe_source against BDD attributes.

    items: (image path, BDD weather, BDD timeofday). Values BDD leaves undefined, or that have
    no class here, are not counted for that attribute. Returns per attribute the number
    compared, the accuracy and the confusion counts {(truth, guess): n}.
    """
    rows = []
    confusion = {"timeofday": Counter(), "weather": Counter()}
    for path, bdd_weather, bdd_time in items:
        with Image.open(path) as img:
            look = describe_source(img, judge)
        truth = {
            "timeofday": BDD_TIME.get(bdd_time or ""),
            "weather": BDD_WEATHER.get(bdd_weather or ""),
        }
        guess = {"timeofday": look.timeofday, "weather": look.weather}
        for key in confusion:
            if truth[key] is not None and guess[key] is not None:
                confusion[key][(truth[key], guess[key])] += 1
        rows.append(
            {
                "image": path.name,
                "bdd_timeofday": bdd_time,
                "timeofday": look.timeofday,
                "bdd_weather": bdd_weather,
                "weather": look.weather,
                "method": look.method,
            }
        )
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["image"])
            writer.writeheader()
            writer.writerows(rows)
    result = {"images": len(rows)}
    for key, counts in confusion.items():
        n = sum(counts.values())
        right = sum(v for (t, g), v in counts.items() if t == g)
        result[key] = {
            "compared": n,
            "accuracy": round(right / n, 3) if n else None,
            "confusion": {f"{t} -> {g}": v for (t, g), v in sorted(counts.items())},
        }
    return result
