"""Weather: the slider settings for one generation (CARLA WeatherParameters names, plus
snow, seed and the source time of day), and the presets."""

import json
from dataclasses import asdict, dataclass
from typing import Literal, Optional

from PIL import Image

from .imaging import infer_timeofday

# Source/target time of day. Weather.source_timeofday=None means "guess from brightness".
TimeOfDay = Literal["daytime", "dawn/dusk", "night"]
TIME_LABELS: dict[str, str] = {
    "daytime": "Daytime",
    "dawn/dusk": "Dawn / dusk",
    "night": "Night",
}
TARGET_ALTITUDES = {
    "daytime": 45.0,
    "golden_hour": 8.0,
    "dawn/dusk": -5.0,
    "night": -25.0,
}


# (label, (cloudiness, precipitation, fog_density, wetness, snow))
WEATHER_PRESETS = {
    "clear": ("Clear", (0, 0, 0, 0, 0)),
    "partly_cloudy": ("Partly cloudy", (35, 0, 0, 0, 0)),
    "overcast": ("Overcast", (85, 0, 10, 10, 0)),
    "drizzle": ("Drizzle / wet road", (70, 30, 15, 60, 0)),
    "heavy_rain": ("Heavy rain", (90, 85, 22, 90, 0)),
    "storm": ("Storm + fog", (100, 95, 32, 100, 0)),
    "foggy": ("Dense fog", (75, 0, 80, 25, 0)),
    "snowy": ("Snowfall", (85, 0, 30, 45, 80)),
}
WEATHER_FIELDS = ("cloudiness", "precipitation", "fog_density", "wetness", "snow")


@dataclass
class Weather:
    cloudiness: float = 0
    precipitation: float = 0
    fog_density: float = 0
    wetness: float = 0
    snow: float = 0
    sun_altitude_angle: float = 45
    sun_azimuth_angle: float = 0
    seed: int = 42
    # The project uses clear-day sources (CLAUDE.md §3). None = guess from image brightness.
    source_timeofday: Optional[TimeOfDay] = "daytime"

    @property
    def target_timeofday(self) -> str:
        if self.sun_altitude_angle < -10:
            return "night"
        if self.sun_altitude_angle < 0:
            return "dawn/dusk"
        return "daytime"

    def resolved_for(self, img: Image.Image) -> "Weather":
        """Return a copy with source_timeofday inferred from img if not explicitly set."""
        if self.source_timeofday in TIME_LABELS:
            return self
        data = asdict(self)
        data["source_timeofday"] = infer_timeofday(img)
        return Weather(**data)

    @classmethod
    def from_preset(
        cls,
        preset: str = "clear",
        *,
        target_time: str = "daytime",
        source_time: Optional[TimeOfDay] = "daytime",
        seed: int = 42,
        sun_azimuth_angle: float = 0,
    ) -> "Weather":
        if preset not in WEATHER_PRESETS:
            raise ValueError(f"unknown preset '{preset}'; choose one of {list(WEATHER_PRESETS)}")
        if target_time not in TARGET_ALTITUDES:
            raise ValueError(f"unknown target_time '{target_time}'; choose one of {list(TARGET_ALTITUDES)}")
        values = dict(zip(WEATHER_FIELDS, WEATHER_PRESETS[preset][1]))
        return cls(
            **values,
            sun_altitude_angle=TARGET_ALTITUDES[target_time],
            sun_azimuth_angle=sun_azimuth_angle,
            seed=seed,
            source_timeofday=source_time,
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)
