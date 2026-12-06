"""EditPlan: which edit runs on one image (edit path, weather flags, scene class), decided
once from the resolved Weather. Every step reads the plan instead of the sliders."""

from dataclasses import dataclass, replace
from typing import Literal, Optional

from PIL import Image

from .weather import Weather

DUSK_PRIOR = True
RAIN_PRIOR = True  # wet road, reflections and storm grade before diffusion
EditPath = Literal["night_to_day", "day_to_night", "day_to_dusk", "time_change", "same_time"]


@dataclass(frozen=True)
class EditPlan:
    """Which edit runs on one image, decided once from the resolved Weather.

    Every step (prompt, scene priors, control maps, diffusion, detail restore, physics) reads
    the plan instead of re-deriving the edit from the sliders. The path is the change of time
    of day, source -> target:
        night_to_day  night source, sun at or above the horizon (experimental)
        day_to_night  daytime source, sun below -10 deg
        day_to_dusk   daytime source, sun between -10 and 0 deg, with DUSK_PRIOR on
        time_change   any other change of time of day (exposure relight only)
        same_time     weather-only edit
    Weather flags (winter, heavy weather) apply on top of the path. The scene class
    (SegFormer) is only known after segmentation and is added with with_scene().
    The tuning numbers (strength, ControlNet scales) stay in the steps that use them.
    """

    weather: Weather
    path: EditPath
    scene: Optional[str] = None

    @classmethod
    def for_image(cls, w: Weather, img: Image.Image) -> "EditPlan":
        """Plan for w applied to img (source time of day guessed from img if w leaves it unset)."""
        return cls.for_weather(w.resolved_for(img))

    @classmethod
    def for_weather(cls, w: Weather) -> "EditPlan":
        """Plan for w as given: an unset source time of day counts as no change of time."""
        source, target = w.source_timeofday, w.target_timeofday
        if source == "night" and target == "daytime":
            path = "night_to_day"
        elif source == "daytime" and target == "night":
            path = "day_to_night"
        elif DUSK_PRIOR and source == "daytime" and target == "dawn/dusk":
            path = "day_to_dusk"
        elif source and source != target:
            path = "time_change"
        else:
            path = "same_time"
        return cls(weather=w, path=path)

    def with_scene(self, scene: Optional[str]) -> "EditPlan":
        """The same plan for an image whose SegFormer scene class is scene."""
        return replace(self, scene=scene)

    @property
    def source_time(self) -> Optional[str]:
        return self.weather.source_timeofday

    @property
    def target_time(self) -> str:
        return self.weather.target_timeofday

    @property
    def night_to_day(self) -> bool:
        return self.path == "night_to_day"

    @property
    def day_to_night(self) -> bool:
        return self.path == "day_to_night"

    @property
    def crosses_day_night(self) -> bool:
        """Day <-> night: these paths have their own strength ranges (no STRENGTH_RANGE clip)."""
        return self.path in ("night_to_day", "day_to_night")

    @property
    def relights_scene(self) -> bool:
        """Paths relit by their own model (Retinex, night physics, dusk grade), not by exposure."""
        return self.path in ("night_to_day", "day_to_night", "day_to_dusk")

    @property
    def winter(self) -> bool:
        """Snow edit that uses the winter prior and winter prompt (not on the night -> day path)."""
        return self.weather.snow > 0 and not self.night_to_day

    @property
    def tunnel(self) -> bool:
        """Enclosed road tunnel: no sky, so no snow cover, falling snow or rain prior; the
        prompt describes the tunnel instead."""
        return self.scene == "tunnel"

    @property
    def locks_scene(self) -> bool:
        """Day -> night and winter edits: short photo-style prompt plus a scene structure lock."""
        return self.day_to_night or self.winter

    @property
    def prompt_scene(self) -> Optional[str]:
        """Scene class the prompt locks to (None when the path does not lock the scene)."""
        return self.scene if self.locks_scene else None

    @property
    def heavy_weather(self) -> bool:
        """Rain, fog or snow strong enough that the prompt drops "bright" and "clear visibility"."""
        w = self.weather
        return w.precipitation >= 25 or w.fog_density >= 35 or w.snow >= 25

    @property
    def heavy_day_weather(self) -> bool:
        """Daytime weather edit heavy enough for the overcast sky grade. Unlike heavy_weather,
        cloudiness counts here."""
        w = self.weather
        return (
            not self.night_to_day
            and self.target_time == "daytime"
            and (w.cloudiness >= 35 or w.precipitation >= 25 or w.snow >= 25 or w.fog_density >= 35)
        )

    @property
    def needs_sky_mask(self) -> bool:
        return self.relights_scene or self.heavy_day_weather

    @property
    def fades_sky_edges(self) -> bool:
        """Edges inside the sky are faded for night <-> day and snow (the sky gets repainted)."""
        return self.crosses_day_night or self.weather.snow > 0

    @property
    def snow_cover(self) -> bool:
        """Winter prior before diffusion and falling snow after it (skipped in tunnels)."""
        return self.winter and not self.tunnel

    @property
    def rain_prior(self) -> bool:
        """Rain grade with wet road before diffusion (RAIN_PRIOR flag)."""
        return RAIN_PRIOR and self.weather.precipitation >= 25 and not self.night_to_day and not self.tunnel
