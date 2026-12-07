# Glossary

Domain terms used in the code and docs. Code names are in brackets.

| Term | Meaning |
|---|---|
| **Weather** (`Weather`) | The slider settings for one generation: CARLA `WeatherParameters` names (`cloudiness`, `precipitation`, `fog_density`, `wetness`, `sun_altitude_angle`, `sun_azimuth_angle`) plus `snow`, `seed` and the source time of day. |
| **Source / target time of day** | `daytime`, `dawn/dusk` or `night`. The source is the input image's time (given, or guessed from brightness); the target follows from `sun_altitude_angle` (below -10 night, -10 to 0 dusk, else daytime). |
| **Edit plan** (`EditPlan`) | What runs on one image, decided once from the resolved Weather: the edit path, the weather flags and, after segmentation, the scene class. Every pipeline step reads the plan instead of the sliders. |
| **Edit path** (`EditPlan.path`) | The change of time of day: `night_to_day` (experimental), `day_to_night`, `day_to_dusk` (with `DUSK_PRIOR`), `time_change` (any other change, exposure relight only) or `same_time` (weather-only edit). |
| **Winter edit** (`EditPlan.winter`) | Snow on any path except night to day: winter prompt and, outside tunnels, snow cover before diffusion and falling snow after it. |
| **Scene class** (`EditPlan.scene`) | SegFormer's guess of the scene type (`city street`, `highway`, `residential`, `tunnel`). Day-to-night and winter prompts lock to it; a tunnel turns off snow cover, falling snow and the rain prior. |
| **Scene segmentation** (`SceneSegmentation`) | What SegFormer found in one image: sky, road, vehicle, foreground and streetlight masks plus the scene class. Without the model it is empty and says why (`error`), so the scene priors still run. |
| **Scene prior** | Physics edit before diffusion that gives the model a start in the target condition: relight (night, dusk, night to day), overcast sky, winter snow cover, rain grade with wet road. |
| **Box pinning** | Holding the latents inside ground-truth boxes to the input for part of the denoising run, longer for small boxes, so labeled objects are not redrawn. |
| **Physics layer** | Effects added after diffusion that cannot move objects: fog, rain streaks, snowflakes. |
