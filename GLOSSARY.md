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
| **Generation run** (`runGeneration`, `FinishedRun`) | One generation as the browser sees it: start the job, follow its steps, end with the result (or a failure text) and the time it took. Single, Batch and Regenerate all use it. |
| **Batch run** (`createBatchRun`, `features/batch/model/batchRun.ts`) | Many photos in one Weather, made as Generation runs two at a time. Owns the items, pause, resume, cancel the rest and the measured seconds per mode; every finished image is handed to the review queue. Lives outside React; the batch view only renders it. |
| **Review queue** (`createReviewQueue`, `features/review/model/reviewQueue.ts`) | Every image sent to review with the reviewer's call on it (keep as is, keep with fixed labels, dump). Saved in this browser (IndexedDB); a failed save is shown and the queue keeps working in memory. One per app, made by the app shell; lives outside React. |
| **Run timing** (`createRunTiming`, `shared/lib/runTiming.ts`) | How long one image takes per mode (preview, diffusion): the last single run or the mean of the last batch, else the typical time. One per app, shared by single and batch, so either one improves the other's time estimate. |
| **Checked generation** (`generate_and_check`, `CheckedGeneration`) | One photo through describe, generate and check, with the rule that a failing description or check never loses the generated image. Both API endpoints run it. |
| **Details restored** (`relight_details`) | The generator's last step: the photo's own edges and signs brought back under the new light, most strongly inside the labeled boxes. |
| **Physics layer** | Effects added after diffusion that cannot move objects: fog, rain streaks, snowflakes. |
