# Weather Diffusion (N3-08A)

A controllable weather generator for labeled driving images (BDD100K). It turns clear-day
images into night, dusk, rain, fog and snow **while keeping the original bounding boxes
valid**, so the existing labels can be reused for the new image without editing.

Core principle: *change the light, never the geometry, then measure that you didn't.*

The project is judged on two numbers:

- the share of generated images whose labels are still correct (confirmed by human review);
- the number of labeled images produced per hour.

Repository layout, how to run the project and the CI/CD workflow are in
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

[MVP mưa đêm: hướng dẫn tái lập, QC cục bộ và kết quả YOLO](docs/mvp/README.md)

## How it works

The generator runs img2img on a photoreal Stable Diffusion 1.5 model (Realistic Vision 5.1)
guided by three ControlNets: Canny protects object outlines, Depth protects the layout and
far objects with weak edges, and Tile (released early) keeps colours and textures. Around
the diffusion step:

1. **Sliders to prompt.** Weather is set with the CARLA `WeatherParameters` names
   (`cloudiness`, `precipitation`, `fog_density`, `wetness`, `sun_altitude_angle`,
   `sun_azimuth_angle`) plus `snow`. They map to prompt phrases and an edit strength.
   Weather and time phrases go first, and the prompt is fitted to CLIP's 77 tokens.
2. **Depth.** Depth Anything V2 runs once per image; the depth map feeds the Depth
   ControlNet, the scene priors and the fog.
3. **Scene priors before diffusion.** SegFormer masks (sky, road, vehicles) drive a physics
   start for the target condition: relighting for night and dusk, an overcast sky, a rain
   grade with a wet road and reflections, and snow cover. The model then starts from the
   target weather instead of a sunny image.
4. **Box pinning.** During denoising the ground-truth boxes are held to the input for part
   of the run, longer for small boxes, so labeled objects are not redrawn.
5. **Physics after diffusion.** Fog (Koschmieder model on the depth map), rain streaks and
   snowflakes are added last. They cannot move objects, so they keep labels intact and give
   exact, continuous control.

Every output comes with a metadata record of what actually ran (prompts, strength, pinned
boxes, models loaded), so results can be reproduced and audited.

## Research and design decisions

- **Diffusion, not GAN translation or simulation.** The topic asks for diffusion-based
  edits that keep the layout. ControlNet img2img is training-free, runs on a free Kaggle T4
  and supports slider control.
- **Clear-day sources only.** Day to night or rain removes information, which is easy.
  Night to day has to invent detail, which breaks labels; it is kept as an experiment only.
- **Physics where possible.** Fog, rain streaks and snowflakes are physics, not diffusion,
  because physics cannot move an object.
- **Rejected options.** 2D to 3D to CARLA and back (BDD has no 3D boxes, and CARLA renders
  its own assets); NVIDIA Cosmos Transfer (needs an H100-class GPU); large instruction
  editors such as FLUX Kontext or Qwen-Image-Edit (too large for a T4, weak numeric control).

## Development and benchmark

Four implementations were built and benchmarked on Kaggle (GPU T4) with the same BDD100K
images and the same checks: a detector compares labels before and after generation, CLIP
checks the target weather, and image-quality scores check realism.

| Implementation | Idea |
|---|---|
| A | Canny + Depth ControlNet img2img, physics fog/rain/sun after diffusion |
| B | CLIP scene lock and a physics prior before diffusion |
| C | Triple ControlNet (Canny + Depth + Tile), relighting and detail restore |
| D | C plus the best ideas of A and B |

D won and is the generator in this repository:

| Metric | Result |
|---|---|
| Labels kept (before the physics layer) | D 0.665 vs C 0.586 |
| CLIP weather check pass rate | 0.977 |
| Useful images per hour (pass threshold 0.7) | D 82.7 vs A 49 |

D was improved in steps, each tested on the benchmark:

- **D v1** added box pinning (from A), stronger fog and rain physics after diffusion, and a
  dusk prior (from B). Labels kept: 0.675, but the rain CLIP pass rate was only 0.375.
- **D v2** fixed rain. The long prompts were silently cut at 77 tokens and lost the rain
  words, so prompts now put weather first and are fitted to the limit. A rain grade before
  diffusion (wet road, reflections) gives the model a rainy start, and large boxes are
  pinned longer. Labels kept: 0.665; CLIP pass rate 0.977 overall and 1.0 for rain.
- **D v3** tried a night-to-day flare fix. It gave no visible gain, lost the only box of one
  image and failed the day check on another, so it was removed.

A later code-quality pass was benchmarked again against D v2: no regression.

**Known limits.** Small and far objects (traffic lights, distant pedestrians) are the main
source of lost labels. Night images keep fewer labels (0.56). One crowded parked-car image
fails with every implementation.

**Verification.** `backend/verify` checks every generated image the way the benchmark did:
a detector (YOLO) on the original and the generated image, a fair baseline of the labels the
detector finds on the original, Hungarian matching of those labels on the generated image,
a layout check and a CLIP weather check, then pass / review / reject with the reasons. A
batch run reports the kept rate by condition and object size, and images per hour (see
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)). The API runs the same check on every result
and returns it with the image; the web app shows the decision, the reasons and the kept,
lost and new boxes. The check never drops an image: a human makes the final call.

**Still to do.** A GPU verification run on a larger BDD100K sample, calibration of the pass
thresholds against human review, and per-condition throughput on the T4.
