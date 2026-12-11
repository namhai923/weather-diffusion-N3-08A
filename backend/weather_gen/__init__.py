"""weather_gen - controllable weather generator for labeled driving images (BDD100K).

Turns a clear-day image into night, dusk, rain, fog or snow without moving objects, so the
original bounding boxes stay valid. Main entry point:

    generate(img, Weather(...), protected_boxes=boxes) -> (PIL image, same size as input; meta dict)

Pipeline (one module each):
    weather      Weather sliders (CARLA WeatherParameters names, plus snow)
    plan         EditPlan: edit path and weather flags, decided once per image
    prompt       prompt, negative and strength; weather phrases first, fitted to CLIP's 77 tokens
    depth        Depth Anything V2 (Base, Small fallback), computed once and reused
    scene        scene priors before diffusion (SegFormer-B0 ADE20K masks, sky from sky):
                 night lamp removal and Retinex relighting, dusk grade, overcast sky, rain grade
                 with wet road and reflections, winter snow cover
    diffusion    Canny + Depth + Tile ControlNet img2img (1024x576 on GPUs with >= 10 GB),
                 DPM++ 2M Karras; ground-truth boxes pinned to the input latents for part of the run
    restore      fine source detail restored after diffusion
    physics      2.5D physics after diffusion: rain streaks, snowflakes, fog
    pipeline     generate() ties the steps together and records what ran in the meta dict

Models (depth, segmentation, diffusion) sit behind one seam, weather_gen.models: generate()
uses shared_models() unless given a Models bundle; Models.offline() runs without any model.

generate(..., use_diffusion=False) is a CPU physics-only preview. Diffusion runs on CUDA or
Apple MPS. Settings live in the module that uses them (set them there, e.g.
weather_gen.plan.RAIN_PRIOR = False): diffusion (BOX_PIN_*, STRENGTH_RANGE, *_WEIGHT),
physics (*_EFFECT_SCALE, PREVIEW_SUN_SHADING), plan (DUSK_PRIOR, RAIN_PRIOR).
The development history and benchmark results are in README.md.

generate_e() uses the same generator as D and relights source contours under the target weather.
"""

from .controlnet import ControlNetPipeline
from .depth import DepthAnything, RampDepth
from .device import detect_device
from .diffusion import DiffusionRun, diffuse
from .models import Models, shared_models
from .physics import PhysicsScales, apply_fog, apply_rain, apply_snow, apply_sun_shading
from .pipeline import generate, generate_e, strength_sweep
from .plan import EditPath, EditPlan
from .prompt import build_prompt
from .scene import Precondition, PreconditionInfo, SceneMasks, precondition_scene
from .segmentation import NoSegmentation, SceneSegmentation, SegFormer, SegModelUnavailable
from .weather import (
    TARGET_ALTITUDES,
    TIME_LABELS,
    WEATHER_FIELDS,
    WEATHER_PRESETS,
    TimeOfDay,
    Weather,
)

__all__ = [
    "ControlNetPipeline",
    "DepthAnything",
    "DiffusionRun",
    "EditPath",
    "EditPlan",
    "Models",
    "NoSegmentation",
    "PhysicsScales",
    "Precondition",
    "PreconditionInfo",
    "RampDepth",
    "SceneMasks",
    "SceneSegmentation",
    "SegFormer",
    "SegModelUnavailable",
    "TARGET_ALTITUDES",
    "TIME_LABELS",
    "TimeOfDay",
    "WEATHER_FIELDS",
    "WEATHER_PRESETS",
    "Weather",
    "apply_fog",
    "apply_rain",
    "apply_snow",
    "apply_sun_shading",
    "build_prompt",
    "detect_device",
    "diffuse",
    "generate",
    "generate_e",
    "precondition_scene",
    "shared_models",
    "strength_sweep",
]
