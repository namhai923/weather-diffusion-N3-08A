"""generate(): plan -> depth -> scene priors -> diffusion (or the physics-only preview) ->
detail restore -> physics, and the meta dict of what actually ran."""

from dataclasses import asdict
from typing import Optional

import numpy as np
from PIL import Image

from . import physics as physics_settings  # PREVIEW_SUN_SHADING, read at call time
from .depth import colorize_depth, ramp_disparity
from .device import detect_device
from .diffusion import DiffusionRun, control_maps, diffuse, diffusion_work_size
from .models import Models, shared_models
from .physics import (
    PhysicsScales,
    apply_fog,
    apply_rain,
    apply_snow,
    apply_sun_shading,
    sun_shading_strength,
)
from .plan import EditPlan
from .prompt import build_prompt
from .restore import restore_visible_object_details
from .scene import SceneMasks, precondition_scene
from .weather import Weather


def generate(
    img: Image.Image,
    w: Weather,
    use_diffusion: bool = True,
    strength_override: Optional[float] = None,
    *,
    device: Optional[str] = None,
    fast_lcm: bool = False,
    steps: Optional[int] = None,
    protected_boxes=(),
    sky_region=None,
    precondition: bool = True,
    return_intermediates: bool = False,
    box_pin: bool = True,
    fog_effect_scale: Optional[float] = None,
    precip_effect_scale: Optional[float] = None,
    snow_effect_scale: Optional[float] = None,
    models: Optional[Models] = None,
):
    """Turn img into the weather w describes, keeping its geometry so the original boxes stay valid.

    Returns (image, meta), or (image, meta, intermediates) with return_intermediates=True.
    use_diffusion=False runs the CPU physics-only preview; without torch installed it uses a
    ramp instead of the depth model (meta "depth_source"). protected_boxes: GT boxes
    (x1, y1, x2, y2 or BDD label dicts), pinned during denoising when box_pin=True.
    The *_effect_scale arguments override the post-diffusion physics strength (None = module
    defaults). The dusk and rain priors are flags in weather_gen.plan (DUSK_PRIOR, RAIN_PRIOR).
    models: the depth, segmentation and diffusion adapters (default shared_models();
    Models.offline() runs the preview without any model)."""
    img = img.convert("RGB")
    plan = EditPlan.for_image(w, img)
    w = plan.weather
    resolved_device = detect_device(device)
    models = models or shared_models()

    depth_error = None
    try:
        disparity = models.depth.estimate(img, device=resolved_device, source_timeofday=plan.source_time)
        depth_source = models.depth.model_id or "depth_model"
    except ImportError as e:
        if use_diffusion:
            raise RuntimeError(
                f"diffusion needs torch, transformers and diffusers ({e}); "
                "install requirements-gpu.txt or call generate(..., use_diffusion=False)"
            ) from e
        disparity, depth_source, depth_error = ramp_disparity(img.size), "ramp", f"ImportError: {e}"
    except OSError as e:  # depth model not downloadable (offline host)
        if use_diffusion:
            raise
        print(f"[weather_gen] depth model unavailable ({e}); the preview uses a depth ramp")
        disparity, depth_source, depth_error = ramp_disparity(img.size), "ramp", f"OSError: {e}"
    distance = 1.0 - disparity

    if use_diffusion and resolved_device == "mps":
        models.depth.release(resolved_device)

    pre_img, pre_info, masks = None, {}, SceneMasks(clean_source=img)
    if precondition or not use_diffusion:
        pre_img, pre_info, masks = precondition_scene(
            img,
            plan,
            protected_boxes=protected_boxes,
            sky_region=sky_region,
            disparity=disparity,
            for_diffusion=use_diffusion,
            return_masks=True,
            models=models,
        )

    seg_info = masks.seg_info or {}
    plan = plan.with_scene(seg_info.get("scene"))

    if use_diffusion:
        diffused_img, run = diffuse(
            img,
            plan,
            disparity,
            steps=steps,
            strength_override=strength_override,
            device=resolved_device,
            fast_lcm=fast_lcm,
            preconditioned_img=pre_img,
            protected_boxes=protected_boxes,
            masks=masks,
            box_pin=box_pin,
            models=models,
        )
        c_map, d_map = run.c_map, run.d_map
        base = restore_visible_object_details(
            diffused_img,
            img,
            pre_img if pre_img is not None else masks.clean_source,
            plan,
            disparity=disparity,
            masks=masks,
        )
        # label-safe physics after diffusion: it cannot move objects
        physics = PhysicsScales.after_diffusion(fog_effect_scale, precip_effect_scale, snow_effect_scale)
    else:
        base = pre_img if pre_img is not None else img
        # The preview never runs the model: report the prompt it would use, but no strength.
        prompt, negative, _, _ = build_prompt(plan, preconditioned=pre_img is not None)
        run = DiffusionRun.preview(prompt, negative, diffusion_work_size(img.size, resolved_device, False))
        c_map, d_map = control_maps(
            img,
            plan,
            disparity,
            run.work_size,
            masks=masks,
            protected_boxes=protected_boxes,
        )
        physics = PhysicsScales()  # preview: the plain physics model

    target_time = plan.target_time
    arr = np.array(base)
    sun_strength = None  # preview only: diffusion relights the scene itself
    if not use_diffusion:
        # worked out once: the same value is applied and reported in meta
        sun_strength = sun_shading_strength(
            w.sun_altitude_angle,
            physics_settings.PREVIEW_SUN_SHADING,
            cloudiness=w.cloudiness,
            fog_density=w.fog_density,
            precipitation=w.precipitation,
        )
        arr = apply_sun_shading(arr, distance, w.sun_altitude_angle, w.sun_azimuth_angle, strength=sun_strength)
    arr = apply_rain(arr, w.precipitation, seed=w.seed, distance=distance, effect_scale=physics.precip)
    snow_skipped = plan.winter and plan.tunnel
    if not snow_skipped:
        arr = apply_snow(
            arr, w.snow, distance=distance, seed=w.seed, night=(target_time == "night"),
            effect_scale=physics.snow, ground_frost=plan.night_to_day,
        )
    arr = apply_fog(
        arr,
        distance,
        w.fog_density,
        night=(target_time == "night"),
        dusk=(target_time == "dawn/dusk"),
        snow=w.snow,
        precipitation=w.precipitation,
        effect_scale=physics.fog,
    )

    final_img = Image.fromarray(arr)
    if not use_diffusion:
        mode = "depth_2_5d"
    elif run.tile:
        mode = "diffusion_controlnet_tile_depth_canny"
    else:
        mode = "diffusion_controlnet"
    work_size = run.work_size
    meta = {
        **asdict(w),
        **pre_info,
        "mode": mode,
        "target_timeofday": target_time,
        "work_resolution": f"{work_size[0]}x{work_size[1]}" if use_diffusion else None,
        # the prompts the model actually saw (after the 77-token fit)
        "prompt": run.prompt,
        "negative_prompt": run.negative,
        "strength": None if run.strength is None else round(run.strength, 3),
        "controlnet_scales": run.scales,
        "base_model": run.base_model,
        "device": resolved_device,
        "depth_source": depth_source,  # depth model id, or "ramp" (preview without a depth model)
        "depth_error": depth_error,
        "fast_lcm": run.lcm,
        "used_diffusion": bool(use_diffusion),
        "used_depth": depth_source != "ramp",
        "used_canny": bool(use_diffusion),
        "used_tile_controlnet": run.tile,
        "preconditioned": bool(pre_img is not None),
        "implementation": "D",
        "box_pin": run.pin_cells > 0,
        "box_pin_skipped": run.box_pin_skipped,  # why no box was pinned (None when pinned)
        "box_pin_cells": run.pin_cells,
        "fog_effect_scale": physics.fog,
        "precip_effect_scale": physics.precip,
        "snow_effect_scale": physics.snow,
        # strength actually applied (preview only): 0 with the sun at or below the horizon,
        # or when cloud, fog or rain make it too weak
        "sun_shading": None if sun_strength is None else round(sun_strength, 3),
        "dusk_prior": pre_info.get("relighting") == "dusk_twilight_grade",
        "rain_prior": pre_info.get("rain_prior", "off"),
        "scene": plan.scene,  # SegFormer scene class; "tunnel" turns off snow cover, flakes and the rain prior
        "snow_skipped": "tunnel" if snow_skipped else None,
        # True / False (priors ran without SegFormer); None when no prior ran (precondition=False)
        "segmentation": seg_info.get("available"),
        "segmentation_error": seg_info.get("error"),
        # pin times actually used (night sources are scaled by BOX_PIN_NIGHT_SOURCE)
        "box_pin_small": run.box_pin_small,
        "box_pin_large": run.box_pin_large,
        "prompt_dropped": run.prompt_dropped,
        "negative_dropped": run.negative_dropped,
    }

    if not return_intermediates:
        return final_img, meta

    intermediates = {
        "preconditioned": pre_img if pre_img is not None else img,
        "depth_color": colorize_depth(disparity, img.size),
        "depth_control": d_map.resize(img.size, Image.Resampling.BILINEAR),
        "canny": c_map.resize(img.size, Image.Resampling.NEAREST),
        "before_physics": base,  # diffusion + detail restore (or the preconditioned preview)
    }
    return final_img, meta, intermediates


def strength_sweep(img: Image.Image, w: Weather, strengths=(0.36, 0.44, 0.52, 0.60), **kwargs):
    """Run generate() once per strength (defaults span STRENGTH_RANGE) for kept-rate vs strength."""
    return [(s, *generate(img, w, strength_override=s, **kwargs)) for s in strengths]
