"""generate(): plan -> depth -> scene priors -> diffusion (or the physics-only preview) ->
detail restore -> physics, and the meta dict of what actually ran."""

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
from PIL import Image

from . import physics as physics_settings  # PREVIEW_SUN_SHADING, read at call time
from . import progress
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
from .preservation import relight_details
from .prompt import build_prompt
from .restore import restore_visible_object_details
from .scene import Precondition, SceneMasks, precondition_scene
from .segmentation import colorize_segmentation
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
    preservation: bool = False,
):
    """Turn img into the weather w describes, keeping its geometry so the original boxes stay valid.

    Returns (image, meta), or (image, meta, intermediates) with return_intermediates=True.
    use_diffusion=False runs the CPU physics-only preview; without torch installed it uses a
    ramp instead of the depth model (meta "depth_source"). protected_boxes: GT boxes
    (x1, y1, x2, y2 or BDD label dicts), pinned during denoising when box_pin=True.
    The *_effect_scale arguments override the post-diffusion physics strength (None = module
    defaults). The dusk and rain priors are flags in weather_gen.plan (DUSK_PRIOR, RAIN_PRIOR).
    preservation=True runs E, which preserves source contours under the generated lighting.
    models: the depth, segmentation and diffusion adapters (default shared_models();
    Models.offline() runs the preview without any model)."""
    if preservation:
        protected_boxes = tuple(() if protected_boxes is None else protected_boxes)
    img = img.convert("RGB")
    plan = EditPlan.for_image(w, img)
    w = plan.weather
    resolved_device = detect_device(device)
    models = models or shared_models()

    depth = _estimate_depth(img, plan, models, resolved_device, use_diffusion)
    distance = 1.0 - depth.disparity
    if progress.active():
        progress.report("depth", image=colorize_depth(depth.disparity, img.size))

    if use_diffusion and resolved_device == "mps":
        models.depth.release(resolved_device)

    pre: Optional[Precondition] = None
    masks = SceneMasks(clean_source=img)
    if precondition or not use_diffusion:
        pre = precondition_scene(
            img,
            plan,
            protected_boxes=protected_boxes,
            sky_region=sky_region,
            disparity=depth.disparity,
            for_diffusion=use_diffusion,
            models=models,
        )
        masks, plan = pre.masks, pre.plan  # the plan now knows the scene class
    pre_img = pre.image if pre is not None else None
    if progress.active():
        seg = masks.segmentation
        progress.report(
            "scene",
            scene=plan.scene,
            image=colorize_segmentation(seg, img) if seg is not None else None,
            error=seg.error if seg is not None else "scene priors are off",
        )

    if use_diffusion:
        diffused_img, run = diffuse(
            img,
            plan,
            depth.disparity,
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
            disparity=depth.disparity,
            masks=masks,
        )
        # label-safe physics after diffusion: it cannot move objects
        scales = PhysicsScales.after_diffusion(fog_effect_scale, precip_effect_scale, snow_effect_scale)
    else:
        base = pre_img if pre_img is not None else img
        # The preview never runs the model: report the prompt it would use, but no strength.
        prompt, negative, _, _ = build_prompt(plan, preconditioned=pre_img is not None)
        run = DiffusionRun.preview(prompt, negative, diffusion_work_size(img.size, resolved_device, False))
        progress.report(
            "prompt",
            prompt=prompt,
            negative=negative,
            dropped=[],
            strength=None,
            scales=None,
            work_size=list(run.work_size),
        )
        c_map, d_map = control_maps(
            img,
            plan,
            depth.disparity,
            run.work_size,
            masks=masks,
            protected_boxes=protected_boxes,
        )
        progress.report("controls", canny=c_map, depth=d_map)
        scales = PhysicsScales()  # preview: the plain physics model

    d_final, physics_run = _apply_physics(base, plan, distance, scales, preview=not use_diffusion)
    final_img = d_final
    if progress.active():
        progress.report("physics", image=d_final)
    if preservation:
        final_img, protection = relight_details(img, d_final, protected_boxes, plan=plan)
        if progress.active():
            progress.report("details", image=final_img, before=d_final)
    meta = build_meta(plan, pre, masks, run, depth, physics_run, device=resolved_device, used_diffusion=use_diffusion)
    if preservation:
        meta["implementation"] = "E"
        meta["preservation"] = protection

    if not return_intermediates:
        return final_img, meta

    intermediates = {
        "preconditioned": pre_img if pre_img is not None else img,
        "depth_color": colorize_depth(depth.disparity, img.size),
        "depth_control": d_map.resize(img.size, Image.Resampling.BILINEAR),
        "canny": c_map.resize(img.size, Image.Resampling.NEAREST),
        "before_physics": base,  # diffusion output or the preconditioned preview
    }
    if preservation:
        # Reuse the same diffusion output, weather seed and settings for an aligned D/E comparison.
        intermediates["d_final"] = d_final
    return final_img, meta, intermediates


@dataclass(frozen=True)
class DepthEstimate:
    disparity: np.ndarray  # 0..1, 1 = closest
    source: str  # depth model id, or "ramp" (preview without a depth model)
    error: Optional[str] = None  # why the preview fell back to the ramp


def _estimate_depth(
    img: Image.Image, plan: EditPlan, models: Models, device: str, use_diffusion: bool
) -> DepthEstimate:
    """Depth from models.depth. Without torch or a downloadable model the preview falls back to
    a ramp; diffusion raises instead (it cannot run without the depth model)."""
    try:
        disparity = models.depth.estimate(img, device=device, source_timeofday=plan.source_time)
        return DepthEstimate(disparity, models.depth.model_id or "depth_model")
    except ImportError as e:
        if use_diffusion:
            raise RuntimeError(
                f"diffusion needs torch, transformers and diffusers ({e}); "
                "install requirements-gpu.txt or call generate(..., use_diffusion=False)"
            ) from e
        return DepthEstimate(ramp_disparity(img.size), "ramp", f"ImportError: {e}")
    except OSError as e:  # depth model not downloadable (offline host)
        if use_diffusion:
            raise
        print(f"[weather_gen] depth model unavailable ({e}); the preview uses a depth ramp")
        return DepthEstimate(ramp_disparity(img.size), "ramp", f"OSError: {e}")


@dataclass(frozen=True)
class PhysicsRun:
    """What the physics layer applied."""

    scales: PhysicsScales
    sun_shading: Optional[float]  # strength applied (preview only); None after diffusion
    snow_skipped: bool  # falling snow left out (tunnel)


def _apply_physics(
    base: Image.Image, plan: EditPlan, distance: np.ndarray, scales: PhysicsScales, *, preview: bool
) -> tuple[Image.Image, PhysicsRun]:
    """Sun shading (preview only: diffusion relights the scene itself), rain streaks, snowflakes
    and fog on top of base. None of them moves an object."""
    w = plan.weather
    target_time = plan.target_time
    arr = np.array(base)
    sun_strength = None
    if preview:
        # worked out once: the same value is applied and reported in meta
        sun_strength = sun_shading_strength(
            w.sun_altitude_angle,
            physics_settings.PREVIEW_SUN_SHADING,
            cloudiness=w.cloudiness,
            fog_density=w.fog_density,
            precipitation=w.precipitation,
        )
        arr = apply_sun_shading(arr, distance, w.sun_altitude_angle, w.sun_azimuth_angle, strength=sun_strength)
    arr = apply_rain(arr, w.precipitation, seed=w.seed, distance=distance, effect_scale=scales.precip)
    snow_skipped = plan.winter and plan.tunnel
    if not snow_skipped:
        arr = apply_snow(
            arr, w.snow, distance=distance, seed=w.seed, night=(target_time == "night"),
            effect_scale=scales.snow, ground_frost=plan.night_to_day,
        )
    arr = apply_fog(
        arr,
        distance,
        w.fog_density,
        night=(target_time == "night"),
        dusk=(target_time == "dawn/dusk"),
        snow=w.snow,
        precipitation=w.precipitation,
        effect_scale=scales.fog,
    )
    return Image.fromarray(arr), PhysicsRun(scales, sun_strength, snow_skipped)


def build_meta(
    plan: EditPlan,
    pre: Optional[Precondition],
    masks: SceneMasks,
    run: DiffusionRun,
    depth: DepthEstimate,
    physics_run: PhysicsRun,
    *,
    device: str,
    used_diffusion: bool,
) -> dict:
    """The meta dict generate() returns: every key, built from the records of what ran.
    Without scene priors (precondition=False) the PreconditionInfo keys are left out."""
    seg = masks.segmentation
    scales = physics_run.scales
    if not used_diffusion:
        mode = "depth_2_5d"
    elif run.tile:
        mode = "diffusion_controlnet_tile_depth_canny"
    else:
        mode = "diffusion_controlnet"
    work_size = run.work_size
    return {
        **asdict(plan.weather),
        **(asdict(pre.info) if pre is not None else {}),
        "mode": mode,
        "target_timeofday": plan.target_time,
        "work_resolution": f"{work_size[0]}x{work_size[1]}" if used_diffusion else None,
        # the prompts the model actually saw (after the 77-token fit)
        "prompt": run.prompt,
        "negative_prompt": run.negative,
        "strength": None if run.strength is None else round(run.strength, 3),
        "controlnet_scales": run.scales,
        "base_model": run.base_model,
        "device": device,
        "depth_source": depth.source,  # depth model id, or "ramp" (preview without a depth model)
        "depth_error": depth.error,
        "fast_lcm": run.lcm,
        "used_diffusion": bool(used_diffusion),
        "used_depth": depth.source != "ramp",
        "used_canny": bool(used_diffusion),
        "used_tile_controlnet": run.tile,
        "preconditioned": pre is not None,
        "implementation": "D",
        "box_pin": run.pin_cells > 0,
        "box_pin_skipped": run.box_pin_skipped,  # why no box was pinned (None when pinned)
        "box_pin_cells": run.pin_cells,
        "fog_effect_scale": scales.fog,
        "precip_effect_scale": scales.precip,
        "snow_effect_scale": scales.snow,
        # strength actually applied (preview only): 0 with the sun at or below the horizon,
        # or when cloud, fog or rain make it too weak
        "sun_shading": None if physics_run.sun_shading is None else round(physics_run.sun_shading, 3),
        "dusk_prior": pre is not None and pre.info.relighting == "dusk_twilight_grade",
        "rain_prior": pre.info.rain_prior if pre is not None else "off",
        "scene": plan.scene,  # SegFormer scene class; "tunnel" turns off snow cover, flakes and the rain prior
        "snow_skipped": "tunnel" if physics_run.snow_skipped else None,
        # True / False (priors ran without SegFormer); None when no prior ran (precondition=False)
        "segmentation": seg.available if seg is not None else None,
        "segmentation_error": seg.error if seg is not None else None,
        # pin times actually used (night sources are scaled by BOX_PIN_NIGHT_SOURCE)
        "box_pin_small": run.box_pin_small,
        "box_pin_large": run.box_pin_large,
        "prompt_dropped": run.prompt_dropped,
        "negative_dropped": run.negative_dropped,
    }


def generate_e(img: Image.Image, w: Weather, *args, **kwargs):
    """Relight source contours with the same generator and settings as D."""
    return generate(img, w, *args, preservation=True, **kwargs)


def strength_sweep(img: Image.Image, w: Weather, strengths=(0.36, 0.44, 0.52, 0.60), **kwargs):
    """Run generate() once per strength (defaults span STRENGTH_RANGE) for kept-rate vs strength."""
    return [(s, *generate(img, w, strength_override=s, **kwargs)) for s in strengths]
