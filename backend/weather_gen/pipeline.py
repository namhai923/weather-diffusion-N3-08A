"""generate(): plan -> depth -> scene priors -> diffusion (or the physics-only preview) ->
detail restore -> physics, and the meta dict of what actually ran."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from . import physics as physics_settings  # PREVIEW_SUN_SHADING, read at call time
from . import progress
from . import scene as scene_settings  # NATURAL_NIGHT_TO_DAY, read at call time
from .depth import colorize_depth, ramp_disparity
from .device import detect_device
from .diffusion import DiffusionRun, control_maps, diffuse, diffusion_work_size
from .imaging import LUMA_WEIGHTS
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
from .scene import Precondition, SceneMasks, _box_mask, _image_seed, precondition_scene
from .segmentation import colorize_segmentation
from .weather import Weather

# Night -> day: second depth pass on the relit frame (A/B switch for the benchmark; read at call time).
REFINE_DEPTH_ON_RELIT = True
DAY_PROFILE_PATH = Path(__file__).with_name("day_profile.json")  # made by build_day_profile()
_VEHICLE_LABELS = frozenset({"car", "truck", "bus", "motorcycle"})


def _detect_vehicle_boxes(img: Image.Image) -> list[tuple[float, float, float, float]]:
    """Use the verifier's object detector to find vehicle boxes for latent pinning."""
    try:
        from verify import shared_verifier

        detections = shared_verifier().detector.detect(img)
    except (ImportError, OSError) as e:
        print(f"[weather_gen] vehicle detection unavailable ({type(e).__name__}: {e}); no vehicles pinned")
        return []

    return [
        detection.box
        for detection in detections
        if detection.label in _VEHICLE_LABELS and detection.score >= 0.25
    ]


def _boxes_for_diffusion(
    img: Image.Image,
    plan: EditPlan,
    protected_boxes,
    *,
    use_diffusion: bool,
    box_pin: bool,
    fast_lcm: bool,
):
    boxes = list(protected_boxes or ())
    if plan.night_to_day and use_diffusion and box_pin and not fast_lcm and not boxes:
        return _detect_vehicle_boxes(img)
    return boxes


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
    (x1, y1, x2, y2 or BDD label dicts), pinned during denoising when box_pin=True. Night-to-day
    runs auto-detect vehicles for pinning when no boxes are supplied.
    The *_effect_scale arguments override the post-diffusion physics strength (None = module
    defaults). The dusk and rain priors are flags in weather_gen.plan (DUSK_PRIOR, RAIN_PRIOR).
    models: the depth, segmentation and diffusion adapters (default shared_models();
    Models.offline() runs the preview without any model)."""
    img = img.convert("RGB")
    plan = EditPlan.for_image(w, img)
    w = plan.weather
    resolved_device = detect_device(device)
    models = models or shared_models()
    protected_boxes = list(protected_boxes or ())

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

    if (
        use_diffusion
        and plan.night_to_day
        and pre is not None
        and REFINE_DEPTH_ON_RELIT
        and scene_settings.NATURAL_NIGHT_TO_DAY
        and resolved_device != "mps"  # on MPS the depth model was released above
    ):
        # depth on the relit frame is better than on the dark source; it feeds the depth
        # ControlNet, the haze and the fog. The lamp removal above used the first estimate.
        depth = _refine_depth_on_relit(depth, pre.image, models, resolved_device)
        distance = 1.0 - depth.disparity
        if progress.active():
            progress.report("depth", image=colorize_depth(depth.disparity, img.size))

    diffusion_boxes = _boxes_for_diffusion(
        img,
        plan,
        protected_boxes,
        use_diffusion=use_diffusion,
        box_pin=box_pin,
        fast_lcm=fast_lcm,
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
            protected_boxes=diffusion_boxes,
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
        if plan.night_to_day and scene_settings.NATURAL_NIGHT_TO_DAY:
            # colour and tone only (same size, no warp): the boxes stay valid
            base = naturalize_night_to_day(base, masks.sky_alpha, _image_seed(img, w.seed), diffusion_boxes)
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

    final_img, physics_run = _apply_physics(base, plan, distance, scales, preview=not use_diffusion)
    if progress.active():
        progress.report("physics", image=final_img)
    meta = build_meta(plan, pre, masks, run, depth, physics_run, device=resolved_device, used_diffusion=use_diffusion)

    if not return_intermediates:
        return final_img, meta

    intermediates = {
        "preconditioned": pre_img if pre_img is not None else img,
        "depth_color": colorize_depth(depth.disparity, img.size),
        "depth_control": d_map.resize(img.size, Image.Resampling.BILINEAR),
        "canny": c_map.resize(img.size, Image.Resampling.NEAREST),
        "before_physics": base,  # diffusion + detail restore (or the preconditioned preview)
    }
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


def _refine_depth_on_relit(depth: "DepthEstimate", relit: Image.Image, models: Models, device: str) -> "DepthEstimate":
    """Second depth pass on the relit frame. The night frame (lifted by a fixed +2.3 EV only) is a
    poor input for Depth Anything; the relit one looks like day. Falls back to the first estimate
    on any failure."""
    try:
        refined = models.depth.estimate(relit, device=device, source_timeofday="daytime")
    except Exception as e:  # the first-pass depth is still valid
        print(f"[weather_gen] depth refine skipped ({e})")
        return depth
    return DepthEstimate(refined, depth.source, depth.error)


def _profile_pixels(rgb: np.ndarray, sky_alpha: Optional[np.ndarray] = None) -> np.ndarray:
    """LAB pixels of the lower 55% of the frame without sky (road, vehicles, buildings)."""
    h = rgb.shape[0]
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    ok = np.zeros(rgb.shape[:2], dtype=bool)
    ok[int(h * 0.45) :] = True
    if sky_alpha is not None and sky_alpha.shape == ok.shape:
        ok &= sky_alpha < 0.2
    return lab[ok]


def build_day_profile(day_image_paths, out_path=DAY_PROFILE_PATH) -> dict:
    """Run once on 100-300 REAL daytime frames (e.g. BDD100K). Saves the LAB mean/std that
    _match_day_statistics pulls generated night -> day images toward."""
    chunks = [_profile_pixels(np.asarray(Image.open(p).convert("RGB"))) for p in day_image_paths]
    px = np.concatenate(chunks)
    profile = {"mean": px.mean(axis=0).tolist(), "std": px.std(axis=0).tolist(), "n_images": len(chunks)}
    Path(out_path).write_text(json.dumps(profile))
    return profile


def _load_day_profile() -> Optional[dict]:
    try:
        return json.loads(Path(DAY_PROFILE_PATH).read_text())
    except (OSError, ValueError):
        return None


def _match_day_statistics(rgb: np.ndarray, sky_alpha: Optional[np.ndarray], strength: float = 0.5) -> np.ndarray:
    """Pull colour and tone statistics toward real daytime frames (partial Reinhard transfer in LAB).
    Measured on the lower frame without sky; the shift is capped and applied to the whole frame.
    Does nothing without day_profile.json."""
    profile = _load_day_profile()
    if profile is None:
        return rgb
    px = _profile_pixels(rgb, sky_alpha)
    if px.shape[0] < 1000:
        return rgb
    mu_o, sd_o = px.mean(axis=0), np.maximum(px.std(axis=0), 1e-3)
    mu_t, sd_t = np.asarray(profile["mean"]), np.asarray(profile["std"])
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    caps = np.array([25.0, 12.0, 12.0])
    for ch in range(3):
        shift = float(np.clip(strength * (mu_t[ch] - mu_o[ch]), -caps[ch], caps[ch]))
        ratio = float(np.clip((sd_t[ch] / sd_o[ch]) ** strength, 0.8, 1.25))
        lab[..., ch] = (lab[..., ch] - mu_o[ch]) * ratio + mu_o[ch] + shift
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _camera_look(rgb: np.ndarray, seed: int, protected_boxes=(), jpeg_quality: int = 88) -> np.ndarray:
    """Make a clean diffusion image look like a dashcam frame: slight softness (not inside the
    boxes), faint vignette, luminance-dependent sensor noise, one JPEG round trip."""
    h, w = rgb.shape[:2]
    arr = rgb.astype(np.float32)
    rng = np.random.default_rng(int(seed) + 7)

    keep_sharp = _box_mask((h, w), protected_boxes, pad=2)[..., None]
    soft = cv2.GaussianBlur(arr, (0, 0), 0.6)
    arr = arr * (1.0 - 0.4 * (1.0 - keep_sharp)) + soft * (0.4 * (1.0 - keep_sharp))

    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    arr *= (1.0 - 0.10 * np.clip((xs**2 + ys**2) / 2.0, 0.0, 1.0))[..., None]

    luma = arr @ LUMA_WEIGHTS
    sigma = 1.2 + 2.2 * (1.0 - np.clip(luma / 255.0, 0.0, 1.0))
    noise = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 0.7) * 1.3
    arr += (noise * sigma)[..., None]

    bgr = cv2.cvtColor(np.clip(arr, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
    if not ok:
        return np.clip(arr, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def naturalize_night_to_day(base: Image.Image, sky_alpha: Optional[np.ndarray], seed: int, protected_boxes=()) -> Image.Image:
    """Post-diffusion, colour and tone only (same size, no warp, no resize): boxes stay valid."""
    arr = np.asarray(base.convert("RGB"), dtype=np.uint8)
    arr = _match_day_statistics(arr, sky_alpha)
    arr = _camera_look(arr, seed, protected_boxes)
    return Image.fromarray(arr)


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
        "natural_night_to_day": bool(plan.night_to_day and used_diffusion and scene_settings.NATURAL_NIGHT_TO_DAY),
        "depth_refined_on_relit": bool(
            plan.night_to_day
            and used_diffusion
            and pre is not None
            and REFINE_DEPTH_ON_RELIT
            and scene_settings.NATURAL_NIGHT_TO_DAY
            and device != "mps"
        ),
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


def strength_sweep(img: Image.Image, w: Weather, strengths=(0.36, 0.44, 0.52, 0.60), **kwargs):
    """Run generate() once per strength (defaults span STRENGTH_RANGE) for kept-rate vs strength."""
    return [(s, *generate(img, w, strength_override=s, **kwargs)) for s in strengths]
