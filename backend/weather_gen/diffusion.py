"""The ControlNet img2img pass: control maps (Canny, depth), box pinning on the latents,
ControlNet scales per edit path, and diffuse(), which records what ran in a DiffusionRun."""

from dataclasses import dataclass, field
from math import ceil, floor
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from . import progress
from .boxes import box_slices, box_xyxy
from .depth import prepare_depth_input
from .device import compute_work_size, detect_device, make_generator, select_optimal_max_side
from .models import Models, shared_models
from .plan import EditPlan
from .prompt import build_prompt, fit_tokens
from .scene import SceneMasks, suppress_night_point_lamps

# Generator settings (see module docstring)
BOX_PIN_SMALL = 0.90       # pin time (fraction of run steps) for tiny boxes
BOX_PIN_LARGE = 0.70       # pin time for big boxes (side >= BOX_PIN_LARGE_SIDE px)
BOX_PIN_SMALL_SIDE = 24.0  # sqrt(box area) in source px at or below which BOX_PIN_SMALL applies
BOX_PIN_LARGE_SIDE = 200.0
BOX_PIN_NIGHT_SOURCE = 0.6  # pin times are scaled by this for night sources (relit input is grainy)


@dataclass
class DiffusionRun:
    """What diffuse() actually ran (reported in meta). DiffusionRun.preview() describes the
    physics-only preview, where no model runs."""

    prompt: str
    negative: str
    work_size: tuple
    prompt_dropped: list = field(default_factory=list)
    negative_dropped: list = field(default_factory=list)
    strength: Optional[float] = None
    scales: Optional[list] = None
    c_map: Optional[Image.Image] = None
    d_map: Optional[Image.Image] = None
    pin_cells: int = 0
    pin_scale: Optional[float] = None
    # pin times actually used (night sources are scaled by BOX_PIN_NIGHT_SOURCE); None when nothing was pinned
    box_pin_small: Optional[float] = None
    box_pin_large: Optional[float] = None
    box_pin_skipped: Optional[str] = None  # why no latent cell was pinned (None when pinned)
    lcm: bool = False
    tile: bool = False
    base_model: Optional[str] = None

    @classmethod
    def preview(cls, prompt: str, negative: str, work_size: tuple) -> "DiffusionRun":
        return cls(prompt=prompt, negative=negative, work_size=work_size, box_pin_skipped="no diffusion")


# Night -> day: take the Canny map from the preconditioned (denoised, relit) frame instead of the
# night source. Off by default: it is the least certain of the night-to-day changes, so test it
# on its own against the benchmark before turning it on.
NIGHT_DAY_CANNY_FROM_RELIT = False

# Night -> day A/B constants (defaults = the previous behaviour). Try NIGHT_DAY_GUIDANCE 5.0 and
# NIGHT_DAY_TILE_END 0.55 one at a time against the benchmark.
NIGHT_DAY_GUIDANCE = 6.5
NIGHT_DAY_TILE_END = 0.42

STRENGTH_RANGE = {"min": 0.32, "max": 0.60}
CANNY_WEIGHT, DEPTH_WEIGHT, TILE_WEIGHT = 0.72, 0.78, 0.30


def canny_map(
    img: Image.Image,
    low: Optional[int] = None,
    high: Optional[int] = None,
    *,
    adaptive: bool = True,
    suppress_glare: bool = False,
    protected_boxes=(),
    orig_size: Optional[tuple[int, int]] = None,
    halo_mask: Optional[np.ndarray] = None,
    sky_alpha: Optional[np.ndarray] = None,
    edge_weight: Optional[np.ndarray] = None,
) -> Image.Image:
    work_img = img
    local_halo = halo_mask
    if suppress_glare and local_halo is None:
        work_img, local_halo = suppress_night_point_lamps(img, protected_boxes=())

    rgb = np.asarray(work_img.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    if not adaptive and low is not None and high is not None:
        edges = cv2.Canny(gray, int(low), int(high))
        return Image.fromarray(np.stack([edges] * 3, axis=-1))

    denoised = cv2.bilateralFilter(gray, 5, 32, 32)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    if low is None or high is None:
        med = float(np.median(enhanced))
        low_t = int(np.clip(0.62 * med, 38, 110))
        high_t = int(np.clip(1.28 * med, 92, 220))
    else:
        low_t, high_t = int(low), int(high)

    edges = cv2.Canny(enhanced, low_t, high_t)
    w_cur, h_cur = img.size

    if local_halo is not None and local_halo.any():
        h_small = cv2.resize(local_halo, (w_cur, h_cur), interpolation=cv2.INTER_NEAREST)
        h_small = cv2.dilate(h_small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        edges[h_small > 0] = 0

    if sky_alpha is not None and sky_alpha.any():
        s_small = cv2.resize(sky_alpha, (w_cur, h_cur), interpolation=cv2.INTER_LINEAR)
        edges[s_small > 0.65] = 0

    if edge_weight is not None:
        edges = (edges * edge_weight).astype(np.uint8)

    if protected_boxes:
        w_ref, h_ref = orig_size if orig_size else (w_cur, h_cur)
        sx, sy = w_cur / max(1, w_ref), h_cur / max(1, h_ref)
        detail_edges = cv2.Canny(enhanced, max(25, int(low_t * 0.70)), max(65, int(high_t * 0.80)))
        for box in protected_boxes:
            region = box_slices(box, edges.shape, scale=(sx, sy))
            if region:
                edges[region] = np.maximum(edges[region], detail_edges[region])

    return Image.fromarray(np.stack([edges] * 3, axis=-1))


def depth_map(disparity: np.ndarray, size: tuple[int, int]) -> Image.Image:
    d = cv2.resize(np.clip(disparity * 255.0, 0, 255).astype(np.uint8), size, interpolation=cv2.INTER_AREA)
    return Image.fromarray(np.stack([d] * 3, axis=-1))


def box_pin_mask(boxes, orig_size, latent_size, *, scale: float = 1.0, pad_px: float = 6.0) -> np.ndarray:
    """Pin-time map at latent resolution: value = fraction of the run steps a latent cell is
    reset to the (noised) input. Small boxes are pinned longer than large ones. Built at latent
    resolution with outward rounding, so a 10 px traffic light still covers a whole latent cell."""
    W, H = orig_size
    lw, lh = latent_size
    sx, sy = lw / W, lh / H
    m = np.zeros((lh, lw), dtype=np.float32)
    for box in boxes or ():
        xyxy = box_xyxy(box)
        if xyxy is None:
            continue
        x1, y1, x2, y2 = xyxy
        side = max(1.0, (max(0.0, x2 - x1) * max(0.0, y2 - y1)) ** 0.5)
        t = np.clip((side - BOX_PIN_SMALL_SIDE) / (BOX_PIN_LARGE_SIDE - BOX_PIN_SMALL_SIDE), 0.0, 1.0)
        pin = (BOX_PIN_SMALL + (BOX_PIN_LARGE - BOX_PIN_SMALL) * t) * scale
        cx1, cy1 = max(0, floor((x1 - pad_px) * sx)), max(0, floor((y1 - pad_px) * sy))
        cx2, cy2 = min(lw, ceil((x2 + pad_px) * sx)), min(lh, ceil((y2 + pad_px) * sy))
        if cx2 > cx1 and cy2 > cy1:
            m[cy1:cy2, cx1:cx2] = np.maximum(m[cy1:cy2, cx1:cx2], pin)
    return m


def _pin_callback(pipe, work_init: Image.Image, pin_mask: np.ndarray, seed: int, soft: float = 0.1):
    """callback_on_step_end that resets pinned latents to the input latents noised to the next
    timestep while the run is inside each cell's pin time (A's latent pinning; soft release
    around the pin time). Works with schedulers that track step_index (DPM++ 2M, UniPC)."""
    import torch

    dev, dt = pipe.device, pipe.unet.dtype
    with torch.no_grad():
        x = pipe.image_processor.preprocess(work_init).to(dev, pipe.vae.dtype)
        orig = (pipe.vae.encode(x).latent_dist.mean * pipe.vae.config.scaling_factor).to(dt)
    lh, lw = orig.shape[-2:]
    if pin_mask.shape != (lh, lw):
        pin_mask = cv2.resize(pin_mask, (lw, lh), interpolation=cv2.INTER_NEAREST)
    pin_until = torch.from_numpy(np.clip(pin_mask, 0.0, 1.0)).to(dev, torch.float32)[None, None]
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1)
    noise = torch.randn(orig.shape, generator=gen, dtype=torch.float32).to(dev, dt)

    def reset_pinned_latents(p, step, timestep, tensors):
        run_steps = int(getattr(p, "_num_timesteps", 0) or 0)
        step_index = getattr(p.scheduler, "step_index", None)
        if run_steps <= 0 or step_index is None or step + 1 >= run_steps or step_index >= len(p.scheduler.timesteps):
            return tensors  # last step: leave the output alone
        done = (step + 1) / run_steps
        weight = ((pin_until - done) / soft + 0.5).clamp(0, 1).to(dt)
        if not bool(weight.any()):
            return tensors
        t_next = p.scheduler.timesteps[step_index:step_index + 1]
        target = p.scheduler.add_noise(orig, noise, t_next)
        tensors["latents"] = weight * target + (1 - weight) * tensors["latents"]
        return tensors

    return reset_pinned_latents


def _progress_callback(inner=None):
    """callback_on_step_end that runs inner (box pinning) first, then reports the step and,
    every few steps, a rough preview of the latents (weather_gen.progress)."""

    def report_step(p, step, timestep, tensors):
        if inner is not None:
            tensors = inner(p, step, timestep, tensors)
        total = int(getattr(p, "_num_timesteps", 0) or 0)
        data = {"step": step + 1, "steps": total}
        if step % progress.PREVIEW_EVERY == 0 or step + 1 == total:
            data["preview"] = progress.latent_preview(tensors["latents"])
        progress.report("diffusion", **data)
        return tensors

    return report_step


def diffusion_work_size(img_size: tuple[int, int], device: str, lcm: bool) -> tuple[int, int]:
    """Diffusion working resolution: 768 px long side for LCM, else by device memory."""
    max_side = 768 if lcm else select_optimal_max_side(device)
    return compute_work_size(img_size, max_side=max_side)


def control_maps(
    img: Image.Image,
    plan: EditPlan,
    disparity: np.ndarray,
    work_size: tuple[int, int],
    *,
    masks: SceneMasks,
    protected_boxes=(),
    edge_weight: Optional[np.ndarray] = None,
) -> tuple[Image.Image, Image.Image]:
    """Canny and depth control images at work_size (shared by diffusion and the physics preview).
    Without a lamp-free source (masks.clean_source None), night -> day suppresses glare edges."""
    canny_source = masks.clean_source if masks.clean_source is not None else img
    raw_canny_src = prepare_depth_input(canny_source, source_timeofday=plan.source_time)
    c_map = canny_map(
        raw_canny_src.resize(work_size, Image.Resampling.LANCZOS),
        adaptive=True,
        suppress_glare=bool(plan.night_to_day and masks.clean_source is None),
        protected_boxes=protected_boxes,
        orig_size=img.size,
        halo_mask=masks.halo_mask,
        sky_alpha=masks.sky_alpha if plan.fades_sky_edges else None,
        edge_weight=edge_weight,
    )
    return c_map, depth_map(disparity, work_size)


def diffuse(
    img: Image.Image,
    plan: EditPlan,
    disparity: np.ndarray,
    *,
    steps: Optional[int] = None,
    strength_override: Optional[float] = None,
    device: Optional[str] = None,
    fast_lcm: bool = False,
    preconditioned_img: Optional[Image.Image] = None,
    protected_boxes=(),
    masks: Optional[SceneMasks] = None,
    box_pin: bool = True,
    models: Optional[Models] = None,
) -> tuple[Image.Image, DiffusionRun]:
    """Run the ControlNet img2img pass for plan (EditPlan.for_image(w, img), with the scene
    added once known). Returns (image at img.size, DiffusionRun): what actually ran:
    strength, scales, control maps, fitted prompts, dropped phrases, pinned latent cells,
    work size and the loaded model/LCM/Tile state."""
    w = plan.weather
    masks = masks or SceneMasks()
    resolved_device = detect_device(device)
    loaded = (models or shared_models()).diffusion.load(device=resolved_device, fast_lcm=fast_lcm)
    pipe = loaded.pipe
    active_lcm = loaded.lcm

    use_precond = preconditioned_img is not None
    prompt, negative, strength, control_scale = build_prompt(plan, preconditioned=use_precond)
    if strength_override is not None:
        strength = float(strength_override)
    elif not plan.crosses_day_night:
        strength = float(np.clip(strength, STRENGTH_RANGE["min"], STRENGTH_RANGE["max"]))
    tokenizer = getattr(pipe, "tokenizer", None)
    prompt, dropped_prompt = fit_tokens(tokenizer, prompt)
    negative, dropped_negative = fit_tokens(tokenizer, negative)

    work_size = diffusion_work_size(img.size, resolved_device, active_lcm)
    init_source = preconditioned_img if preconditioned_img is not None else img
    work_init = init_source.resize(work_size, Image.Resampling.LANCZOS)

    edge_weight = None
    if plan.day_to_night and use_precond:
        # Soften daytime shadows in dark surroundings before restoring edges in BDD boxes.
        init_gray = np.asarray(work_init.convert("L"), dtype=np.float32)
        ambient = cv2.GaussianBlur(init_gray, (0, 0), 7.0)
        edge_weight = 0.35 + 0.65 * np.clip((ambient - 10.0) / 16.0, 0.0, 1.0)
    c_map, d_map = control_maps(
        img,
        plan,
        disparity,
        work_size,
        masks=masks,
        protected_boxes=protected_boxes,
        edge_weight=edge_weight,
    )
    if NIGHT_DAY_CANNY_FROM_RELIT and plan.night_to_day and use_precond:
        # the sky is synthetic here (graded plus procedural clouds), so its edges are always masked
        c_map = canny_map(
            preconditioned_img.resize(work_size, Image.Resampling.LANCZOS),
            adaptive=True,
            protected_boxes=protected_boxes,
            orig_size=img.size,
            halo_mask=masks.halo_mask,
            sky_alpha=masks.sky_alpha,
        )
    progress.report("controls", canny=c_map, depth=d_map)

    canny_scale = CANNY_WEIGHT * control_scale
    depth_scale = DEPTH_WEIGHT * control_scale
    tile_scale = TILE_WEIGHT * control_scale

    if plan.night_to_day:
        tile_end = NIGHT_DAY_TILE_END
    elif plan.day_to_night:
        canny_scale = 0.68 * control_scale
        depth_scale = 0.76 * control_scale
        tile_scale = (0.48 if use_precond else 0.32) * control_scale
        tile_end = 0.58 if use_precond else 0.40
    else:
        wx_intensity = max(w.precipitation / 100.0, w.snow / 90.0, w.fog_density / 100.0, w.cloudiness / 130.0)
        tile_scale = float(np.clip(0.54 - 0.18 * wx_intensity, 0.34, 0.54)) * control_scale
        tile_end = float(np.clip(0.72 - 0.24 * wx_intensity, 0.45, 0.72))

    if loaded.tile:
        controls = [c_map, d_map, work_init]
        scales = [round(float(canny_scale), 3), round(float(depth_scale), 3), round(float(tile_scale), 3)]
        guidance_starts = [0.0, 0.0, 0.0]
        guidance_ends = [0.92, 0.96, round(float(tile_end), 2)]
    else:
        controls = [c_map, d_map]
        scales = [round(float(canny_scale * 1.05), 3), round(float(depth_scale * 1.05), 3)]
        guidance_starts = [0.0, 0.0]
        guidance_ends = [0.92, 0.96]

    progress.report(
        "prompt",
        prompt=prompt,
        negative=negative,
        dropped=list(dropped_prompt),
        strength=float(strength),
        scales=scales,
        work_size=list(work_size),
    )

    num_steps = steps if steps is not None else (6 if active_lcm else 30)
    effective_steps = max(num_steps, ceil(5.0 / max(strength, 0.1)))
    guidance = 1.8 if active_lcm else (NIGHT_DAY_GUIDANCE if plan.night_to_day else 6.5)

    extra = {}
    pin_cells = 0
    pin_scale = BOX_PIN_NIGHT_SOURCE if plan.source_time == "night" else 1.0
    if not box_pin:
        box_pin_skipped = "box_pin=False"
    elif not protected_boxes:
        box_pin_skipped = "no boxes"
    elif active_lcm:
        box_pin_skipped = "lcm"  # the LCM scheduler does not track step_index, so pinning is off
        print("[weather_gen] LCM mode: box pinning is off for this run")
    else:
        box_pin_skipped = None
    if box_pin_skipped is None:
        latent_size = (work_size[0] // 8, work_size[1] // 8)
        pin_mask = box_pin_mask(protected_boxes, img.size, latent_size, scale=pin_scale)
        pin_cells = int((pin_mask > 0).sum())
        if pin_cells:
            extra["callback_on_step_end"] = _pin_callback(pipe, work_init, pin_mask, w.seed)
            extra["callback_on_step_end_tensor_inputs"] = ["latents"]
        else:
            box_pin_skipped = "no usable boxes"  # no box had coordinates, or all were too small
    if progress.active():
        # chain after the pin callback (if any): report each step with a rough latent preview
        extra["callback_on_step_end"] = _progress_callback(extra.get("callback_on_step_end"))
        extra["callback_on_step_end_tensor_inputs"] = ["latents"]

    out = pipe(
        prompt=prompt,
        negative_prompt=negative,
        image=work_init,
        control_image=controls,
        strength=strength,
        controlnet_conditioning_scale=scales,
        control_guidance_start=guidance_starts,
        control_guidance_end=guidance_ends,
        num_inference_steps=effective_steps,
        guidance_scale=guidance,
        generator=make_generator(resolved_device, w.seed),
        **extra,
    ).images[0]

    run = DiffusionRun(
        prompt=prompt,
        negative=negative,
        work_size=work_size,
        prompt_dropped=dropped_prompt,
        negative_dropped=dropped_negative,
        strength=float(strength),
        scales=scales,
        c_map=c_map,
        d_map=d_map,
        pin_cells=pin_cells,
        pin_scale=pin_scale,
        box_pin_skipped=box_pin_skipped,
        lcm=active_lcm,
        tile=loaded.tile,
        base_model=loaded.base_model,
        box_pin_small=round(BOX_PIN_SMALL * pin_scale, 3) if pin_cells else None,
        box_pin_large=round(BOX_PIN_LARGE * pin_scale, 3) if pin_cells else None,
    )
    return out.resize(img.size, Image.Resampling.LANCZOS), run
