"""
weather_gen.py - Controllable weather generator for labeled driving images (BDD100K)

CARLA-style parameters  ->  ControlNet img2img (lighting / night / wet look)
                        ->  2.5D physical effects from a depth map (fog, rain, sun shading)

Parameters (same names as CARLA WeatherParameters):
    cloudiness          0..100
    precipitation       0..100
    fog_density         0..100
    wetness             0..100   (wet road look; plays the role of "humidity")
    sun_altitude_angle  -90..90  (negative = sun below horizon = night)
    sun_azimuth_angle   0..360   (0 = light from the right, 90 = from the top/back, 180 = from the left)

Install (Kaggle / Colab):
    pip install -q diffusers transformers accelerate opencv-python-headless
"""

from dataclasses import dataclass, asdict
import json
import numpy as np
import cv2
from PIL import Image


# ---------------------------------------------------------------------------
# 1. Parameters
# ---------------------------------------------------------------------------
@dataclass
class Weather:
    cloudiness: float = 0
    precipitation: float = 0
    fog_density: float = 0
    wetness: float = 0
    sun_altitude_angle: float = 45
    sun_azimuth_angle: float = 0
    seed: int = 42

    def to_json(self):
        return json.dumps(asdict(self))


# ---------------------------------------------------------------------------
# 2. Parameter mapper: sliders -> prompt + diffusion settings
#    Uses intensity tiers (words), not "(x:1.3)" weights, because plain
#    diffusers ignores that syntax. Use the Compel library if you want weights.
# ---------------------------------------------------------------------------
def _tier(value, tiers):
    """tiers: list of (threshold, text). Returns text of the highest threshold <= value."""
    out = ""
    for th, text in tiers:
        if value >= th:
            out = text
    return out


def build_prompt(w: Weather):
    parts = ["dashcam photo of a road scene, realistic, high detail"]

    a = w.sun_altitude_angle
    if a < -10:
        parts.append("at night, dark sky, street lights on, car headlights and tail lights glowing")
    elif a < 0:
        parts.append("at dusk, twilight, dim bluish light")
    elif a < 15:
        parts.append("golden hour, low sun, long shadows, warm light")
    else:
        parts.append("daytime")

    parts.append(_tier(w.cloudiness, [
        (20, "partly cloudy sky"),
        (50, "cloudy sky"),
        (80, "heavy overcast grey sky"),
    ]))
    parts.append(_tier(w.precipitation, [
        (10, "light drizzle"),
        (40, "rain"),
        (70, "heavy rain, downpour"),
    ]))
    parts.append(_tier(max(w.wetness, w.precipitation), [
        (20, "damp road"),
        (50, "wet asphalt with reflections"),
        (80, "soaked road, puddles, strong reflections"),
    ]))

    prompt = ", ".join(p for p in parts if p)
    negative = ("cartoon, painting, blurry, distorted cars, extra vehicles, "
                "deformed people, text, watermark")

    # How much the image is allowed to change. Night / heavy rain need more change.
    change = max(w.precipitation / 100,
                 1.0 if a < -10 else 0.6 if a < 0 else 0.0,
                 w.cloudiness / 200)
    strength = float(np.clip(0.30 + 0.35 * change, 0.30, 0.65))
    # Stronger edge control when the image changes more, to protect object geometry
    control_scale = float(np.clip(0.8 + 0.4 * change, 0.8, 1.2))
    return prompt, negative, strength, control_scale


# ---------------------------------------------------------------------------
# 3. Depth (Depth Anything V2 via transformers)
#    Output is RELATIVE inverse depth (big = close). We convert to a 0..1
#    "distance" where 0 = closest, 1 = farthest.
# ---------------------------------------------------------------------------
_depth_pipe = None


def estimate_disparity(img: Image.Image, device=None):
    """Relative inverse depth in 0..1 (1 = closest). Used as the depth ControlNet input."""
    global _depth_pipe
    if _depth_pipe is None:
        import torch
        from transformers import pipeline
        if device is None:
            device = 0 if torch.cuda.is_available() else -1  # -1 = CPU
        _depth_pipe = pipeline("depth-estimation",
                               model="depth-anything/Depth-Anything-V2-Small-hf",
                               device=device)
    disp = np.array(_depth_pipe(img)["depth"], dtype=np.float32)
    disp = cv2.resize(disp, img.size, interpolation=cv2.INTER_LINEAR)
    return (disp - disp.min()) / (disp.max() - disp.min() + 1e-6)


def estimate_distance(img: Image.Image, device=0):
    """0 = near, 1 = far. Used by the physical effects (fog, sun shading)."""
    return 1.0 - estimate_disparity(img, device)


# ---------------------------------------------------------------------------
# 4. Physical effects (2.5D). These never move objects, so labels stay valid.
# ---------------------------------------------------------------------------
def apply_fog(img: np.ndarray, distance: np.ndarray, fog_density: float, night=False):
    """Koschmieder model: I = J*t + A*(1-t), t = exp(-beta * d)."""
    if fog_density <= 0:
        return img
    beta = 0.05 + 4.0 * (fog_density / 100) ** 1.5
    t = np.exp(-beta * distance)[..., None]
    airlight = np.array([60, 65, 75] if night else [205, 210, 215], dtype=np.float32)
    out = img.astype(np.float32) * t + airlight * (1 - t)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_rain(img: np.ndarray, precipitation: float, seed=0, angle_deg=-15):
    """Draw slanted rain streaks + motion blur, then screen-blend them on top."""
    if precipitation <= 0:
        return img
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    n = int((precipitation / 100) * 0.004 * h * w)  # number of drops
    length = int(10 + 25 * precipitation / 100)
    layer = np.zeros((h, w), np.float32)
    dx = int(length * np.sin(np.radians(angle_deg)))
    dy = int(length * np.cos(np.radians(angle_deg)))
    xs = rng.integers(0, w, n)
    ys = rng.integers(0, h, n)
    for x, y in zip(xs, ys):
        cv2.line(layer, (int(x), int(y)), (int(x + dx), int(y + dy)),
                 float(rng.uniform(0.3, 0.8)), 1)
    layer = cv2.GaussianBlur(layer, (3, 3), 0)
    alpha = 0.25 + 0.35 * precipitation / 100
    streaks = (layer[..., None] * 200 * alpha)
    base = img.astype(np.float32) * (1 - 0.15 * precipitation / 100)  # rain darkens the scene
    out = 255 - (255 - base) * (255 - streaks) / 255  # screen blend
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_sun_shading(img: np.ndarray, distance: np.ndarray,
                      altitude: float, azimuth: float, strength=0.35):
    """
    EXPERIMENTAL rough relighting: estimate surface normals from the depth map,
    then Lambertian shading with a light vector from (azimuth, altitude).
    Only meaningful for the daytime sun (altitude > 0).
    """
    if altitude <= 0:
        return img
    d = cv2.GaussianBlur(distance, (0, 0), 3) * 50
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=5)
    normals = np.dstack([-gx, -gy, np.ones_like(d)])
    normals /= np.linalg.norm(normals, axis=2, keepdims=True) + 1e-6

    alt, az = np.radians(altitude), np.radians(azimuth)
    light = np.array([np.cos(alt) * np.cos(az), -np.cos(alt) * np.sin(az), np.sin(alt)])
    shade = np.clip(normals @ light, 0, 1)
    shade = shade / (shade.mean() + 1e-6)  # keep overall exposure the same
    factor = (1 - strength) + strength * shade
    out = img.astype(np.float32) * factor[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 5. ControlNet img2img: photoreal SD 1.5 + Canny + Depth (multi-ControlNet)
#    Fits on a free T4 (16 GB) in fp16.
# ---------------------------------------------------------------------------
BASE_MODEL = "SG161222/Realistic_Vision_V5.1_noVAE"   # photoreal SD 1.5 fine-tune
FALLBACK_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
VAE_MODEL = "stabilityai/sd-vae-ft-mse"                # "noVAE" models need this VAE
CANNY_CN = "lllyasviel/control_v11p_sd15_canny"
DEPTH_CN = "lllyasviel/control_v11f1p_sd15_depth"

WORK_SIZE = (768, 432)  # BDD is 1280x720; keep 16:9 and multiples of 8

# Strength per condition: start here, then tune with your kept-rate vs realism chart.
STRENGTH_RANGE = {"min": 0.30, "max": 0.65}
# Relative weight of edges vs depth guidance. Edges protect object outlines,
# depth protects the overall layout and far objects that have weak edges.
CANNY_WEIGHT, DEPTH_WEIGHT = 1.0, 0.6

_sd_pipe = None


def load_controlnet(device="cuda", base_model=BASE_MODEL):
    global _sd_pipe
    if _sd_pipe is not None:
        return _sd_pipe
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"No GPU visible to PyTorch (torch {torch.__version__}). On Kaggle: Settings -> "
            "Accelerator -> GPU T4 x2, then restart and run from cell 1. "
            "For a CPU-only test, call generate(..., use_diffusion=False).")
    from diffusers import (AutoencoderKL, ControlNetModel,
                           StableDiffusionControlNetImg2ImgPipeline,
                           UniPCMultistepScheduler)
    dtype = torch.float16
    controlnets = [ControlNetModel.from_pretrained(CANNY_CN, torch_dtype=dtype),
                   ControlNetModel.from_pretrained(DEPTH_CN, torch_dtype=dtype)]
    vae = AutoencoderKL.from_pretrained(VAE_MODEL, torch_dtype=dtype)
    try:
        pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            base_model, controlnet=controlnets, vae=vae,
            torch_dtype=dtype, safety_checker=None)
    except Exception as e:  # model missing / not in diffusers format -> plain SD 1.5
        print(f"[weather_gen] could not load {base_model} ({e}); using {FALLBACK_MODEL}")
        pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            FALLBACK_MODEL, controlnet=controlnets, vae=vae,
            torch_dtype=dtype, safety_checker=None)
    # UniPC gives good quality in ~20 steps -> more images per hour
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    _sd_pipe = pipe
    return pipe


def canny_map(img: Image.Image, low=100, high=200):
    edges = cv2.Canny(np.array(img), low, high)
    return Image.fromarray(np.stack([edges] * 3, axis=-1))


def depth_map(disparity: np.ndarray, size):
    """Depth ControlNet expects near = bright, far = dark (i.e. disparity)."""
    d = cv2.resize((disparity * 255).astype(np.uint8), size, interpolation=cv2.INTER_AREA)
    return Image.fromarray(np.stack([d] * 3, axis=-1))


def _join(base, extra):
    return f"{base}, {extra}" if extra else base


def _fit_tokens(tokenizer, text, max_len=77):
    """CLIP silently truncates past 77 tokens. Drop whole comma phrases from the
    end instead, and say which ones, so nothing is lost without notice."""
    parts = [p.strip() for p in text.split(",") if p.strip()]
    dropped = []
    while len(parts) > 1 and len(tokenizer(", ".join(parts)).input_ids) > max_len:
        dropped.insert(0, parts.pop())
    if dropped:
        print(f"[weather_gen] prompt too long, dropped: {', '.join(dropped)}")
    return ", ".join(parts)


def sky_mask(disparity: np.ndarray, thresh=0.05, protect_boxes=None):
    """Sky = far region (disparity < thresh) that touches the top border.
    Far objects on the horizon are not connected to the top, so they are kept;
    protect_boxes (x1, y1, x2, y2 in disparity pixel coords) are always excluded."""
    far = (disparity < thresh).astype(np.uint8)
    n, lbl = cv2.connectedComponents(far, connectivity=4)
    top = np.unique(lbl[0][far[0] > 0])
    mask = np.isin(lbl, top[top > 0])
    for x1, y1, x2, y2 in protect_boxes or []:
        mask[int(y1):int(y2) + 1, int(x1):int(x2) + 1] = False
    return mask


def _scale_boxes(boxes, src_size, dst_size):
    sx, sy = dst_size[0] / src_size[0], dst_size[1] / src_size[1]
    return [(x1 * sx, y1 * sy, x2 * sx, y2 * sy) for x1, y1, x2, y2 in boxes or []]


def _keep_callback(pipe, work, keep_mask, steps, strength, seed, soft=0.1):
    """Build a callback_on_step_end that replaces latents with the input latents
    noised to the NEXT timestep, per pixel, while the run is still inside that
    pixel's pin time. keep_mask value = fraction of the run steps the pixel is pinned
    (0 = free, 0.5 = first half, 1 = whole run)."""
    import torch
    dev, dt = pipe.device, pipe.unet.dtype
    with torch.no_grad():
        x = pipe.image_processor.preprocess(work).to(dev, pipe.vae.dtype)
        orig = pipe.vae.encode(x).latent_dist.mean * pipe.vae.config.scaling_factor
    orig = orig.to(dt)
    lh, lw = orig.shape[-2:]
    m = cv2.resize(keep_mask.astype(np.float32), (lw, lh), interpolation=cv2.INTER_AREA)
    km = torch.from_numpy(np.clip(m, 0, 1)).to(dev, torch.float32)[None, None]
    noise = torch.randn(orig.shape, generator=torch.Generator(dev).manual_seed(seed + 1),
                        device=dev, dtype=dt)
    # same timestep subset the img2img pipeline runs (diffusers get_timesteps, order 1)
    t_start = max(steps - min(int(steps * strength), steps), 0)
    run = pipe.scheduler.timesteps[t_start:]

    def cb(p, i, t, kw):
        frac = (i + 1) / len(run)                       # share of the run already done
        nxt = run[i + 1:i + 2]
        if not len(nxt):
            return kw                                   # final step: leave the output alone
        m = ((km - frac) / soft + 0.5).clamp(0, 1).to(dt)   # soft release around pin time
        if not m.any():
            return kw
        target = p.scheduler.add_noise(orig, noise, nxt)
        kw["latents"] = m * target + (1 - m) * kw["latents"]
        return kw
    return cb


def diffuse(img: Image.Image, w: Weather, disparity: np.ndarray, steps=20,
            strength_override=None, extra_prompt="", extra_negative="",
            canny=(100, 200), edge_blur=0, edge_min_disp=0.0,
            control_weights=None, control_end=1.0, protect_boxes=None,
            keep_mask=None):
    """keep_mask     : float HxW in 0..1 (original pixel size) = per-pixel pin time: the
                    fraction of the run steps during which that pixel is reset to the
                    (noised) input. After release it is only relit, not redrawn (soft
                    inpainting / differential diffusion). None = off.
    edge_blur     : Gaussian kernel size applied before Canny (0 = off); hides noise edges
    edge_min_disp : drop Canny edges in the sky (see sky_mask, this is its threshold), 0 = keep all
    protect_boxes : GT boxes (original pixel coords) whose edges are never dropped
    control_weights: (canny, depth) override for CANNY_WEIGHT / DEPTH_WEIGHT
    control_end   : fraction of steps ControlNet is active; < 1 lets the last steps
                    repaint texture freely after the layout is fixed"""
    import torch
    pipe = load_controlnet()
    prompt, negative, strength, control_scale = build_prompt(w)
    prompt, negative = _join(prompt, extra_prompt), _join(negative, extra_negative)
    prompt = _fit_tokens(pipe.tokenizer, prompt)
    negative = _fit_tokens(pipe.tokenizer, negative)
    if strength_override is not None:          # used by strength_sweep() / night_to_day()
        strength = float(strength_override)
    else:
        strength = float(np.clip(strength, STRENGTH_RANGE["min"], STRENGTH_RANGE["max"]))
    work = img.resize(WORK_SIZE, Image.LANCZOS)
    edge_src = work
    if edge_blur:
        edge_src = Image.fromarray(cv2.GaussianBlur(np.array(work), (edge_blur, edge_blur), 0))
    edges = canny_map(edge_src, *canny)
    if edge_min_disp > 0:
        small = cv2.resize(disparity, WORK_SIZE, interpolation=cv2.INTER_AREA)
        sky = sky_mask(small, edge_min_disp, _scale_boxes(protect_boxes, img.size, WORK_SIZE))
        e = np.array(edges); e[sky] = 0; edges = Image.fromarray(e)
    controls = [edges, depth_map(disparity, WORK_SIZE)]
    cw, dw = control_weights or (CANNY_WEIGHT, DEPTH_WEIGHT)
    scales = [cw * control_scale, dw * control_scale]
    extra = {}
    if keep_mask is not None and keep_mask.max() > 0:
        extra["callback_on_step_end"] = _keep_callback(pipe, work, keep_mask, steps,
                                                       strength, w.seed)
    out = pipe(prompt=prompt, negative_prompt=negative,
               image=work, control_image=controls,
               strength=strength, controlnet_conditioning_scale=scales,
               control_guidance_end=control_end,
               num_inference_steps=steps, guidance_scale=7.0,
               generator=torch.Generator("cuda").manual_seed(w.seed), **extra).images[0]
    # Back to the original size so the BDD boxes line up without rescaling
    return out.resize(img.size, Image.LANCZOS), strength, scales, prompt


# ---------------------------------------------------------------------------
# 6. Full pipeline
# ---------------------------------------------------------------------------
def generate(img: Image.Image, w: Weather, use_diffusion=True, strength_override=None,
             extra_prompt="", extra_negative="", canny=(100, 200), brighten_input=False,
             edge_blur=0, edge_min_disp=0.0, control_weights=None, control_end=1.0,
             sun_shading=True, protect_boxes=None, keep_mask=None):
    """Returns (output PIL image, metadata dict). Output has the SAME size as input.

    extra_prompt / extra_negative : text appended to the slider-built prompts
    canny          : (low, high) Canny thresholds; lower them for dark images
    brighten_input : lift shadows before diffusion (needed for night -> day)
    edge_blur / edge_min_disp / control_weights / control_end : see diffuse()
    sun_shading    : apply the experimental depth-based sun shading
    protect_boxes  : GT boxes [(x1, y1, x2, y2), ...] whose Canny edges are always kept
    keep_mask      : per-pixel pin time map, see diffuse()
    """
    img = img.convert("RGB")
    if brighten_input:
        img = brighten(img)
    disparity = estimate_disparity(img)
    distance = 1.0 - disparity

    prompt, _, strength, control_scale = build_prompt(w)
    prompt = _join(prompt, extra_prompt)
    scales = None
    if use_diffusion:
        base, strength, scales, prompt = diffuse(
            img, w, disparity, strength_override=strength_override,
            extra_prompt=extra_prompt, extra_negative=extra_negative, canny=canny,
            edge_blur=edge_blur, edge_min_disp=edge_min_disp,
            control_weights=control_weights, control_end=control_end,
            protect_boxes=protect_boxes, keep_mask=keep_mask)
    else:
        base = img
    arr = np.array(base)
    if sun_shading:
        arr = apply_sun_shading(arr, distance, w.sun_altitude_angle, w.sun_azimuth_angle)
    arr = apply_rain(arr, w.precipitation, seed=w.seed)
    arr = apply_fog(arr, distance, w.fog_density, night=w.sun_altitude_angle < 0)

    meta = {**asdict(w), "prompt": prompt, "extra_negative": extra_negative,
            "strength": strength, "controlnet_scales": scales, "canny": list(canny),
            "brighten_input": brighten_input, "edge_blur": edge_blur,
            "edge_min_disp": edge_min_disp, "control_end": control_end,
            "keep_mask_used": keep_mask is not None,
            "sun_shading": sun_shading, "base_model": BASE_MODEL,
            "used_diffusion": use_diffusion}
    return Image.fromarray(arr), meta


# ---------------------------------------------------------------------------
# 7. Strength sweep: find the sweet spot per condition (realism vs labels kept)
# ---------------------------------------------------------------------------
def strength_sweep(img: Image.Image, w: Weather, strengths=(0.3, 0.4, 0.5, 0.6, 0.7), **kw):
    """Generate the same image at several strengths. Run your detector on each output
    and plot label-kept rate vs strength to choose STRENGTH_RANGE per condition.
    Extra keyword arguments are passed to generate()."""
    return [(s, *generate(img, w, strength_override=s, **kw)) for s in strengths]


# ---------------------------------------------------------------------------
# 8. Night -> day (EXPERIMENTAL). The pipeline is built for day -> night/rain;
#    night photos have little detail in the dark, so expect weaker results
#    and more label drift. Keep strength 0.6-0.8 and check the boxes.
# ---------------------------------------------------------------------------
# Keep prompts short: CLIP reads only 77 tokens (see _fit_tokens). Most important first.
DAY_PROMPT = "bright daylight, clear sky, natural colors, street lights off"
DAY_NEGATIVE = ("night, dark, grayscale, monochrome, glowing lamps, headlights, lens flare, "
                "noise, jpeg artifacts, car interior, sun visor")
SKY_TOP, SKY_HORIZON = (110, 160, 215), (195, 215, 235)   # RGB daylight sky gradient


def brighten(img: Image.Image, clip=3.0, gamma=0.6):
    """CLAHE on lightness + gamma lift, so diffusion and Canny can see the dark areas."""
    lab = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB) / 255.0
    return Image.fromarray((255 * out ** gamma).astype("uint8"))


def denoise_night(img: Image.Image, luma_h=8, chroma_sigma=4):
    """Remove night sensor noise and JPEG blocks BEFORE brightening, otherwise
    brighten() amplifies them and diffusion keeps them as coloured squares.
    Luma: non-local means. Chroma: heavy blur (colour blocks live there)."""
    lab = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.fastNlMeansDenoising(l, None, luma_h, 7, 21)
    a = cv2.GaussianBlur(a, (0, 0), chroma_sigma)
    b = cv2.GaussianBlur(b, (0, 0), chroma_sigma)
    return Image.fromarray(cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB))


def remove_lights(img: Image.Image, thresh=225, min_area_frac=3e-4, protect_boxes=None,
                  halo_scale=3.0, max_aspect=2.0, min_fill=0.45):
    """Inpaint large light sources (street lamps, headlight glare) so diffusion
    does not turn them into a sun. Small blobs are kept (far traffic lights), and so
    are non-round blobs (bbox aspect > max_aspect or fill < min_fill): reflective
    stripes on barrels/cones, lit signs, lane paint in headlight beams.
    protect_boxes: [(x1, y1, x2, y2), ...] never touched (e.g. GT traffic lights)."""
    arr = np.array(img.convert("RGB"))
    v = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)[..., 2]
    mask = (v >= thresh).astype(np.uint8)
    n, lbl, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    big = mask.copy() * 0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        round_ = max(bw, bh) / max(min(bw, bh), 1) <= max_aspect and area / (bw * bh) >= min_fill
        if area >= min_area_frac * mask.size and round_:
            big[lbl == i] = 255
            # glow halo is much wider than the saturated core: cover ~halo_scale x core radius
            r = int(halo_scale * np.sqrt(area / np.pi))
            cv2.circle(big, tuple(int(c) for c in cents[i]), r, 255, -1)
    mask = big
    for x1, y1, x2, y2 in protect_boxes or []:
        mask[int(y1):int(y2) + 1, int(x1):int(x2) + 1] = 0
    if not mask.any():
        return img.convert("RGB")
    return Image.fromarray(cv2.inpaint(arr, mask, 9, cv2.INPAINT_TELEA))


SEG_MODEL = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
_seg_pipe = None

# Cityscapes class -> prompt words, and the min image fraction to mention it
SCENE_TERMS = {"vegetation": ("trees", 0.01), "building": ("buildings", 0.01),
               "wall": ("wall", 0.01), "fence": ("fence", 0.005),
               "pole": ("street lamp poles", 0.002), "terrain": ("grass verge", 0.01),
               "sidewalk": ("sidewalk", 0.01), "car": ("cars", 0.002),
               "truck": ("trucks", 0.003), "bus": ("bus", 0.003)}


def segment(img: Image.Image, device=None):
    """Cityscapes semantic segmentation (SegFormer). Returns {label: bool mask}."""
    global _seg_pipe
    if _seg_pipe is None:
        import torch
        from transformers import pipeline
        if device is None:
            device = 0 if torch.cuda.is_available() else -1
        _seg_pipe = pipeline("image-segmentation", model=SEG_MODEL, device=device)
    return {r["label"]: np.array(r["mask"]) > 0 for r in _seg_pipe(img)}


def scene_prompt(seg: dict):
    """Words for the classes present, so diffusion knows what each dark shape is."""
    n = next(iter(seg.values())).size if seg else 1
    words = [w for lab, (w, frac) in SCENE_TERMS.items()
             if lab in seg and seg[lab].sum() / n >= frac]
    return ("with " + ", ".join(words)) if words else ""


def fill_sky(img: Image.Image, sky: np.ndarray, protect_boxes=None, feather=15, alpha=0.85):
    """Paint a daylight sky gradient into the sky mask, so diffusion starts from
    sky colours instead of a dark featureless area (which it fills with car roofs)."""
    arr = np.array(img.convert("RGB")).astype(np.float32)
    m = sky.copy()
    for x1, y1, x2, y2 in protect_boxes or []:
        m[int(y1):int(y2) + 1, int(x1):int(x2) + 1] = False
    m = m.astype(np.float32)
    if m.sum() == 0:
        return img.convert("RGB")
    h = arr.shape[0]
    rows = np.where(m.any(axis=1))[0]
    horizon = max(int(rows.max()), 1)
    t = np.clip(np.arange(h) / horizon, 0, 1)[:, None, None]          # 0 top .. 1 horizon
    grad = np.array(SKY_TOP, np.float32) * (1 - t) + np.array(SKY_HORIZON, np.float32) * t
    m = cv2.GaussianBlur(m, (0, 0), feather)[..., None] * alpha
    out = arr * (1 - m) + grad * m
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def color_correct(img: Image.Image, saturation=1.3, max_gain=1.6):
    """Gray-world white balance (removes the orange sodium-lamp cast) + saturation
    boost, so diffusion does not keep the grey, washed-out night colours."""
    arr = np.array(img.convert("RGB")).astype(np.float32)
    lum = arr.mean(axis=2)
    valid = (lum > 20) & (lum < 235)              # ignore black areas and blown highlights
    if valid.sum() > 100:
        means = arr[valid].mean(axis=0)
        gains = np.clip(means.mean() / (means + 1e-6), 1 / max_gain, max_gain)
        arr = np.clip(arr * gains, 0, 255)
    hsv = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 255)
    return Image.fromarray(cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB))


# Cityscapes classes that are never sky (used to clean the depth-based fallback)
NOT_SKY = ("building", "vegetation", "pole", "wall", "fence", "traffic light",
           "traffic sign", "terrain", "car", "truck", "bus", "person", "rider")


def night_sky(img: Image.Image, seg: dict, min_frac=0.02, disp_thresh=0.1):
    """Sky mask for a night image. SegFormer often finds no sky at night, so fall
    back to depth (far + touching the top border) minus anything segmentation
    labels as an object. Plain depth alone would also take dark trees and walls."""
    if "sky" in seg and seg["sky"].mean() >= min_frac:
        return seg["sky"], "segmentation"
    disp = estimate_disparity(img).copy()
    objects = np.zeros(disp.shape, bool)
    for lab in NOT_SKY:
        if lab in seg:
            objects |= seg[lab]
    objects = cv2.dilate(objects.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    disp[objects] = 1.0                          # objects can never be far sky
    return sky_mask(disp, disp_thresh), "depth-minus-objects"


def find_hood(img: Image.Image, search_frac=0.25, min_frac=0.03, max_frac=0.25,
              min_inliers=0.6, tol_frac=0.015, min_edge=20.0, trials=300, seed=0, deg=2):
    """Estimate the ego-vehicle hood (BDD dashcams show it at the bottom).
    Per column, take the strongest vertical brightness change in the bottom
    `search_frac` of the image (ignored if weaker than `min_edge`). The hood edge
    is a smooth arc, so RANSAC-fit a parabola: curbs and lane lines cover fewer
    columns and become outliers. Returns a bool mask, or None when fewer than
    `min_inliers` of all columns lie on the arc."""
    g = cv2.GaussianBlur(np.array(img.convert("L")).astype(np.float32), (0, 0), 3)
    h, w = g.shape
    top = int(h * (1 - search_frac))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=5))[top:]
    raw = gy.argmax(axis=0).astype(np.float32) + top               # boundary row per column
    valid = gy.max(axis=0) >= min_edge
    x = np.linspace(-1, 1, w, dtype=np.float32)          # normalised: well-conditioned fit
    xv, rv = x[valid], raw[valid]
    if len(xv) < min_inliers * w:
        return None
    tol = tol_frac * h
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(trials):
        i = rng.choice(len(xv), deg + 1, replace=False)
        if len(np.unique(xv[i])) < deg + 1:
            continue
        inl = np.abs(rv - np.polyval(np.polyfit(xv[i], rv[i], deg), xv)) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < min_inliers * w:
        return None
    line = np.polyval(np.polyfit(xv[best], rv[best], deg), x)        # refit on all inliers
    frac = (h - line).mean() / h
    if not (min_frac <= frac <= max_frac):
        return None
    return np.arange(h)[:, None] >= np.ceil(line)[None, :]


def paste_hood(out: Image.Image, src: Image.Image, hood: np.ndarray, feather=4):
    """Put the (brightened) original hood back over the diffusion output."""
    m = cv2.GaussianBlur(hood.astype(np.float32), (0, 0), feather)[..., None]
    o, s = np.array(out).astype(np.float32), np.array(src.convert("RGB")).astype(np.float32)
    return Image.fromarray(np.clip(o * (1 - m) + s * m, 0, 255).astype(np.uint8))


def _prepare_night(img, protect_boxes=None, gamma=0.6, sky=True, light_boxes=None):
    """Returns (prepared image, seg, info). light_boxes: boxes kept by light removal
    (default: protect_boxes). Pass only traffic lights so car headlights get removed."""
    den = denoise_night(img)
    img = remove_lights(den, protect_boxes=protect_boxes if light_boxes is None else light_boxes)
    img = color_correct(brighten(img, gamma=gamma))
    seg = segment(img)
    # gently lifted version for the hood: a car hood stays dark and glossy in daylight
    info = {"sky_source": None, "sky": None,
            "hood_src": color_correct(brighten(den, clip=1.5, gamma=0.85), saturation=1.0)}
    if sky:
        info["sky"], info["sky_source"] = night_sky(img, seg)
        img = fill_sky(img, info["sky"], protect_boxes=protect_boxes)
    return img, seg, info


def prepare_night(img: Image.Image, protect_boxes=None, gamma=0.6, sky=True, light_boxes=None):
    """Night preprocessing: denoise -> remove big lights -> brighten -> white balance
    -> daylight sky (segmentation, with a depth-minus-objects fallback)."""
    return _prepare_night(img, protect_boxes, gamma, sky, light_boxes)[0]


STREET_CLASSES = ("road", "sidewalk")


def street_mask(seg: dict, size, protect_boxes=None, street_value=0.5, box_value=0.8,
                smooth=31, min_cols=0.02, box_pad=8, feather=6):
    """Per-pixel pin-time map (see diffuse keep_mask) of what must stay:
    street_value for everything from the top of the road/sidewalk down in each column
    (so cones, barrels, curbs and cars standing on the street are included),
    box_value for every GT box (padded), 0 elsewhere."""
    w, h = size
    street = np.zeros((h, w), bool)
    for lab in STREET_CLASSES:
        if lab in seg:
            street |= seg[lab]
    m = np.zeros((h, w), np.float32)
    has = street.any(axis=0)
    if has.mean() >= min_cols:
        top = np.where(has, street.argmax(axis=0), h).astype(np.float32)
        r = smooth // 2
        top = np.array([np.median(top[max(0, i - r): i + r + 1]) for i in range(w)])
        m[np.arange(h)[:, None] >= top[None, :]] = street_value
    for x1, y1, x2, y2 in protect_boxes or []:
        sl = (slice(max(int(y1) - box_pad, 0), int(y2) + box_pad + 1),
              slice(max(int(x1) - box_pad, 0), int(x2) + box_pad + 1))
        m[sl] = np.maximum(m[sl], box_value)
    return cv2.GaussianBlur(m, (0, 0), feather)


def visibility(img: Image.Image, luma=40, ignore_bottom=0.15):
    """Fraction of the image (hood rows excluded) bright enough to hold real detail.
    Very dark night images carry no information in most of the frame: segmentation
    guesses (e.g. "building" for black sky) and diffusion invents a new scene."""
    l = np.array(img.convert("L"))
    l = l[: int(l.shape[0] * (1 - ignore_bottom))]
    return float((cv2.GaussianBlur(l, (0, 0), 2) > luma).mean())


def night_to_day(img: Image.Image, strength=0.65, sun_altitude_angle=60, seed=42,
                 protect_boxes=None, control_end=0.8, light_boxes=None, keep_hood=True,
                 min_visibility=0.06, scene_min_visibility=0.12, keep_street=True,
                 keep_until=0.5, box_keep_until=0.8):
    """Turn a night photo into day. Returns (image, meta) like generate(), or
    (None, meta) with meta["skipped"] = reason when the image is too dark.
    protect_boxes: ALL GT boxes of the image. Their Canny edges are always kept and
                   sky fill skips them.
    light_boxes  : boxes whose lights are NOT removed (pass GT traffic lights). Default
                   protect_boxes, which also keeps car headlights glowing.
    keep_hood    : paste the brightened original hood back (if one is detected).
    min_visibility       : skip images with visibility() below this (calibrate first).
    scene_min_visibility : below this, don't add segmentation words to the prompt
                           (segmentation is unreliable on very dark images).
    keep_street    : pin the street to the input early in denoising (relit, not redrawn):
    keep_until     : pin time for road, sidewalk and objects standing on them
    box_keep_until : pin time for GT boxes (longer: labeled objects must not vanish)"""
    vis = visibility(img)
    if vis < min_visibility:
        return None, {"skipped": "too dark", "visibility": vis}
    clean, seg, info = _prepare_night(img, protect_boxes=protect_boxes, light_boxes=light_boxes)
    scene = scene_prompt(seg) if vis >= scene_min_visibility else ""
    keep = (street_mask(seg, clean.size, protect_boxes, street_value=keep_until,
                        box_value=box_keep_until) if keep_street else None)
    out, meta = generate(clean, Weather(sun_altitude_angle=sun_altitude_angle, seed=seed),
                         strength_override=strength,
                         extra_prompt=_join(DAY_PROMPT, scene),
                         extra_negative=DAY_NEGATIVE, canny=(50, 120), edge_blur=5,
                         edge_min_disp=0.0, control_weights=(0.8, 0.6),
                         control_end=control_end, sun_shading=False,
                         protect_boxes=protect_boxes, keep_mask=keep)
    meta.update(keep_until=keep_until if keep_street else None,
                box_keep_until=box_keep_until if keep_street else None)
    info["keep_mask"] = keep
    hood = find_hood(info["hood_src"]) if keep_hood else None
    if hood is not None:
        out = paste_hood(out, info["hood_src"], hood)
    meta.update(seg_model=SEG_MODEL, sky_source=info["sky_source"], visibility=vis,
                scene_prompt=scene,
                hood_pasted=hood is not None,
                hood_frac=float(hood.mean()) if hood is not None else 0.0)
    return out, meta


# Example (in a notebook):
# img = Image.open("bdd100k/images/100k/train/xxxx.jpg")
# w = Weather(cloudiness=80, precipitation=70, fog_density=20, sun_altitude_angle=-10)
# out, meta = generate(img, w)
# out.save("xxxx_rain_dusk.jpg"); json.dump(meta, open("xxxx_rain_dusk.json", "w"))
#
# Sweep:
# for s, out, meta in strength_sweep(img, w):
#     out.save(f"xxxx_s{s}.jpg")
#
# Night -> day (experimental):
# out, meta = night_to_day(night_img, strength=0.7)
# for s in (0.6, 0.7, 0.8): out, _ = night_to_day(night_img, strength=s)
