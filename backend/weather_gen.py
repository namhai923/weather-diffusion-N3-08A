"""
weather_gen.py - controllable weather generator for labeled driving images (BDD100K).

Turns a clear-day image into night, dusk, rain, fog or snow without moving objects, so the
original bounding boxes stay valid. Main entry point:

    generate(img, Weather(...), protected_boxes=boxes) -> (PIL image, same size as input; meta dict)

Pipeline:
    1. Weather sliders (CARLA WeatherParameters names, plus snow) -> prompt and strength
    2. Depth Anything V2 (Base, Small fallback), computed once and reused
    3. Scene priors before diffusion (SegFormer-B0 ADE20K masks): night lamp removal and Retinex
       relighting, dusk grade (DUSK_PRIOR), overcast sky, rain grade with wet road and
       reflections (RAIN_PRIOR), winter snow cover
    4. Canny + Depth + Tile ControlNet img2img (1024x576 on GPUs with >= 10 GB), DPM++ 2M Karras.
       Prompts put weather and time phrases first and are fitted to CLIP's 77 tokens.
       Ground-truth boxes are pinned to the input latents for part of the run, longer for
       small boxes (box_pin, BOX_PIN_SMALL / BOX_PIN_LARGE)
    5. Restore fine source detail, then 2.5D physics after diffusion: rain streaks, snowflakes,
       fog (FOG_EFFECT_SCALE, PRECIP_EFFECT_SCALE, SNOW_EFFECT_SCALE)

generate(..., use_diffusion=False) is a CPU physics-only preview. Diffusion runs on CUDA or
Apple MPS. The meta dict records what actually ran (prompts, strength, pinned cells, models).
The development history and benchmark results are in README.md.
"""

from dataclasses import asdict, dataclass, field
import gc
from hashlib import sha256
from http.client import HTTPException as HTTPProtocolError
import json
from math import ceil, floor
import os
from pathlib import Path
from typing import Literal, Optional
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image, ImageEnhance


DEFAULT_EXPOSURE_EV = 3.0

# Generator settings (see module docstring)
BOX_PIN_SMALL = 0.90       # pin time (fraction of run steps) for tiny boxes
BOX_PIN_LARGE = 0.70       # pin time for big boxes (side >= BOX_PIN_LARGE_SIDE px)
BOX_PIN_SMALL_SIDE = 24.0  # sqrt(box area) in source px at or below which BOX_PIN_SMALL applies
BOX_PIN_LARGE_SIDE = 200.0
BOX_PIN_NIGHT_SOURCE = 0.6  # pin times are scaled by this for night sources (relit input is grainy)
FOG_EFFECT_SCALE = 0.95
PRECIP_EFFECT_SCALE = 0.55
SNOW_EFFECT_SCALE = 0.28
PREVIEW_SUN_SHADING = 0.22  # Lambert sun shading strength, physics-only preview (diffusion relights)
DUSK_PRIOR = True
RAIN_PRIOR = True  # wet road, reflections and storm grade before diffusion
PROMPT_MAX_TOKENS = 77  # CLIP text encoder limit; longer prompts are cut phrase by phrase from the end
MAX_EXPOSURE_EV = 6.0

# SegFormer ONNX cache; WEATHER_DIFFUSION_CACHE moves it (e.g. onto a Modal Volume)
CACHE_DIR = Path(os.getenv("WEATHER_DIFFUSION_CACHE") or Path.home() / ".cache" / "weather_diffusion")

LUMA_WEIGHTS = np.float32([0.2126, 0.7152, 0.0722])  # Rec. 709 luma from RGB

# Source/target time of day. Weather.source_timeofday=None means "guess from brightness".
TimeOfDay = Literal["daytime", "dawn/dusk", "night"]
TIME_LABELS: dict[str, str] = {
    "daytime": "Daytime",
    "dawn/dusk": "Dawn / dusk",
    "night": "Night",
}
TARGET_ALTITUDES = {
    "daytime": 45.0,
    "golden_hour": 8.0,
    "dawn/dusk": -5.0,
    "night": -25.0,
}

# (label, (cloudiness, precipitation, fog_density, wetness, snow))
WEATHER_PRESETS = {
    "clear": ("Clear", (0, 0, 0, 0, 0)),
    "partly_cloudy": ("Partly cloudy", (35, 0, 0, 0, 0)),
    "overcast": ("Overcast", (85, 0, 10, 10, 0)),
    "drizzle": ("Drizzle / wet road", (70, 30, 15, 60, 0)),
    "heavy_rain": ("Heavy rain", (90, 85, 22, 90, 0)),
    "storm": ("Storm + fog", (100, 95, 32, 100, 0)),
    "foggy": ("Dense fog", (75, 0, 80, 25, 0)),
    "snowy": ("Snowfall", (85, 0, 30, 45, 80)),
}
WEATHER_FIELDS = ("cloudiness", "precipitation", "fog_density", "wetness", "snow")

# ADE20K 0-based class indices from SegFormer-B0
_ADE_NON_SKY_OBSTACLES = (
    1, 4, 9, 12, 17, 20, 25, 32, 43, 48, 52, 53, 61, 66, 72,
    80, 83, 84, 87, 93, 102, 116, 127, 136,
)
# Exclude streetlight (87) and pole (93) so overhead streetlamps can be turned off in night->day.
_ADE_FOREGROUND_OBJECTS = (12, 20, 43, 80, 83, 102, 116, 127, 136)


# ---------------------------------------------------------------------------
# 0. Device detection, Resolution selection & Exposure helpers
# ---------------------------------------------------------------------------
def detect_device(preferred: Optional[str] = None) -> str:
    """Return best available torch device ('cuda', 'mps', or 'cpu'); 'cpu' without torch
    (the API's physics-only mode runs without it)."""
    try:
        import torch
    except ImportError:
        return "cpu"

    if preferred and preferred not in ("auto", ""):
        req = preferred.lower()
        if req.startswith("cuda") and torch.cuda.is_available():
            return preferred
        if req == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if req == "cpu":
            return "cpu"
        print(f"[weather_gen] device '{preferred}' is not available, using the best available one")

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _clear_device_cache(device: str):
    import torch

    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        try:
            torch.mps.empty_cache()
        except (RuntimeError, AttributeError):  # older torch builds without an MPS allocator
            pass


def _make_generator(device: str, seed: int):
    import torch

    # the generator must live on the pipeline's GPU ("cuda:1" for a second process on T4 x2)
    gen_device = device if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    return torch.Generator(device=gen_device).manual_seed(int(seed))


def _cuda_index(device: str) -> int:
    """'cuda:1' -> 1, 'cuda' -> 0."""
    _, _, index = device.partition(":")
    return int(index) if index.isdigit() else 0


def _vram_gb(device: str) -> float:
    import torch

    return torch.cuda.get_device_properties(_cuda_index(device)).total_memory / (1024 ** 3)


def select_optimal_max_side(device: str) -> int:
    """Use 1024px wide processing (1024x576) on >=10GB CUDA GPUs (Colab T4 / Kaggle P100) for crisp details."""
    if not device.startswith("cuda"):
        return 768
    import torch

    if torch.cuda.is_available():
        try:
            if _vram_gb(device) >= 10.0:
                return 1024
        except RuntimeError:  # cannot read device properties: use the safe size
            return 768
    return 768


def compute_work_size(size: tuple[int, int], max_side: int = 1024) -> tuple[int, int]:
    """Keep aspect ratio and round dimensions to multiples of 8 (1280x720 -> 1024x576 on GPU)."""
    width, height = size
    scale = min(1.0, max_side / max(width, height))
    w8 = max(64, int(round((width * scale) / 8.0)) * 8)
    h8 = max(64, int(round((height * scale) / 8.0)) * 8)
    return (w8, h8)


def infer_timeofday(img: Image.Image) -> str:
    """Automatically estimate whether a road image was captured at night, dawn/dusk, or daytime."""
    preview = img.convert("RGB")
    preview.thumbnail((320, 180), Image.Resampling.BILINEAR)
    arr = np.asarray(preview, dtype=np.float32)
    luma = arr @ LUMA_WEIGHTS
    upper = luma[: max(1, int(luma.shape[0] * 0.55))]
    median_luma = float(np.median(luma))
    upper_p75 = float(np.percentile(upper, 75))
    dark_fraction = float(np.mean(luma < 38.0))
    if (median_luma < 48.0 and dark_fraction > 0.45) or upper_p75 < 42.0:
        return "night"
    if median_luma < 92.0 and upper_p75 < 115.0:
        return "dawn/dusk"
    return "daytime"


def adjust_exposure(img: Image.Image, exposure_ev: float = DEFAULT_EXPOSURE_EV) -> Image.Image:
    """Brighten existing RGB pixels in linear space with smooth highlight roll-off."""
    exposure_ev = float(exposure_ev)
    if not 0 <= exposure_ev <= MAX_EXPOSURE_EV:
        raise ValueError(f"exposure_ev must be between 0 and {MAX_EXPOSURE_EV:g}")

    rgb_image = img.convert("RGB")
    if exposure_ev == 0:
        return rgb_image

    rgb = np.asarray(rgb_image, dtype=np.float32) / 255.0
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    peak = linear.max(axis=2, keepdims=True)
    gain = 2.0 ** exposure_ev
    linear *= gain / (1.0 + (gain - 1.0) * peak)
    rgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    return Image.fromarray(np.rint(np.clip(rgb, 0, 1) * 255.0).astype(np.uint8))


# ---------------------------------------------------------------------------
# 1. Parameters
# ---------------------------------------------------------------------------
@dataclass
class Weather:
    cloudiness: float = 0
    precipitation: float = 0
    fog_density: float = 0
    wetness: float = 0
    snow: float = 0
    sun_altitude_angle: float = 45
    sun_azimuth_angle: float = 0
    seed: int = 42
    # The project uses clear-day sources (CLAUDE.md §3). None = guess from image brightness.
    source_timeofday: Optional[TimeOfDay] = "daytime"

    @property
    def target_timeofday(self) -> str:
        if self.sun_altitude_angle < -10:
            return "night"
        if self.sun_altitude_angle < 0:
            return "dawn/dusk"
        return "daytime"

    @property
    def night_to_day(self) -> bool:
        return self.source_timeofday == "night" and self.sun_altitude_angle >= 0

    @property
    def day_to_night(self) -> bool:
        return self.source_timeofday == "daytime" and self.sun_altitude_angle < -10

    @property
    def winter(self) -> bool:
        """Snow edit that uses the winter prior and winter prompt (not on the night -> day path)."""
        return self.snow > 0 and not self.night_to_day

    def resolved_for(self, img: Image.Image) -> "Weather":
        """Return a copy with source_timeofday inferred from img if not explicitly set."""
        if self.source_timeofday in TIME_LABELS:
            return self
        data = asdict(self)
        data["source_timeofday"] = infer_timeofday(img)
        return Weather(**data)

    @classmethod
    def from_preset(
        cls,
        preset: str = "clear",
        *,
        target_time: str = "daytime",
        source_time: Optional[TimeOfDay] = "daytime",
        seed: int = 42,
        sun_azimuth_angle: float = 0,
    ) -> "Weather":
        if preset not in WEATHER_PRESETS:
            raise ValueError(f"unknown preset '{preset}'; choose one of {list(WEATHER_PRESETS)}")
        if target_time not in TARGET_ALTITUDES:
            raise ValueError(f"unknown target_time '{target_time}'; choose one of {list(TARGET_ALTITUDES)}")
        values = dict(zip(WEATHER_FIELDS, WEATHER_PRESETS[preset][1]))
        return cls(
            **values,
            sun_altitude_angle=TARGET_ALTITUDES[target_time],
            sun_azimuth_angle=sun_azimuth_angle,
            seed=seed,
            source_timeofday=source_time,
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


# ---------------------------------------------------------------------------
# 2. Parameter mapper: Weather -> Prompt + Negative + Strength + Control scales
# ---------------------------------------------------------------------------
@dataclass
class SceneMasks:
    """Per-image maps from precondition_scene(), shared by the control maps, diffusion and the
    detail restore. clean_source: the source after night lamp removal (or the source itself)."""

    clean_source: Optional[Image.Image] = None
    halo_mask: Optional[np.ndarray] = None
    sky_alpha: Optional[np.ndarray] = None
    seg_info: Optional[dict] = None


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
    box_pin_skipped: Optional[str] = None  # why no latent cell was pinned (None when pinned)
    lcm: bool = False
    tile: bool = False
    base_model: Optional[str] = None

    @classmethod
    def preview(cls, prompt: str, negative: str, work_size: tuple) -> "DiffusionRun":
        return cls(prompt=prompt, negative=negative, work_size=work_size, box_pin_skipped="no diffusion")


def _box_dict(box) -> dict:
    """{"x1", "y1", "x2", "y2"} from an (x1, y1, x2, y2) sequence or a BDD label dict
    (with or without "box2d"); {} if the box has no coordinates."""
    if isinstance(box, dict):
        b = box.get("box2d", box)
        if not all(k in b for k in ("x1", "y1", "x2", "y2")):
            return {}
        return {k: float(b[k]) for k in ("x1", "y1", "x2", "y2")}
    if box is not None and len(box) >= 4:
        return dict(zip(("x1", "y1", "x2", "y2"), (float(v) for v in box[:4])))
    return {}


def _box_slices(box, shape, *, pad: int = 0, scale: tuple[float, float] = (1.0, 1.0)):
    """(rows, cols) slices covering box in an array of shape (h, w, ...): coordinates scaled by
    scale=(sx, sy), rounded outward and padded by pad px, clipped to the array. None if empty."""
    b = _box_dict(box)
    if not b:
        return None
    h, w = shape[:2]
    sx, sy = scale
    x1, y1 = max(0, floor(b["x1"] * sx) - pad), max(0, floor(b["y1"] * sy) - pad)
    x2, y2 = min(w, ceil(b["x2"] * sx) + pad), min(h, ceil(b["y2"] * sy) + pad)
    if x1 >= x2 or y1 >= y2:
        return None
    return slice(y1, y2), slice(x1, x2)


def _is_tunnel(scene: Optional[str]) -> bool:
    """Enclosed road tunnel (SegFormer scene class): no sky, so no falling snow or rain
    prior and no snow cover; the prompt describes the tunnel instead."""
    return scene == "tunnel"


def _tier(value: float, tiers: list[tuple[float, str]]) -> str:
    out = ""
    for th, text in tiers:
        if value >= th:
            out = text
    return out


SCENE_ANCHORS = {
    "city street": "same urban city street with existing buildings, sidewalks and traffic lights",
    "highway": "same open multi-lane highway with guardrails and highway signs",
    "residential": "same residential street with houses, trees and parked cars",
    "tunnel": "same enclosed road tunnel with concrete walls and ceiling",
}
SCENE_NEGATIVES = {
    "city street": "open countryside, dirt road, forest",
    "highway": "houses, storefronts, city blocks, sidewalks, pedestrian crossings, intersections",
    "residential": "skyscrapers, multi-lane highway, tunnel",
    "tunnel": "open sky, clouds, sun, blue sky, trees, roadside buildings, falling rain, falling snow",
}


def build_prompt(w: Weather, *, preconditioned: bool = True, scene: Optional[str] = None):
    """Weather and time phrases come first, the photo-style and scene-lock phrases last.
    CLIP reads only 77 tokens, and diffuse() cuts whole phrases from the end (_fit_tokens),
    so the phrases that set the target condition must never be the ones that get cut."""
    winter = w.winter
    upgraded = w.day_to_night or winter
    heavy_weather = w.precipitation >= 25 or w.fog_density >= 35 or w.snow >= 25
    wx = []  # weather + time of day: the target condition, kept first
    look = ["realistic dashcam photo"] if upgraded else [
        "RAW dashcam photograph of a real driving road scene, sharp focus, natural textures, "
        "authentic camera sensor realism"
    ]
    # Scene structure lock. The night -> day prompt does not use it.
    # generate() passes a scene only for day -> night and winter edits (the "upgraded" paths).
    use_scene = scene in SCENE_ANCHORS and not w.night_to_day

    a = w.sun_altitude_angle
    if a < -10:
        if w.day_to_night:
            wx.append(
                "deep night, dark blue-black sky, warm streetlights, red taillights, reflective lane markings"
            )
        else:
            wx.append("at night, dark night sky, street lights on, car headlights and tail lights glowing")
    elif a < 0:
        wx.append(
            "at dusk just after sunset, warm orange and violet twilight sky, low warm light, "
            "dim blue ambient shadows, car headlights and tail lights on"
        )
    elif a < 15:
        wx.append("golden hour sunlight, low warm sun, soft natural shadows")
    elif w.night_to_day:
        wx.append(
            "bright sunny daytime, natural outdoor sunlight evenly illuminating the entire road, "
            "vehicles, structures and roadside foliage, street lights turned off, crisp daylight colors"
        )
    elif heavy_weather:
        wx.append("daytime")  # no "bright" or "clear visibility": they fight rain, fog and snow
    else:
        wx.append("natural bright daytime lighting, clear road visibility, realistic colors")

    wx.append(_tier(w.precipitation, [
        (10, "light drizzle"),
        (40, "rainy weather, falling rain, raindrops"),
        (75, "heavy rain downpour, falling rain, wet road mist"),
    ]))

    wx.append(_tier(w.fog_density, [
        (15, "subtle atmospheric haze in the far distance"),
        (45, "foggy weather, misty road visibility"),
        (75, "dense thick fog, heavy atmospheric mist, low visibility"),
    ]))

    if winter:
        if _is_tunnel(scene):
            wx.append("road tunnel, wet asphalt near the entrance, snow outside")
        else:
            surface = "highway shoulders" if scene == "highway" else "sidewalks and roadside"
            wx.append(_tier(w.snow, [
                (0, f"light snowfall, dusting on {surface}"),
                (50, f"falling snow, snow-covered {surface}, slushy road"),
                (75, f"dense snowfall, thick snow on {surface}, slushy tire tracks"),
            ]))
    if upgraded:
        if use_scene:
            look.append(scene)
        look.append("same vehicles, lane layout and camera viewpoint")

    if not winter:  # snow on the night -> day path (no scene words there)
        wx.append(_tier(w.snow, [
            (20, "light snowfall, sparse falling snowflakes, lightly dusted snow on sidewalks and roadside"),
            (50, "falling snow, snow-covered sidewalks and roadside, slushy wet road"),
            (75, "heavy blizzard snowfall, thick snow-covered roadside, trees and rooftops, slushy wet road"),
        ]))

    effective_wetness = max(w.wetness, w.precipitation * 0.9, w.snow * 0.4)
    wx.append(_tier(effective_wetness, [
        (20, "damp asphalt road"),
        (50, "wet asphalt road with reflections"),
        (80, "soaked wet road, water puddles, tire reflections"),
    ]))

    if a >= 0 and w.cloudiness < 20 and w.fog_density < 25 and w.precipitation < 10 and w.snow < 20:
        wx.append("clean bright blue daytime sky with subtle natural wisps of white clouds")
    else:
        wx.append(_tier(w.cloudiness, [
            (20, "partly cloudy sky"),
            (50, "cloudy overcast sky"),
            (80, "heavy overcast grey sky"),
        ]))

    prompt = ", ".join(p for p in wx + look if p)

    # Negative: condition-specific phrases first, then object/scene lock, then generic quality.
    negative_parts = []
    if winter and not _is_tunnel(scene):
        negative_parts.append("summer greenery, oversized snowflakes, featureless white road")
    if w.day_to_night:
        negative_parts.append("daylight, bright sky, hard sun shadows, gray daylight, oversized light halos")
    if w.precipitation >= 25:
        negative_parts.append("dry road, dry asphalt, sunny, blue sky, hard shadows")
    if w.snow >= 30:
        negative_parts.append("dry road, green leaves, summer")
    if w.fog_density >= 45:
        negative_parts.append("clear visibility, sharp distant horizon")
    if upgraded:
        negative_parts.append("changed vehicles, warped lane markings, shifted camera")
    negative_parts.append("deformed cars, moved vehicles, added cars, removed cars")
    negative_parts.append("cartoon, cgi, painting, blurry")  # short core; the long quality list is last
    if use_scene:
        negative_parts.append("changed buildings, altered road geometry, " + SCENE_NEGATIVES[scene])
    if a >= 0:
        negative_parts.append(
            "nighttime, dark night road, glowing orange street lights, car headlight beams on road, "
            "night glare, lens flare, dusk"
        )
    elif a < -10:
        negative_parts.append(
            "bright daylight, sunny blue sky, harsh noon sunlight, daytime shadows, overexposed white sky, "
            "flat grey ambient lighting, 3d simulation, video game, carla simulator, matte grey surfaces, "
            "unlit dead taillights, green sky halo"
        )
    negative_parts.append(
        "anime, 3d render, illustration, plastic texture, "
        "muddy, grainy noise, jpeg macroblocks, dark halo around buildings, black outline, "
        "banding, hallucinated skyscrapers, text, watermark"
    )
    negative = ", ".join(negative_parts)

    weather_change = max(
        w.precipitation / 100.0,
        w.fog_density / 110.0,
        w.snow / 90.0,
        w.wetness / 130.0,
        w.cloudiness / 180.0,
    )
    # Enough strength (0.55) for Realistic Vision V5.1 to synthesize crisp daytime surfaces,
    # while Canny + Depth + early-stopped Tile hold the layout.
    if w.night_to_day:
        base_strength = 0.55 if preconditioned else 0.68
        strength = float(np.clip(base_strength + 0.06 * weather_change, 0.50, 0.62 if preconditioned else 0.74))
        control_scale = float(np.clip(0.96 + 0.10 * weather_change, 0.92, 1.12))
    elif w.day_to_night:
        base_strength = 0.50 if preconditioned else 0.72
        strength = float(np.clip(base_strength + 0.08 * weather_change, 0.46, 0.60 if preconditioned else 0.78))
        control_scale = float(np.clip(0.96 + 0.10 * weather_change, 0.92, 1.12))
    elif winter:
        base_strength = 0.42 if preconditioned else 0.48
        strength = float(np.clip(base_strength + 0.17 * weather_change, 0.40, 0.60))
        control_scale = float(np.clip(0.96 + 0.10 * weather_change, 0.92, 1.12))
    elif w.source_timeofday and w.source_timeofday != w.target_timeofday:
        strength = float(np.clip(0.46 + 0.10 * weather_change, 0.42, 0.58))
        control_scale = float(np.clip(0.94 + 0.12 * weather_change, 0.90, 1.10))
    else:
        strength = float(np.clip(0.36 + 0.22 * weather_change, 0.34, 0.58))
        control_scale = float(np.clip(0.92 + 0.15 * weather_change, 0.88, 1.12))

    return prompt, negative, strength, control_scale


# ---------------------------------------------------------------------------
# 3. Depth Estimation (Depth Anything V2 Base on GPU / Small fallback)
# ---------------------------------------------------------------------------
DEPTH_MODEL_GPU = "depth-anything/Depth-Anything-V2-Base-hf"
DEPTH_MODEL_FALLBACK = "depth-anything/Depth-Anything-V2-Small-hf"

_depth_pipe = None
_depth_pipe_device = None
_depth_model_name: Optional[str] = None  # model actually loaded (reported as meta "depth_source")


# Hub/network/file errors that justify a fallback (base model, Tile, LCM, depth). Everything else
# (CUDA OOM, RuntimeError) propagates so it is not hidden behind a quieter model.
_LOAD_FALLBACK_ERRORS = (OSError, ValueError)


def _load_with_fallback(load, preferred: str, fallback: str, *, errors: tuple = _LOAD_FALLBACK_ERRORS):
    """load(preferred); on one of `errors` print why and load(fallback). Returns (object, model id
    actually loaded). Other errors (OOM, bugs) propagate, so they are never hidden (CLAUDE.md §7.5)."""
    try:
        return load(preferred), preferred
    except errors as e:
        if preferred == fallback:
            raise
        print(f"[weather_gen] could not load {preferred} ({type(e).__name__}: {e}); falling back to {fallback}")
        return load(fallback), fallback


def _release_depth_pipe(device: str) -> None:
    """Drop the cached depth model and free its memory (MPS shares one memory pool with diffusion)."""
    global _depth_pipe, _depth_pipe_device
    if _depth_pipe is None:
        return
    _depth_pipe = None
    _depth_pipe_device = None
    _clear_device_cache(device)


def _prepare_depth_input(img: Image.Image, source_timeofday: Optional[str] = None) -> Image.Image:
    """Lift crushed dark shadows before running Depth Anything V2 on night frames."""
    mode = source_timeofday or infer_timeofday(img)
    if mode != "night":
        return img.convert("RGB")
    lifted = adjust_exposure(img, 2.3)
    arr = np.asarray(lifted, dtype=np.uint8)
    arr = cv2.bilateralFilter(arr, 5, 22, 22)
    return Image.fromarray(arr)


def estimate_disparity(img: Image.Image, device: Optional[str] = None, source_timeofday: Optional[str] = None):
    """Smooth relative inverse depth (float32 array; the model runs in fp16 on GPU) in 0..1 (1 = closest, 0 = farthest sky/horizon)."""
    global _depth_pipe, _depth_pipe_device, _depth_model_name
    import torch
    from transformers import pipeline

    resolved_device = detect_device(device if isinstance(device, str) else None)
    if isinstance(device, int):
        pipe_device = device if (device >= 0 and torch.cuda.is_available()) else -1
    elif resolved_device.startswith("cuda"):
        # two GPUs: depth goes to the one diffusion does not use (CLAUDE.md §6)
        diffusion_gpu = _cuda_index(resolved_device)
        pipe_device = (1 - diffusion_gpu if diffusion_gpu < 2 else 0) if torch.cuda.device_count() >= 2 else diffusion_gpu
    elif resolved_device == "mps":
        pipe_device = "mps"
    else:
        pipe_device = -1

    if _depth_pipe is None or _depth_pipe_device != pipe_device:
        preferred_model = DEPTH_MODEL_GPU if (isinstance(pipe_device, int) and pipe_device >= 0) else DEPTH_MODEL_FALLBACK
        dtype = torch.float16 if (isinstance(pipe_device, int) and pipe_device >= 0) else torch.float32
        # torch_dtype works on every transformers version allowed by requirements-gpu.txt
        _depth_pipe, _depth_model_name = _load_with_fallback(
            lambda model: pipeline("depth-estimation", model=model, device=pipe_device, torch_dtype=dtype),
            preferred_model,
            DEPTH_MODEL_FALLBACK,
        )
        _depth_pipe_device = pipe_device

    depth_input = _prepare_depth_input(img, source_timeofday=source_timeofday)
    out = _depth_pipe(depth_input)
    if "predicted_depth" in out:
        pred = out["predicted_depth"]
        disp = pred.detach().cpu().float().numpy() if hasattr(pred, "detach") else np.asarray(pred, dtype=np.float32)
        if disp.ndim == 3:
            disp = disp.squeeze(0)
    else:
        disp = np.array(out["depth"], dtype=np.float32)

    if (disp.shape[1], disp.shape[0]) != img.size:
        disp = cv2.resize(disp, img.size, interpolation=cv2.INTER_CUBIC)

    p_low, p_high = np.percentile(disp, [0.5, 99.6])
    disp = np.clip((disp - p_low) / max(float(p_high - p_low), 1e-6), 0.0, 1.0)
    return disp.astype(np.float32)


def estimate_distance(img: Image.Image, device: Optional[str] = None, source_timeofday: Optional[str] = None):
    """0 = near, 1 = far. Used by 2.5D physical weather effects."""
    return 1.0 - estimate_disparity(img, device=device, source_timeofday=source_timeofday)


def colorize_depth(disparity: np.ndarray, size: Optional[tuple[int, int]] = None) -> Image.Image:
    """Create a false-color visualization (Inferno) of disparity (warm/bright = close, dark = far)."""
    d8 = np.clip(disparity * 255.0, 0, 255).astype(np.uint8)
    if size is not None and (d8.shape[1], d8.shape[0]) != size:
        d8 = cv2.resize(d8, size, interpolation=cv2.INTER_AREA)
    colored_bgr = cv2.applyColorMap(d8, cv2.COLORMAP_INFERNO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(colored_rgb)


# ---------------------------------------------------------------------------
# 4. Physical effects (2.5D Depth-aware). Never move objects -> BDD labels stay valid.
# ---------------------------------------------------------------------------
def apply_fog(
    img: np.ndarray,
    distance: np.ndarray,
    fog_density: float,
    *,
    night: bool = False,
    dusk: bool = False,
    snow: float = 0.0,
    precipitation: float = 0.0,
    effect_scale: float = 1.0,
) -> np.ndarray:
    """Koschmieder atmospheric scattering: I = J*t + A*(1 - t), t = exp(-beta * d)."""
    if fog_density <= 0 or effect_scale <= 0:
        return img
    density = np.clip(fog_density, 0, 100) / 100.0
    beta = (0.04 + 2.6 * (density ** 1.5)) * float(effect_scale)
    dist = distance if distance.ndim == 2 else distance.squeeze(-1)
    effective_d = np.clip((dist - 0.06) / 0.94, 0.0, 1.0) ** 1.15
    t = np.exp(-beta * effective_d)[..., None]

    if night:
        airlight = np.array([44, 50, 64], dtype=np.float32)
    elif dusk:
        airlight = np.array([138, 134, 152], dtype=np.float32)
    elif precipitation >= 60:
        airlight = np.array([150, 157, 166], dtype=np.float32)
    elif snow >= 40:
        airlight = np.array([224, 229, 236], dtype=np.float32)
    else:
        airlight = np.array([210, 216, 222], dtype=np.float32)

    out = img.astype(np.float32) * t + airlight * (1.0 - t)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_rain(
    img: np.ndarray,
    precipitation: float,
    seed: int = 0,
    angle_deg: float = -11.0,
    distance: Optional[np.ndarray] = None,
    effect_scale: float = 1.0,
) -> np.ndarray:
    """Depth-layered slanted rain streaks + subtle atmospheric rain veil."""
    if precipitation <= 0 or effect_scale <= 0:
        return img
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    p = np.clip(precipitation, 0, 100) / 100.0
    out = img.astype(np.float32) * (1.0 - 0.08 * p * effect_scale)

    layers = [
        (0.0028 * p, int(8 + 13 * p), 1, 3, 0.20 * effect_scale, 0.25, 1.00),
        (0.0012 * p, int(15 + 24 * p), 1, 5, 0.28 * effect_scale, 0.00, 0.75),
    ]
    rad = np.radians(angle_deg)
    for density, length, thickness, ksize, alpha_gain, d_min, d_max in layers:
        n_drops = min(3200, max(1, int(density * h * w)))
        layer = np.zeros((h, w), dtype=np.float32)
        dx = int(round(length * np.sin(rad)))
        dy = int(round(length * np.cos(rad)))
        xs = rng.integers(0, w, n_drops)
        ys = rng.integers(0, h, n_drops)
        intensities = rng.uniform(0.30, 0.82, n_drops)
        for x, y, val in zip(xs, ys, intensities):
            cv2.line(layer, (int(x), int(y)), (int(x + dx), int(y + dy)), float(val), thickness, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (ksize, ksize), 0)
        if distance is not None and distance.shape[:2] == (h, w):
            weight = np.clip((distance - (d_min - 0.15)) / 0.20, 0, 1) * np.clip(((d_max + 0.15) - distance) / 0.20, 0, 1)
            layer *= weight
        streaks = layer[..., None] * 210.0 * (alpha_gain * (0.5 + 0.5 * p))
        out = 255.0 - (255.0 - out) * (255.0 - streaks) / 255.0

    return np.clip(out, 0, 255).astype(np.uint8)


def apply_snow(
    img: np.ndarray,
    snow: float,
    distance: Optional[np.ndarray] = None,
    seed: int = 0,
    night: bool = False,
    effect_scale: float = 1.0,
    *,
    ground_frost: bool = False,
) -> np.ndarray:
    """Composite distant and near snowfall over the winter lighting and surface prior.

    ground_frost=True is the night -> day variant (no winter prior ran): it frosts the flat
    near ground and draws flakes without depth weighting."""
    if snow <= 0 or effect_scale <= 0:
        return img
    rng = np.random.default_rng(seed + 101)
    h, w = img.shape[:2]
    s = np.clip(snow, 0, 100) / 100.0
    out = img.astype(np.float32)
    dist = distance if distance is not None and distance.shape == (h, w) else None

    if ground_frost and dist is not None:
        d_smooth = cv2.GaussianBlur(distance.astype(np.float32), (0, 0), 5.0) * 35.0
        gy = cv2.Sobel(d_smooth, cv2.CV_32F, 0, 1, ksize=5)
        rows = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        ground_band = np.clip((rows - 0.44) / 0.35, 0, 1) * np.clip((0.90 - rows) / 0.12, 0, 1)
        near_mask = np.clip((0.90 - distance) / 0.18, 0.0, 1.0)
        flat_upward = np.clip(1.0 - np.abs(gy) * 0.45, 0, 1) * ground_band * near_mask
        frost_color = np.float32([125, 132, 145] if night else [228, 233, 240])
        frost_alpha = (0.14 * s * effect_scale) * flat_upward[..., None]
        out = out * (1.0 - frost_alpha) + frost_color * frost_alpha

    flake_specs = [
        (0.0020 * s, (1, 2), 3, 0.28 * effect_scale),
        (0.0007 * s, (2, 4), 5, 0.38 * effect_scale),
        (0.00015 * s, (4, 6), 9, 0.24 * effect_scale),
    ]
    flake_tint = np.float32([195, 205, 220] if night else [245, 248, 252])
    for index, (density, (r_min, r_max), ksize, gain) in enumerate(flake_specs):
        n_flakes = min(2800, max(1, int(density * h * w)))
        layer = np.zeros((h, w), dtype=np.float32)
        xs = rng.integers(0, w, n_flakes)
        ys = rng.integers(0, h, n_flakes)
        radii = rng.integers(r_min, r_max + 1, n_flakes)
        vals = rng.uniform(0.45, 1.0, n_flakes)
        for x, y, r, val in zip(xs, ys, radii, vals):
            cv2.circle(layer, (int(x), int(y)), int(r), float(val), -1, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (ksize, ksize), 0)
        if not ground_frost and dist is not None:
            if index == 0:
                layer *= 0.20 + 0.80 * dist
            elif index == 2:
                layer *= 0.70 + 0.30 * (1.0 - dist)
        alpha = np.clip(layer[..., None] * gain, 0, 0.72)
        out = out * (1.0 - alpha) + flake_tint * alpha

    return np.clip(out, 0, 255).astype(np.uint8)


def sun_shading_strength(
    altitude: float,
    strength: float,
    *,
    cloudiness: float = 0.0,
    fog_density: float = 0.0,
    precipitation: float = 0.0,
) -> float:
    """Strength apply_sun_shading actually uses: 0 with the sun at or below the horizon, reduced
    by cloud, fog and rain, and 0 below 0.02 (too weak to apply)."""
    if altitude <= 0 or strength <= 0:
        return 0.0
    direct_sun_factor = (
        (1.0 - 0.85 * np.clip(cloudiness, 0, 100) / 100.0)
        * (1.0 - 0.90 * np.clip(fog_density, 0, 100) / 100.0)
        * (1.0 - 0.85 * np.clip(precipitation, 0, 100) / 100.0)
    )
    eff_strength = float(strength * direct_sun_factor)
    return eff_strength if eff_strength >= 0.02 else 0.0


def apply_sun_shading(
    img: np.ndarray,
    distance: np.ndarray,
    altitude: float,
    azimuth: float,
    strength: float = PREVIEW_SUN_SHADING,
    *,
    cloudiness: float = 0.0,
    fog_density: float = 0.0,
    precipitation: float = 0.0,
) -> np.ndarray:
    """Depth-normal Lambertian relighting for non-diffusion mode, strictly masked out on sky/far horizon."""
    eff_strength = sun_shading_strength(
        altitude, strength, cloudiness=cloudiness, fog_density=fog_density, precipitation=precipitation
    )
    if eff_strength == 0.0:
        return img

    dist = distance.astype(np.float32)
    foreground_weight = np.clip((0.88 - dist) / 0.16, 0.0, 1.0)
    d = cv2.GaussianBlur(dist, (0, 0), 7.0) * 30.0
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=5)
    normals = np.dstack([-gx, -gy, np.ones_like(d)])
    normals /= np.linalg.norm(normals, axis=2, keepdims=True) + 1e-6

    alt, az = np.radians(altitude), np.radians(azimuth)
    light = np.array([np.cos(alt) * np.cos(az), -np.cos(alt) * np.sin(az), np.sin(alt)], dtype=np.float32)
    shade = np.clip(normals @ light, 0, 1)
    shade = shade / (shade.mean() + 1e-6)
    local_strength = eff_strength * foreground_weight
    factor = (1.0 - local_strength) + local_strength * np.clip(shade, 0.75, 1.25)
    out = img.astype(np.float32) * factor[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 5. Semantic Segmentation, Top-Hat Lamp Turn-Off, Halo-Free Sky Matting & Retinex Pre-conditioning
# ---------------------------------------------------------------------------
SEG_MODEL_URL = (
    "https://huggingface.co/optimum/segformer-b0-finetuned-ade-512-512/resolve/"
    "bc01a2c52665fff5002aa58ec18381ae7444b4f2/model.onnx"
)
SEG_MODEL_SHA256 = "3a89102115fe3c16230502437b894844ba50cde6f7c800f9884e87c360bcbfc9"
SEG_MODEL_BYTES = 15_142_813  # exact size of the ONNX file; read no more than this


class SegModelUnavailable(RuntimeError):
    """The segmentation model failed its checksum, or an earlier load already failed."""


# What _load_seg_model treats as "segmentation unavailable" (priors then run without it).
# Other errors (bugs, ONNX runtime faults) propagate.
_SEG_LOAD_ERRORS = (OSError, ImportError, HTTPProtocolError, SegModelUnavailable)

_seg_model = None
_seg_model_error: Optional[str] = None  # set after one failed load, so offline hosts don't retry per call


def _load_seg_model():
    """SegFormer-B0 ADE20K (ONNX): sky, road, vehicle and foreground masks and the scene class
    for every prior. Loaded once; a failure is remembered and re-raised without
    retrying the 30 s download on every image. Reset _seg_model_error to None to retry."""
    global _seg_model, _seg_model_error
    if _seg_model is not None:
        return _seg_model
    if _seg_model_error is not None:
        raise SegModelUnavailable(f"segmentation model unavailable: {_seg_model_error}")
    try:
        _seg_model = _build_seg_model()
    except _SEG_LOAD_ERRORS as e:
        _seg_model_error = f"{type(e).__name__}: {e}"
        print(f"[weather_gen] segmentation model unavailable ({_seg_model_error}); scene priors are off")
        raise
    return _seg_model


def _build_seg_model():
    import onnxruntime as ort

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached_path = CACHE_DIR / "segformer_b0_ade_512.onnx"
    model_bytes = None
    if cached_path.is_file():
        data = cached_path.read_bytes()
        if sha256(data).hexdigest() == SEG_MODEL_SHA256:
            model_bytes = data

    if model_bytes is None:
        with urlopen(SEG_MODEL_URL, timeout=30) as response:
            model_bytes = response.read(SEG_MODEL_BYTES)
        if sha256(model_bytes).hexdigest() != SEG_MODEL_SHA256:
            raise SegModelUnavailable("segmentation model download is incomplete or the wrong version (sha256 mismatch)")
        try:
            cached_path.write_bytes(model_bytes)
        except OSError as e:  # still usable from memory; the next process downloads it again
            print(f"[weather_gen] could not cache the segmentation model at {cached_path} ({e})")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(model_bytes, options, providers=["CPUExecutionProvider"])


def _segment_scene_ade20k(img: Image.Image, *, daylight_source: bool = False) -> dict:
    """Run 150-class ADE20K SegFormer to extract sky margin, obstacle probability, foreground objects, and road."""
    w, h = img.size
    try:
        model = _load_seg_model()
    except _SEG_LOAD_ERRORS:
        return {
            "available": False,
            "error": _seg_model_error,
            "sky_margin": np.zeros((h, w), dtype=np.float32),
            "obstacle_prob": np.zeros((h, w), dtype=np.float32),
            "fg_object_mask": np.zeros((h, w), dtype=np.uint8),
            "road_mask": np.zeros((h, w), dtype=np.uint8),
            "streetlight_mask": np.zeros((h, w), dtype=np.uint8),
        }

    scale = 512 / max(w, h)
    in_size = (max(64, 32 * round(w * scale / 32)), max(64, 32 * round(h * scale / 32)))

    def _infer_logits(ev: float) -> np.ndarray:
        prev = (img if ev == 0 else adjust_exposure(img, ev)).resize(in_size, Image.Resampling.BILINEAR)
        px = np.asarray(prev, dtype=np.float32) / 255.0
        px = (px - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        (logits,) = model.run(None, {"pixel_values": px.transpose(2, 0, 1)[None].astype(np.float32)})
        return logits[0]

    if daylight_source:
        logits = _infer_logits(0.0)
    else:
        logits = 0.35 * _infer_logits(0.0) + 0.65 * _infer_logits(2.4)

    cls_small = logits.argmax(axis=0).astype(np.uint8)
    cls_map = cv2.resize(cls_small, (w, h), interpolation=cv2.INTER_NEAREST)

    other_max = np.maximum(logits[:2].max(axis=0), logits[3:].max(axis=0))
    sky_margin = cv2.resize(logits[2] - other_max, (w, h), interpolation=cv2.INTER_LINEAR)

    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    luma = rgb @ LUMA_WEIGHTS
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 3.0)

    real_signal = np.ones((h, w), dtype=bool) if daylight_source else ((luma >= 11.0) | (grad_mag >= 2.0))
    obs_raw = (np.isin(cls_map, _ADE_NON_SKY_OBSTACLES) & real_signal).astype(np.float32)
    obstacle_prob = cv2.GaussianBlur(obs_raw, (0, 0), max(3.0, min(w, h) / 150.0))

    fg_object_mask = (np.isin(cls_map, _ADE_FOREGROUND_OBJECTS) & real_signal).astype(np.uint8)
    road_mask = (cls_map == 6).astype(np.uint8)
    streetlight_mask = (cls_map == 87).astype(np.uint8)

    # Road scene classification from the SegFormer classes
    frac = lambda ids: float(np.isin(cls_map, ids).mean())
    sky_f, ceil_f = frac((2,)), frac((5,))
    building_f, house_f, tree_f = frac((1,)), frac((25,)), frac((4, 17))
    if ceil_f > 0.08 and sky_f < 0.02:
        scene = "tunnel"
    elif building_f > 0.16:
        scene = "city street"
    elif house_f > 0.03 or (tree_f > 0.18 and building_f > 0.03):
        scene = "residential"
    else:
        scene = "highway"
    return {
        "scene": scene,
        "available": True,
        "sky_margin": sky_margin,
        "obstacle_prob": obstacle_prob,
        "fg_object_mask": fg_object_mask,
        "road_mask": road_mask,
        "snow_surface_mask": np.isin(cls_map, (9, 11, 13, 29)).astype(np.uint8),  # grass, sidewalk, earth, field
        "vehicle_mask": np.isin(cls_map, (20, 80, 83)).astype(np.uint8),  # car, bus, truck
        "streetlight_mask": streetlight_mask,
    }


def _upper_sky_components(candidate: np.ndarray, top_fraction: float) -> np.ndarray:
    mask = candidate.astype(np.uint8)
    height = mask.shape[0]
    mask[int(height * 0.56) :] = 0
    _, segments = cv2.connectedComponents(mask)
    upper_ids = np.unique(segments[: max(1, int(height * top_fraction))])
    areas = np.bincount(segments.ravel())
    sky_ids = upper_ids[(upper_ids != 0) & (areas[upper_ids] >= max(1, mask.size // 450))]
    return np.isin(segments, sky_ids).astype(np.uint8)


def _guided_smooth(guide: np.ndarray, signal: np.ndarray, radius: int) -> np.ndarray:
    window = (2 * radius + 1, 2 * radius + 1)

    def mean(image):
        return cv2.boxFilter(image, cv2.CV_32F, window, normalize=True)

    guide_mean = mean(guide)
    signal_mean = mean(signal)
    variance = np.maximum(mean(guide * guide) - guide_mean ** 2, 0)
    covariance = mean(guide * signal) - guide_mean * signal_mean
    slope = covariance / (variance + (8 / 255) ** 2)
    intercept = signal_mean - slope * guide_mean
    return mean(slope) * guide + mean(intercept)


def sky_region_bounds(size, region):
    width, height = size
    left, top, right, bottom = region
    if not (0 <= left < right <= 100 and 0 <= top < bottom <= 100):
        raise ValueError("sky region width and height must be greater than 0%")
    return (
        floor(width * left / 100),
        floor(height * top / 100),
        ceil(width * right / 100),
        ceil(height * bottom / 100),
    )


def _suppress_night_point_lamps(
    img: Image.Image,
    *,
    disparity: Optional[np.ndarray] = None,
    fg_object_mask: Optional[np.ndarray] = None,
    protected_boxes=(),
) -> tuple[Image.Image, np.ndarray]:
    """Turn off both white & warm orange/amber artificial streetlamps (including dense rows of bridge lamps)
    using Morphological White Top-Hat + Opening background replacement.
    """
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]

    k_sz = max(15, 2 * round(min(h, w) / 42) + 1)
    k_ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    max_c = rgb.max(axis=2)
    opened_rgb = cv2.morphologyEx(rgb, cv2.MORPH_OPEN, k_ell)
    tophat = max_c.astype(np.float32) - opened_rgb.max(axis=2).astype(np.float32)

    lamp_spot = (tophat >= 28.0) & (max_c >= 80)
    lamp_spot[int(h * 0.52) :] = False

    if disparity is not None and disparity.shape == (h, w):
        lamp_spot[disparity >= 0.26] = False
        if fg_object_mask is not None and fg_object_mask.shape == (h, w):
            lamp_spot[(fg_object_mask > 0) & (disparity >= 0.16)] = False
    elif fg_object_mask is not None and fg_object_mask.shape == (h, w):
        lamp_spot[fg_object_mask > 0] = False

    for box in protected_boxes or ():
        region = _box_slices(box, lamp_spot.shape, pad=4)
        if region:
            lamp_spot[region] = False

    if not lamp_spot.any():
        return img, np.zeros((h, w), dtype=np.uint8)

    halo_mask = cv2.dilate(lamp_spot.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    alpha = cv2.GaussianBlur(halo_mask.astype(np.float32) / 255.0, (0, 0), 4.0)[..., None]
    cleaned = np.clip(rgb * (1.0 - 0.96 * alpha) + opened_rgb * (0.96 * alpha), 0, 255).astype(np.uint8)
    return Image.fromarray(cleaned), halo_mask


def _sky_mask(
    img: Image.Image,
    protected_boxes,
    *,
    region=None,
    daylight_source: bool = False,
    disparity: Optional[np.ndarray] = None,
    seg_info: Optional[dict] = None,
) -> np.ndarray:
    """Compute a tight, hole-free, edge-snapped sky matte with less black halo rings around towers/trees."""
    h, w = img.height, img.width
    if region is not None:
        left, top, right, bottom = sky_region_bounds(img.size, region)
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[top:bottom, left:right] = 1
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        return np.clip(distance / max(3.0, h / 36.0), 0, 1)

    seg = seg_info if seg_info is not None else _segment_scene_ade20k(img, daylight_source=daylight_source)
    sky_margin = seg["sky_margin"]
    obs_prob = seg["obstacle_prob"]

    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    luma = rgb @ LUMA_WEIGHTS

    if daylight_source:
        cand = ((sky_margin > 0.28) & (obs_prob < 0.32)).astype(np.uint8)
        if not seg["available"] and disparity is not None:
            cand = ((disparity < 0.09) & (luma > 90.0)).astype(np.uint8)
        sky_bin = _upper_sky_components(cand, 0.22)
    else:
        gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 2.5)
        rows = np.arange(h, dtype=np.float32)[:, None]

        bright_struct = (luma >= 46.0) | (grad_mag >= 7.5)
        disp_far_obs = (disparity >= 0.11) if disparity is not None else np.zeros((h, w), dtype=bool)
        seg_obs = (obs_prob >= 0.32) & ((sky_margin < -0.75) | (luma >= 22.0) | disp_far_obs)

        seg_sky = (sky_margin > 0.25) & (~seg_obs) & (~bright_struct)
        if disparity is not None:
            void_sky = (
                (rows < h * 0.46)
                & (disparity < 0.105)
                & (luma < 34.0)
                & (grad_mag < 5.2)
                & (~seg_obs)
                & (~bright_struct)
            )
        else:
            void_sky = np.zeros((h, w), dtype=bool)

        cand = cv2.morphologyEx(
            (seg_sky | void_sky).astype(np.uint8),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
        )
        cand[int(h * 0.52) :] = 0
        cand[bright_struct | seg_obs] = 0
        sky_bin = _upper_sky_components(cand, 0.20)

        # Fill small dark enclosed smudges inside open sky (e.g. windshield reflections)
        inv = (1 - sky_bin).astype(np.uint8)
        n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(inv)
        max_hole = int(0.015 * h * w)
        for idx in range(1, n_lbl):
            if stats[idx, cv2.CC_STAT_TOP] > 0 and stats[idx, cv2.CC_STAT_AREA] <= max_hole:
                hole_r = lbls == idx
                if np.percentile(luma[hole_r], 85) < 42.0 and float(obs_prob[hole_r].mean()) < 0.35:
                    sky_bin[hole_r] = 1

    for box in protected_boxes or ():
        region = _box_slices(box, sky_bin.shape, pad=2)
        if region:
            sky_bin[region] = 0

    if not sky_bin.any():
        return np.zeros((h, w), dtype=np.float32)

    # Tight edge-snapped guided matte (sigma=2.2, radius=4) -> sky follows tower/tree silhouettes closely.
    soft = cv2.GaussianBlur(sky_bin.astype(np.float32), (0, 0), 2.2)
    guide_img = img if daylight_source else adjust_exposure(img, 2.2)
    guide = np.asarray(guide_img.convert("L"), dtype=np.float32) / 255.0
    alpha = np.clip(_guided_smooth(guide, soft, 4), 0.0, 1.0)
    return alpha.astype(np.float32)


def _daylight_exposure(img: Image.Image) -> float:
    preview = img.convert("L")
    preview.thumbnail((320, 240), Image.Resampling.BILINEAR)
    luminance = np.asarray(preview)
    height, width = luminance.shape
    foreground = luminance[int(height * 0.45) : ceil(height * 0.85), int(width * 0.15) : ceil(width * 0.85)]
    level = max(13.0, float(np.percentile(foreground, 65)))
    return round(float(np.clip(3.0 + 0.8 * np.log2(43.0 / level), 1.8, 4.2)), 2)


def _retinex_night_to_day_tone(
    clean_img: Image.Image,
    sky_alpha: np.ndarray,
    cloud: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Retinex spatial illumination equalization: eliminates dark unlit night lanes & headlight cones,
    denoises shadow JPEG macroblocks, and neutralizes sodium orange cast.
    """
    clean_rgb = np.asarray(clean_img.convert("RGB"), dtype=np.float32)
    h, w = clean_rgb.shape[:2]
    luma = clean_rgb @ LUMA_WEIGHTS

    ev = round(float(np.clip(_daylight_exposure(clean_img) + 0.55, 2.6, 4.0)), 2)
    lifted = np.asarray(adjust_exposure(clean_img, ev), dtype=np.uint8)
    denoised = cv2.bilateralFilter(lifted, 9, 28, 9)
    sh_w = np.clip((45.0 - luma) / 35.0, 0.0, 1.0)[..., None]
    base_rgb = lifted.astype(np.float32) * (1.0 - 0.85 * sh_w) + denoised.astype(np.float32) * (0.85 * sh_w)

    lab = cv2.cvtColor(base_rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    illum_env = cv2.GaussianBlur(L, (0, 0), max(20.0, min(h, w) / 13.0))
    target_L = 146.0 - 16.0 * cloud
    L_day = L * np.clip(target_L / np.maximum(illum_env, 34.0), 0.72, 2.60)
    ambient_fill = (78.0 - 10.0 * cloud) * (1.0 - sky_alpha) * np.clip((56.0 - L) / 56.0, 0.0, 1.0)
    lab[..., 0] = np.clip(L_day + ambient_fill, 0.0, 246.0)

    # Neutralize warm sodium-lamp orange/yellow cast
    lab[..., 2] -= np.maximum(0.0, lab[..., 2] - 128.5) * 0.60
    for ch in (1, 2):
        lab[..., ch] = 128.0 + (lab[..., ch] - 128.0) * (1.0 - 0.45 * sh_w[..., 0])

    relit = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    return relit, ev


def _physics_day_to_night_relight(
    source_pixels: np.ndarray,
    disparity: Optional[np.ndarray],
    seg_info: dict,
    sky_alpha: np.ndarray,
    *,
    cloud: float = 0.0,
    protected_boxes=(),
) -> np.ndarray:
    """Color-preserving CIE LAB Day->Night preconditioning:
    1. Preserves 85-96% of original object chrominance (A, B) so white/silver cars, yellow lane lines,
       green bridge railings, and roadside signs keep their true colors under night lighting.
    2. Smooth depth-aware night exposure curve on L (no fake painted white spotlight oval on road).
    3. Surgical red LED taillight glow + subtle streetlamp glow + halo-free dark night sky.
    """
    rgb_u8 = np.clip(np.rint(source_pixels), 0, 255).astype(np.uint8)
    rgb = rgb_u8.astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    disp = disparity if (disparity is not None and disparity.shape == (h, w)) else np.broadcast_to(
        np.linspace(0.05, 0.85, h, dtype=np.float32)[:, None], (h, w)
    )

    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    L_orig = lab[..., 0]
    A_orig = lab[..., 1] - 128.0
    B_orig = lab[..., 2] - 128.0

    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]

    road_prob = cv2.GaussianBlur(seg_info["road_mask"].astype(np.float32), (0, 0), 15.0)
    fg_prob = cv2.GaussianBlur(seg_info["fg_object_mask"].astype(np.float32), (0, 0), 7.0)
    near_w = np.clip(disp, 0.0, 1.0) ** 0.75

    L_norm = np.clip(L_orig / 255.0, 0.0, 1.0)
    night_exposure = (
        0.20
        + 0.16 * near_w
        + 0.10 * road_prob * np.clip((0.90 - yy) / 0.08, 0.25, 1.0)
        + 0.12 * fg_prob
    )
    gentle_beam = (
        np.exp(-0.5 * (xx / 0.85) ** 2.0)
        * np.clip((yy - 0.46) / 0.25, 0.0, 1.0)
        * np.clip((0.90 - yy) / 0.09, 0.2, 1.0)
    )
    night_exposure += 0.08 * gentle_beam * (0.5 + 0.5 * road_prob)
    # A steeper curve and lower fill in the distance suppress residual daylight.
    # Retain enough foreground exposure for road paint and visible vehicles.
    far_background = np.clip((0.48 - disp) / 0.48, 0.0, 1.0)
    far_background *= (1.0 - 0.85 * road_prob) * (1.0 - 0.90 * fg_prob)
    L_night = (L_norm ** (1.18 + 0.40 * far_background)) * night_exposure
    L_night *= 255.0 * (1.0 - 0.35 * far_background)

    # Keep yellow/white road markings naturally reflective without bleaching their yellow color
    local_L = cv2.GaussianBlur(L_orig, (0, 0), 11.0)
    lane_mark = np.clip((L_orig - local_L - 8.0) / 28.0, 0.0, 1.0) * road_prob * np.clip((0.90 - yy) / 0.08, 0.0, 1.0)
    L_night = np.clip(L_night + lane_mark * 60.0, 0.0, 245.0)

    chroma_keep = np.clip(0.58 + 0.38 * np.clip(L_night / 52.0, 0.0, 1.0), 0.58, 0.96)
    shadow_cool = -2.4 * np.clip(1.0 - L_night / 65.0, 0.0, 1.0) * (1.0 - lane_mark)
    lab_night = np.empty_like(lab)
    lab_night[..., 0] = L_night
    lab_night[..., 1] = np.clip(128.0 + A_orig * chroma_keep, 0.0, 255.0)
    lab_night[..., 2] = np.clip(128.0 + B_orig * chroma_keep + shadow_cool, 0.0, 255.0)

    out = cv2.cvtColor(lab_night.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0

    # Subtle warm streetlamp bulbs on detected highway light poles (ADE20K class 87)
    sl_mask = seg_info.get("streetlight_mask")
    if sl_mask is not None and sl_mask.any():
        n_s, _, s_stats, _ = cv2.connectedComponentsWithStats(sl_mask)
        lamp_emit = np.zeros((h, w), dtype=np.float32)
        for s_i in range(1, n_s):
            sx, sy, sw_b, sh_b, sarea = (
                s_stats[s_i, cv2.CC_STAT_LEFT],
                s_stats[s_i, cv2.CC_STAT_TOP],
                s_stats[s_i, cv2.CC_STAT_WIDTH],
                s_stats[s_i, cv2.CC_STAT_HEIGHT],
                s_stats[s_i, cv2.CC_STAT_AREA],
            )
            if 8 <= sarea <= int(0.01 * h * w) and sy < int(h * 0.52):
                cx = min(w - 2, max(1, sx + sw_b // 2))
                cy = min(h - 2, max(1, sy + max(2, sh_b // 6)))
                cv2.circle(lamp_emit, (cx, cy), max(2, min(4, sw_b // 3 + 1)), 0.80, -1, cv2.LINE_AA)
        if lamp_emit.max() > 0:
            l_core = cv2.GaussianBlur(lamp_emit, (0, 0), 1.6)
            l_halo = cv2.GaussianBlur(lamp_emit, (0, 0), 12.0)
            warm_emit = l_core[..., None] * np.float32([1.0, 0.85, 0.56]) + l_halo[..., None] * np.float32([0.38, 0.28, 0.12])
            out = 1.0 - (1.0 - np.clip(out, 0.0, 1.0)) * np.exp(-warm_emit * 1.15)

    # Surgical compact red taillight glow on visible vehicles
    veh_mask = np.zeros((h, w), dtype=np.uint8)
    semantic_vehicles = seg_info.get("vehicle_mask")
    if semantic_vehicles is not None:
        veh_mask = semantic_vehicles.copy()
        veh_mask[: int(h * 0.38)] = 0
        veh_mask[int(h * 0.84) :] = 0
    for box in protected_boxes or ():
        category = box.get("category") if isinstance(box, dict) else None
        if category is None and semantic_vehicles is not None:
            continue
        if category is not None and category not in {"car", "truck", "bus", "motor", "motorcycle", "trailer"}:
            continue
        region = _box_slices(box, veh_mask.shape)
        if region:
            veh_mask[region] = 1

    if veh_mask.any():
        pure_red = (
            (veh_mask > 0)
            & ((rgb[..., 0] - rgb[..., 1]) > 0.15)
            & ((rgb[..., 0] - rgb[..., 2]) > 0.16)
            & (rgb[..., 1] < 0.42)
            & (rgb[..., 0] > 0.24)
        ).astype(np.uint8)

        synth_cores = np.zeros((h, w), dtype=np.float32)
        nr_all, r_lbls_all, r_stats_all, _ = cv2.connectedComponentsWithStats(pure_red)
        max_global_lens = max(36, int(0.0022 * h * w))
        for r_i in range(1, nr_all):
            rw, rh, rarea = (
                r_stats_all[r_i, cv2.CC_STAT_WIDTH],
                r_stats_all[r_i, cv2.CC_STAT_HEIGHT],
                r_stats_all[r_i, cv2.CC_STAT_AREA],
            )
            if 2 <= rarea <= max_global_lens and rw <= max(16, int(w * 0.035)) and max(rw, rh) / max(1, min(rw, rh)) <= 4.5:
                synth_cores[r_lbls_all == r_i] = 0.86

        if synth_cores.max() > 0:
            core_glow = cv2.GaussianBlur(synth_cores, (0, 0), 1.0)
            inner_bloom = cv2.GaussianBlur(synth_cores, (0, 0), 4.0)
            emit = (
                core_glow[..., None] * np.float32([1.05, 0.32, 0.16])
                + inner_bloom[..., None] * np.float32([0.55, 0.06, 0.04])
            )
            out = 1.0 - (1.0 - np.clip(out, 0.0, 1.0)) * np.exp(-emit * 1.25)

    if sky_alpha.max() >= 0.10:
        sky_soft = np.clip(sky_alpha, 0.0, 1.0)
        ys_s = np.where(sky_soft > 0.1)[0]
        hor = max(1, int(ys_s.max()) + 1) if ys_s.size else int(h * 0.45)
        g = (np.clip(np.arange(h, dtype=np.float32) / hor, 0.0, 1.0)[:, None, None]) ** 1.7
        zen = np.float32([8, 12, 22]) / 255.0
        hor_c = (np.float32([22, 30, 46]) * (1.0 - 0.35 * cloud) + np.float32([30, 34, 42]) * (0.35 * cloud)) / 255.0
        sky_col = zen + (hor_c - zen) * g
        a_s = sky_soft[..., None]
        out = out * (1.0 - a_s) + sky_col * a_s

    return np.clip(out * 255.0, 0.0, 255.0)


def _grade_daytime_sky_halo_free(
    pixels: np.ndarray,
    clean_source_rgb: np.ndarray,
    sky_alpha: np.ndarray,
    cloud: float,
) -> np.ndarray:
    """Composite daytime sky with boundary dark-rim color decontamination (reduces the black outline around towers)."""
    h = pixels.shape[0]
    ys = np.where(sky_alpha > 0.08)[0]
    horizon = max(int(h * 0.36), int(ys.max()) + 1) if ys.size else int(h * 0.42)
    grad = np.clip(np.arange(h, dtype=np.float32) / horizon, 0.0, 1.0)[:, None, None] ** 0.80

    zenith = np.float32([102, 154, 214]) * (1.0 - 0.55 * cloud) + np.float32([170, 178, 188]) * (0.55 * cloud)
    horizon_col = np.float32([204, 220, 236]) * (1.0 - 0.50 * cloud) + np.float32([200, 205, 210]) * (0.50 * cloud)
    sky_rgb = zenith + (horizon_col - zenith) * grad

    raw_luma = clean_source_rgb.astype(np.float32) @ LUMA_WEIGHTS
    near_sky = cv2.dilate(
        (sky_alpha > 0.05).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
    ) > 0
    decontam_w = ((near_sky & (raw_luma < 40.0)).astype(np.float32) * np.clip((40.0 - raw_luma) / 30.0, 0.0, 1.0))[..., None]
    decontaminated = pixels * (1.0 - 0.88 * decontam_w) + horizon_col * (0.88 * decontam_w)

    alpha = np.clip(sky_alpha * 0.97, 0.0, 1.0)[..., None]
    return decontaminated * (1.0 - alpha) + sky_rgb * alpha


def _grade_overcast_weather_sky(pixels: np.ndarray, sky_alpha: np.ndarray, w: Weather) -> np.ndarray:
    """Pre-grade bright blue daytime sky into overcast storm/winter grey when synthesizing rain/snow/fog."""
    if sky_alpha.max() < 0.12:
        return pixels
    h = pixels.shape[0]
    ys = np.where(sky_alpha > 0.08)[0]
    horizon = max(int(h * 0.36), int(ys.max()) + 1) if ys.size else int(h * 0.42)
    grad = np.clip(np.arange(h, dtype=np.float32) / horizon, 0.0, 1.0)[:, None, None]

    storm = max(w.precipitation / 100.0, w.cloudiness / 110.0)
    snow_f = w.snow / 100.0
    if snow_f >= 0.35:
        zen = np.float32([182, 190, 200])
        hor_c = np.float32([218, 224, 232])
    else:
        zen = np.float32([124, 134, 146]) * storm + np.float32([148, 168, 192]) * (1.0 - storm)
        hor_c = np.float32([168, 176, 185]) * storm + np.float32([198, 208, 220]) * (1.0 - storm)
    sky_target = zen + (hor_c - zen) * grad
    strength = float(np.clip(max(w.cloudiness / 100.0, w.precipitation / 95.0, w.snow / 90.0, w.fog_density / 95.0), 0.0, 0.92))
    alpha = (sky_alpha * strength)[..., None]
    return pixels * (1.0 - alpha) + sky_target * alpha


def _winter_prior(
    pixels: np.ndarray,
    w: Weather,
    disparity: Optional[np.ndarray],
    seg_info: dict,
    sky_alpha: np.ndarray,
    protected_boxes,
) -> np.ndarray:
    """Seed snow accumulation and distant winter haze without obscuring road markings."""
    h, width = pixels.shape[:2]
    amount = float(np.clip(w.snow / 100.0, 0, 1))
    rows = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    distance = 1.0 - disparity if disparity is not None else np.broadcast_to(1.0 - rows, (h, width))

    surface = seg_info.get("snow_surface_mask")
    if surface is None:
        # Only approximate exposed ground where its color indicates vegetation or soil.
        red, green, blue = np.moveaxis(pixels, -1, 0)
        surface = (rows > 0.48) & (green > blue + 9) & (red > blue)

    protected = (seg_info["fg_object_mask"] > 0) | (seg_info["road_mask"] > 0)
    for box in protected_boxes or ():
        region = _box_slices(box, protected.shape)
        if region:
            protected[region] = True

    # A seeded low-frequency coverage map lets the original surface texture show through.
    rng = np.random.default_rng(w.seed + 203)
    noise = rng.random((max(2, h // 28), max(2, width // 28)), dtype=np.float32)
    patches = cv2.resize(noise, (width, h), interpolation=cv2.INTER_LINEAR)
    coverage = np.clip((patches + amount - 0.7) / 0.65, 0.0, 1.0)
    surface = cv2.GaussianBlur(surface.astype(np.float32), (0, 0), 1.5)
    alpha = (0.78 * amount * coverage * surface * (1.0 - sky_alpha) * ~protected)[..., None]

    night = w.target_timeofday == "night"
    snow_color = np.float32([78, 86, 101] if night else [226, 232, 239])
    airlight = np.float32([42, 49, 61] if night else [208, 216, 226])
    grade = 1.0 + amount * np.float32([-0.06, -0.03, 0.05])
    foreground = seg_info["fg_object_mask"] > 0
    out = pixels * (1.0 + (grade - 1.0) * (1.0 - 0.8 * foreground[..., None]))
    out = out * (1.0 - alpha) + snow_color * alpha
    mist = (1.0 - np.exp(-0.65 * amount**2 * np.clip(distance, 0.0, 1.0))) * (1.0 - 0.75 * foreground)
    return out * (1.0 - mist[..., None]) + airlight * mist[..., None]


def _dusk_relight(
    pixels: np.ndarray,
    sky_alpha: np.ndarray,
    disparity: Optional[np.ndarray],
    *,
    cloud: float = 0.0,
) -> np.ndarray:
    """Daytime -> dusk grade on the sky mask.

    Gamma darkening, warm tint that grows with distance (low sun scatters warm light far
    away), cool ambient in the foreground, and a twilight gradient in the sky: warm orange
    at the horizon, violet-blue at the top. Pure colour work: no pixel moves.
    """
    h, w_px = pixels.shape[:2]
    x = np.clip(pixels / 255.0, 1e-4, 1.0)
    x = np.power(x, 1.35) * 0.70

    far = np.zeros((h, w_px), dtype=np.float32)
    if disparity is not None and disparity.shape == (h, w_px):
        far = np.clip((0.45 - disparity) / 0.45, 0.0, 1.0).astype(np.float32)
    warm = np.float32([1.16, 0.95, 0.80])
    cool = np.float32([0.92, 0.95, 1.06])
    tint = cool[None, None, :] * (1.0 - far[..., None]) + warm[None, None, :] * far[..., None]
    x = x * tint

    if sky_alpha is not None and sky_alpha.shape == (h, w_px) and sky_alpha.max() > 0.05:
        rows = np.where(sky_alpha.max(axis=1) > 0.1)[0]
        top, bottom = (int(rows.min()), int(rows.max())) if len(rows) else (0, h // 2)
        span = max(1, bottom - top)
        g = np.clip((np.arange(h, dtype=np.float32) - top) / span, 0.0, 1.0)[:, None, None]  # 0 top, 1 horizon
        horizon = np.float32([0.98, 0.62, 0.36])
        zenith = np.float32([0.30, 0.30, 0.52])
        sky_col = zenith * (1.0 - g) + horizon * g
        # keep some cloud texture from the source sky, flattened by overcast
        lum = (x @ LUMA_WEIGHTS)[..., None]
        sky = sky_col * (0.75 + 0.5 * lum) * (1.0 - 0.35 * cloud) + lum * 0.35 * cloud
        a = np.clip(sky_alpha, 0.0, 1.0)[..., None] * 0.85
        x = x * (1.0 - a) + sky * a

    return np.clip(x * 255.0, 0.0, 255.0)


def _rain_prior(
    pixels: np.ndarray,
    w: Weather,
    seg_info: dict,
    protected_boxes=(),
) -> tuple[np.ndarray, bool]:
    """Rain grade before diffusion.

    A rain prompt alone barely changes the image, because img2img at strength ~0.5 keeps the
    dry, sunny colours of the input. This gives diffusion a rainy start:
    desaturated cool storm grade, darker wet asphalt, and blurred mirror reflections on the road
    (strongest near the horizon, where a wet road reflects at a grazing angle). Reflections are
    kept off vehicles, people and every protected box, so no label region gets new content.
    Returns (pixels, whether the road part was applied).
    """
    h, w_px = pixels.shape[:2]
    amount = float(np.clip(w.precipitation / 100.0, 0.0, 1.0))
    wet = float(np.clip(max(w.wetness, 0.9 * w.precipitation) / 100.0, 0.0, 1.0))

    lum = (pixels @ LUMA_WEIGHTS)[..., None]
    sat = 1.0 - 0.22 * amount
    x = pixels * sat + lum * (1.0 - sat)
    x = x * (1.0 - 0.15 * amount)
    x = x * (1.0 + amount * (np.float32([0.96, 0.99, 1.04]) - 1.0))

    road = seg_info.get("road_mask") if seg_info else None
    if road is None or road.shape != (h, w_px) or float(road.mean()) < 0.02:
        return np.clip(x, 0.0, 255.0), False
    keep_off = seg_info.get("fg_object_mask", np.zeros((h, w_px), np.uint8)).astype(np.uint8).copy()
    for box in protected_boxes or ():
        region = _box_slices(box, keep_off.shape, pad=4)
        if region:
            keep_off[region] = 1
    keep_off = cv2.dilate(keep_off, np.ones((9, 9), np.uint8))
    road_soft = cv2.GaussianBlur(road.astype(np.float32) * (1.0 - keep_off), (0, 0), 4.0)
    road_soft = road_soft * (1.0 - keep_off)  # hard zero inside boxes after the blur

    # wet asphalt is darker
    x = x * (1.0 - 0.25 * wet * road_soft)[..., None]

    # mirror the scene about the top of the road, smeared vertically like a wet surface
    rows = np.where(road.max(axis=1) > 0)[0]
    hz = int(np.percentile(rows, 3)) if rows.size else h // 2
    ys = np.arange(h)
    src = np.clip(2 * hz - ys, 0, h - 1)
    mirror = cv2.blur(x[src], (3, max(9, h // 30)))
    fade = np.clip(1.0 - (ys - hz) / max(1, h - hz), 0.25, 1.0).astype(np.float32)[:, None]
    alpha = (0.32 * wet * road_soft * fade)[..., None]
    x = x * (1.0 - alpha) + mirror * alpha
    return np.clip(x, 0.0, 255.0), True


def _sky_coverage_percent(sky_alpha: np.ndarray) -> float:
    return round(100 * float(np.mean(sky_alpha >= 0.25)), 2)


def precondition_scene(
    img: Image.Image,
    w: Weather,
    *,
    protected_boxes=(),
    sky_region=None,
    disparity: Optional[np.ndarray] = None,
    for_diffusion: bool = True,
    return_masks: bool = False,
):
    w = w.resolved_for(img)
    light_levels = {"daytime": 0.0, "dawn/dusk": -1.5, "night": -3.0}
    target_time = w.target_timeofday
    target_level = light_levels[target_time]
    exposure_ev = target_level - light_levels.get(w.source_timeofday, target_level)
    night_to_day = w.night_to_day
    day_to_night = w.day_to_night
    day_to_dusk = DUSK_PRIOR and target_time == "dawn/dusk" and w.source_timeofday == "daytime"
    heavy_day_weather = (
        not night_to_day
        and not day_to_night
        and target_time == "daytime"
        and (w.cloudiness >= 35 or w.precipitation >= 25 or w.snow >= 25 or w.fog_density >= 35)
    )

    raw_rgb_img = img.convert("RGB")
    halo_mask = np.zeros((img.height, img.width), dtype=np.uint8)
    working_img = raw_rgb_img

    if night_to_day:
        init_seg = _segment_scene_ade20k(raw_rgb_img, daylight_source=False)
        working_img, halo_mask = _suppress_night_point_lamps(
            raw_rgb_img,
            disparity=disparity,
            fg_object_mask=init_seg["fg_object_mask"],
            protected_boxes=protected_boxes,
        )
        # Re-run SegFormer on lamp-free image so rows of overhead lamps don't read as roof arches.
        seg_info = _segment_scene_ade20k(working_img, daylight_source=False)
    else:
        seg_info = _segment_scene_ade20k(raw_rgb_img, daylight_source=(w.source_timeofday == "daytime"))

    cloud = float(np.clip(w.cloudiness, 0, 100) / 100.0)
    sky_status = "not_applicable"
    sky_coverage = 0.0
    sky_alpha = np.zeros((img.height, img.width), dtype=np.float32)

    if night_to_day or day_to_night or heavy_day_weather or day_to_dusk:
        sky_alpha = _sky_mask(
            working_img,
            protected_boxes,
            region=sky_region,
            daylight_source=(w.source_timeofday == "daytime"),
            disparity=disparity,
            seg_info=seg_info,
        )

    relighting = "exposure"
    source_pixels = np.asarray(working_img, dtype=np.float32)
    if night_to_day:
        pixels, exposure_ev = _retinex_night_to_day_tone(working_img, sky_alpha, cloud=cloud)
        relighting = "retinex_daylight"
    elif day_to_night:
        pixels = _physics_day_to_night_relight(
            source_pixels,
            disparity,
            seg_info,
            sky_alpha,
            cloud=cloud,
            protected_boxes=protected_boxes,
        )
        relighting = "physics_night_headlight_taillight"
        exposure_ev = 0.0  # relit by the physics model, not by an exposure change
    elif day_to_dusk:
        pixels = _dusk_relight(source_pixels, sky_alpha, disparity, cloud=cloud)
        relighting = "dusk_twilight_grade"
        exposure_ev = 0.0
    elif exposure_ev < 0:
        darkened = ImageEnhance.Brightness(working_img).enhance(2 ** (exposure_ev / 2.2))
        pixels = np.asarray(darkened, dtype=np.float32)
    else:
        brightened = adjust_exposure(working_img, exposure_ev)
        pixels = np.asarray(brightened, dtype=np.float32)

    if cloud > 0 and not night_to_day and not day_to_night and not day_to_dusk:
        gray = pixels @ LUMA_WEIGHTS
        saturation = 1.0 - 0.30 * cloud
        pixels = (pixels * saturation + gray[..., None] * (1.0 - saturation)) * (1.0 - 0.12 * cloud)

    if night_to_day:
        sky_status = "no_sky"
        if sky_alpha.max() >= 0.15:
            pixels = _grade_daytime_sky_halo_free(pixels, source_pixels, sky_alpha, cloud)
            sky_coverage = _sky_coverage_percent(sky_alpha)
            sky_status = "applied"
    elif day_to_night:
        sky_status = "applied" if sky_alpha.max() >= 0.15 else "no_sky"
        sky_coverage = _sky_coverage_percent(sky_alpha)
    elif heavy_day_weather and sky_alpha.max() >= 0.15:
        pixels = _grade_overcast_weather_sky(pixels, sky_alpha, w)
        sky_coverage = _sky_coverage_percent(sky_alpha)
        sky_status = "weather_overcast_applied"

    if w.winter and not _is_tunnel(seg_info.get("scene")):
        pixels = _winter_prior(pixels, w, disparity, seg_info, sky_alpha, protected_boxes)

    rain_prior = "off"
    if RAIN_PRIOR and for_diffusion and w.precipitation >= 25 and not night_to_day and not _is_tunnel(seg_info.get("scene")):
        pixels, wet_road = _rain_prior(pixels, w, seg_info, protected_boxes)
        rain_prior = "grade+wet_road" if wet_road else "grade"

    rows = np.linspace(0, 1, img.height, dtype=np.float32)[:, None]
    wetness = float(np.clip(w.wetness, 0, 100) / 100.0)
    wet_darkening = wetness > 0 and not for_diffusion  # preview only: diffusion paints wet roads itself
    if wet_darkening:
        foreground = np.clip((rows - 0.45) / 0.55, 0, 1)
        pixels *= (1.0 - 0.22 * wetness * foreground)[..., None]

    out_img = Image.fromarray(np.clip(np.rint(pixels), 0, 255).astype(np.uint8))
    info = {
        "target_timeofday": target_time,
        "source_timeofday": w.source_timeofday,
        "exposure_ev": exposure_ev,
        "sky_status": sky_status,
        "sky_coverage_percent": sky_coverage,
        "relighting": relighting,
        "shadow_cleanup": night_to_day,
        "wet_darkening": wet_darkening,
        "rain_prior": rain_prior,  # "off", "grade" or "grade+wet_road"
    }
    if not return_masks:
        return out_img, info
    return out_img, info, SceneMasks(working_img, halo_mask, sky_alpha, seg_info)


# ---------------------------------------------------------------------------
# 6. Scheduled Triple-ControlNet Img2Img: Canny + Depth (Full) + Tile (Early-Stop)
# ---------------------------------------------------------------------------
BASE_MODEL = "SG161222/Realistic_Vision_V5.1_noVAE"
FALLBACK_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
VAE_MODEL = "stabilityai/sd-vae-ft-mse"
CANNY_CN = "lllyasviel/control_v11p_sd15_canny"
DEPTH_CN = "lllyasviel/control_v11f1p_sd15_depth"
TILE_CN = "lllyasviel/control_v11f1e_sd15_tile"
LCM_LORA_MODEL = "latent-consistency/lcm-lora-sdv1-5"

STRENGTH_RANGE = {"min": 0.32, "max": 0.60}
CANNY_WEIGHT, DEPTH_WEIGHT, TILE_WEIGHT = 0.72, 0.78, 0.30


_sd_pipe = None
_sd_pipe_request = None  # (device, base_model, fast_lcm) as requested; cache key
# What was actually loaded: {"base_model": str, "lcm": bool, "tile": bool}
_sd_pipe_info: dict = {"base_model": None, "lcm": False, "tile": False}


def load_controlnet(device: Optional[str] = None, base_model: str = BASE_MODEL, fast_lcm: bool = False):
    """Load (and cache) the Canny + Depth (+ Tile) ControlNet img2img pipeline.

    Falls back on hub/file errors only: Tile missing -> Canny + Depth, base model missing ->
    FALLBACK_MODEL, LCM-LoRA missing -> DPM++ 2M Karras. What actually loaded is kept in
    _sd_pipe_info and reported in generate()'s meta."""
    global _sd_pipe, _sd_pipe_request, _sd_pipe_info
    import torch
    from diffusers import (
        AutoencoderKL,
        ControlNetModel,
        DPMSolverMultistepScheduler,
        LCMScheduler,
        StableDiffusionControlNetImg2ImgPipeline,
    )

    resolved_device = detect_device(device)
    request = (resolved_device, base_model, bool(fast_lcm))
    if _sd_pipe is not None and _sd_pipe_request == request:
        return _sd_pipe

    if _sd_pipe is not None:
        _sd_pipe = None
        _clear_device_cache(resolved_device)

    dtype = torch.float32 if resolved_device == "cpu" else torch.float16

    def _load_compact(cls, repo_id, **kwargs):
        kwargs.setdefault("low_cpu_mem_usage", True)
        return cls.from_pretrained(repo_id, **kwargs)

    canny_cn = _load_compact(ControlNetModel, CANNY_CN, torch_dtype=dtype)
    depth_cn = _load_compact(ControlNetModel, DEPTH_CN, torch_dtype=dtype)
    has_tile = False
    try:
        tile_cn = _load_compact(ControlNetModel, TILE_CN, torch_dtype=dtype)
        controlnets = [canny_cn, depth_cn, tile_cn]
        has_tile = True
    except _LOAD_FALLBACK_ERRORS as e:
        print(f"[weather_gen] could not load the Tile ControlNet ({type(e).__name__}: {e}); using Canny + Depth only")
        controlnets = [canny_cn, depth_cn]

    vae = _load_compact(AutoencoderKL, VAE_MODEL, torch_dtype=dtype)

    pipe, loaded_model = _load_with_fallback(
        lambda model: _load_compact(
            StableDiffusionControlNetImg2ImgPipeline,
            model,
            controlnet=controlnets,
            vae=vae,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        ),
        base_model,
        FALLBACK_MODEL,
    )

    lcm_active = bool(fast_lcm)
    if lcm_active:
        try:
            pipe.load_lora_weights(LCM_LORA_MODEL)
            pipe.fuse_lora()
            pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        except (*_LOAD_FALLBACK_ERRORS, ImportError) as e:
            print(f"[weather_gen] could not load the LCM-LoRA ({type(e).__name__}: {e}); using DPM++ 2M Karras")
            # load_lora_weights may have succeeded before fuse_lora failed: take the LoRA out again
            if hasattr(pipe, "unfuse_lora"):
                pipe.unfuse_lora()
            if hasattr(pipe, "unload_lora_weights"):
                pipe.unload_lora_weights()
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True
            )
            lcm_active = False
    else:
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True
        )

    pipe = pipe.to(resolved_device)

    low_mem_device = False
    if resolved_device == "mps":
        pipe.vae = pipe.vae.to(dtype=torch.float32)
        pipe.vae.config.force_upcast = True
        pipe.enable_attention_slicing()
        low_mem_device = True
    elif resolved_device == "cpu":
        pipe.enable_attention_slicing()
        low_mem_device = True
    elif resolved_device.startswith("cuda") and torch.cuda.is_available():
        if _vram_gb(resolved_device) < 9.5:
            pipe.enable_attention_slicing()
            low_mem_device = True

    if hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    if low_mem_device and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    _sd_pipe = pipe
    _sd_pipe_request = request
    _sd_pipe_info = {"base_model": loaded_model, "lcm": lcm_active, "tile": has_tile}
    return pipe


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
        work_img, local_halo = _suppress_night_point_lamps(img, protected_boxes=())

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
            region = _box_slices(box, edges.shape, scale=(sx, sy))
            if region:
                edges[region] = np.maximum(edges[region], detail_edges[region])

    return Image.fromarray(np.stack([edges] * 3, axis=-1))


def depth_map(disparity: np.ndarray, size: tuple[int, int]) -> Image.Image:
    d = cv2.resize(np.clip(disparity * 255.0, 0, 255).astype(np.uint8), size, interpolation=cv2.INTER_AREA)
    return Image.fromarray(np.stack([d] * 3, axis=-1))


def restore_visible_object_details(
    diffused_img: Image.Image,
    raw_img: Image.Image,
    preconditioned_img: Image.Image,
    w: Weather,
    *,
    disparity: np.ndarray,
    masks: Optional[SceneMasks] = None,
) -> Image.Image:
    """Native-resolution detail restore that does not copy the grain of lifted night shadows.

    - For Night->Day: ONLY locks bright high-SNR raw markings (white lane stripes, 'ONLY' road paint,
      crisp lit tower/sign edges where raw_luma >= 85) and applies a clean photographic luminance
      unsharp mask so Realistic Vision V5.1's clean daytime surfaces stay sharp and low-grain.
    - For Daytime source: preserves fine daytime micro-details gently across visible objects.
    """
    masks = masks or SceneMasks()
    sky_alpha, halo_mask = masks.sky_alpha, masks.halo_mask
    target_size = raw_img.size
    diff_rgb = np.asarray(diffused_img.resize(target_size, Image.Resampling.LANCZOS).convert("RGB"), dtype=np.uint8)
    raw_u8 = np.asarray(raw_img.convert("RGB"), dtype=np.uint8)
    raw_arr = raw_u8.astype(np.float32)
    h, w_px = raw_arr.shape[:2]

    raw_luma = raw_arr @ LUMA_WEIGHTS
    lab_diff = cv2.cvtColor(diff_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    diff_l = lab_diff[..., 0]

    sigma_hf = max(1.3, min(w_px, h) / 450.0)
    diff_low = cv2.GaussianBlur(diff_l, (0, 0), sigma_hf)
    diff_hf = diff_l - diff_low
    # high-frequency detail of the source luminance; each branch clips it to its own range
    raw_l = cv2.cvtColor(raw_u8, cv2.COLOR_RGB2LAB).astype(np.float32)[..., 0]
    raw_hf_full = raw_l - cv2.GaussianBlur(raw_l, (0, 0), sigma_hf)

    if w.source_timeofday == "night":
        # Strictly high-SNR crisp features ONLY (lane paint, bright white tower rim, sign text)
        local_med = cv2.GaussianBlur(raw_luma, (0, 0), 7.0)
        high_snr = np.clip((raw_luma - 82.0) / 45.0, 0.0, 1.0) * np.clip((np.abs(raw_luma - local_med) - 10.0) / 25.0, 0.0, 1.0)
        if halo_mask is not None and halo_mask.shape == (h, w_px):
            halo_soft = cv2.GaussianBlur((halo_mask > 0).astype(np.float32), (0, 0), 5.0)
            high_snr *= np.clip(1.0 - halo_soft * 1.5, 0.0, 1.0)
        if sky_alpha is not None and sky_alpha.shape == (h, w_px):
            high_snr *= np.clip(1.0 - sky_alpha * 1.4, 0.0, 1.0)

        raw_hf = np.clip(raw_hf_full, -18.0, 18.0)
        hf_blend = np.clip(high_snr * 0.38, 0.0, 0.38)
        fused_hf = diff_hf * (1.0 - hf_blend) + raw_hf * hf_blend
    elif w.target_timeofday == "night":
        # Day->Night: Lock original object colors (A, B in LAB) and edges while keeping the generated night lighting and lamp glow.
        pre_u8 = np.asarray(preconditioned_img.resize(target_size, Image.Resampling.LANCZOS).convert("RGB"), dtype=np.uint8)
        lab_pre = cv2.cvtColor(pre_u8, cv2.COLOR_RGB2LAB).astype(np.float32)

        lit_night = np.clip((diff_l - 20.0) / 42.0, 0.0, 1.0)
        # Do NOT overwrite glowing red taillights or warm streetlamp halos synthesized by AI
        red_glow = np.clip((diff_rgb[..., 0].astype(np.float32) - diff_rgb[..., 1].astype(np.float32) - 42.0) / 45.0, 0.0, 1.0)
        sky_keep = np.clip(sky_alpha * 1.4, 0.0, 1.0) if (sky_alpha is not None and sky_alpha.shape == (h, w_px)) else 0.0

        # Restore 78% of true preconditioned object chrominance (yellow lane lines, silver/white cars, green railings)
        color_lock = np.clip(lit_night * (1.0 - red_glow) * (1.0 - sky_keep) * 0.78, 0.0, 0.78)
        lab_diff[..., 1] = lab_diff[..., 1] * (1.0 - color_lock) + lab_pre[..., 1] * color_lock
        lab_diff[..., 2] = lab_diff[..., 2] * (1.0 - color_lock) + lab_pre[..., 2] * color_lock

        raw_hf = np.clip(raw_hf_full, -15.0, 15.0)
        hf_blend = np.clip(lit_night * (1.0 - red_glow) * (1.0 - sky_keep) * 0.32, 0.0, 0.32)
        fused_hf = diff_hf * (1.0 - hf_blend) + raw_hf * hf_blend
    else:
        # Clean daytime weather transition: transfer crisp micro-detail gently outside sky
        vis_conf = np.clip((raw_luma - 28.0) / 35.0, 0.0, 1.0)
        if sky_alpha is not None and sky_alpha.shape == (h, w_px):
            vis_conf *= np.clip(1.0 - sky_alpha * 1.3, 0.0, 1.0)
        raw_hf = np.clip(raw_hf_full, -16.0, 16.0)
        hf_blend = np.clip(vis_conf * 0.28, 0.0, 0.28)
        fused_hf = diff_hf * (1.0 - hf_blend) + raw_hf * hf_blend

    # Clean photographic unsharp polish on Diffusion luminance (gentle in dark night regions & dense fog)
    distance = 1.0 - disparity
    fog_atten = np.exp(-1.5 * (w.fog_density / 100.0) * np.clip(distance, 0.0, 1.0))
    if w.target_timeofday == "night" and w.source_timeofday != "night":
        fog_atten *= np.clip((diff_l - 18.0) / 45.0, 0.15, 1.0)
    edge_gate = np.clip((np.abs(fused_hf) - 1.5) / 5.0, 0.0, 1.0)
    sharpen_gain = 1.0 + 0.28 * edge_gate * fog_atten

    lab_diff[..., 0] = np.clip(diff_low + fused_hf * sharpen_gain, 0.0, 255.0)
    return Image.fromarray(cv2.cvtColor(lab_diff.astype(np.uint8), cv2.COLOR_LAB2RGB))


def _fit_tokens(tokenizer, text: str, max_len: int = PROMPT_MAX_TOKENS) -> tuple[str, list[str]]:
    """CLIP silently truncates past 77 tokens. Drop whole comma phrases from the end instead,
    print them, and return them so meta records what the model never saw."""
    parts = [p.strip() for p in text.split(",") if p.strip()]
    dropped: list[str] = []
    if tokenizer is None:
        return text, dropped
    while len(parts) > 1 and len(tokenizer(", ".join(parts)).input_ids) > max_len:
        dropped.insert(0, parts.pop())
    if dropped:
        print(f"[weather_gen] prompt over {max_len} tokens, dropped: {', '.join(dropped)}")
    return ", ".join(parts), dropped


def _box_xyxy(box):
    b = _box_dict(box)
    return (b["x1"], b["y1"], b["x2"], b["y2"]) if b else None


def box_pin_mask(boxes, orig_size, latent_size, *, scale: float = 1.0, pad_px: float = 6.0) -> np.ndarray:
    """Pin-time map at latent resolution: value = fraction of the run steps a latent cell is
    reset to the (noised) input. Small boxes are pinned longer than large ones. Built at latent
    resolution with outward rounding, so a 10 px traffic light still covers a whole latent cell."""
    W, H = orig_size
    lw, lh = latent_size
    sx, sy = lw / W, lh / H
    m = np.zeros((lh, lw), dtype=np.float32)
    for box in boxes or ():
        xyxy = _box_xyxy(box)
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


def _work_size(img_size: tuple[int, int], device: str, lcm: bool) -> tuple[int, int]:
    """Diffusion working resolution: 768 px long side for LCM, else by device memory."""
    max_side = 768 if lcm else select_optimal_max_side(device)
    return compute_work_size(img_size, max_side=max_side)


def _uses_sky_edge_mask(w: Weather) -> bool:
    """Edges inside the sky are faded for night <-> day and snow (sky gets repainted)."""
    return bool(w.night_to_day or w.day_to_night or w.snow > 0)


def _control_maps(
    img: Image.Image,
    w: Weather,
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
    raw_canny_src = _prepare_depth_input(canny_source, source_timeofday=w.source_timeofday)
    c_map = canny_map(
        raw_canny_src.resize(work_size, Image.Resampling.LANCZOS),
        adaptive=True,
        suppress_glare=bool(w.night_to_day and masks.clean_source is None),
        protected_boxes=protected_boxes,
        orig_size=img.size,
        halo_mask=masks.halo_mask,
        sky_alpha=masks.sky_alpha if _uses_sky_edge_mask(w) else None,
        edge_weight=edge_weight,
    )
    return c_map, depth_map(disparity, work_size)


def _ramp_disparity(size: tuple[int, int]) -> np.ndarray:
    """Depth stand-in when torch is not installed: far at the top, near at the bottom.
    Only used by the physics-only preview (use_diffusion=False)."""
    width, height = size
    return np.tile(np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None], (1, width))


@dataclass
class PhysicsScales:
    """Strength of the post-diffusion physics layer (1.0 = the plain physics model)."""

    fog: float = 1.0
    precip: float = 1.0
    snow: float = 1.0

    @classmethod
    def after_diffusion(cls, fog=None, precip=None, snow=None) -> "PhysicsScales":
        """Module defaults for the physics after diffusion, each overridable (None = default)."""
        return cls(
            fog=FOG_EFFECT_SCALE if fog is None else float(fog),
            precip=PRECIP_EFFECT_SCALE if precip is None else float(precip),
            snow=SNOW_EFFECT_SCALE if snow is None else float(snow),
        )


def diffuse(
    img: Image.Image,
    w: Weather,
    disparity: np.ndarray,
    *,
    steps: Optional[int] = None,
    strength_override: Optional[float] = None,
    device: Optional[str] = None,
    fast_lcm: bool = False,
    preconditioned_img: Optional[Image.Image] = None,
    protected_boxes=(),
    masks: Optional[SceneMasks] = None,
    scene: Optional[str] = None,
    box_pin: bool = True,
) -> tuple[Image.Image, DiffusionRun]:
    """Run the ControlNet img2img pass. Returns (image at img.size, DiffusionRun): what
    actually ran: strength, scales, control maps, fitted prompts, dropped phrases, pinned
    latent cells, work size and the loaded model/LCM/Tile state."""
    w = w.resolved_for(img)
    masks = masks or SceneMasks()
    resolved_device = detect_device(device)
    pipe = load_controlnet(device=resolved_device, fast_lcm=fast_lcm)
    loaded = dict(_sd_pipe_info)
    active_lcm = loaded["lcm"]

    use_precond = preconditioned_img is not None
    prompt, negative, strength, control_scale = build_prompt(w, preconditioned=use_precond, scene=scene)
    if strength_override is not None:
        strength = float(strength_override)
    elif not (w.night_to_day or w.day_to_night):
        strength = float(np.clip(strength, STRENGTH_RANGE["min"], STRENGTH_RANGE["max"]))
    tokenizer = getattr(pipe, "tokenizer", None)
    prompt, dropped_prompt = _fit_tokens(tokenizer, prompt)
    negative, dropped_negative = _fit_tokens(tokenizer, negative)

    work_size = _work_size(img.size, resolved_device, active_lcm)
    init_source = preconditioned_img if preconditioned_img is not None else img
    work_init = init_source.resize(work_size, Image.Resampling.LANCZOS)

    edge_weight = None
    if w.day_to_night and use_precond:
        # Soften daytime shadows in dark surroundings before restoring edges in BDD boxes.
        init_gray = np.asarray(work_init.convert("L"), dtype=np.float32)
        ambient = cv2.GaussianBlur(init_gray, (0, 0), 7.0)
        edge_weight = 0.35 + 0.65 * np.clip((ambient - 10.0) / 16.0, 0.0, 1.0)
    c_map, d_map = _control_maps(
        img,
        w,
        disparity,
        work_size,
        masks=masks,
        protected_boxes=protected_boxes,
        edge_weight=edge_weight,
    )

    canny_scale = CANNY_WEIGHT * control_scale
    depth_scale = DEPTH_WEIGHT * control_scale
    tile_scale = TILE_WEIGHT * control_scale

    if w.night_to_day:
        tile_end = 0.42
    elif w.day_to_night:
        canny_scale = 0.68 * control_scale
        depth_scale = 0.76 * control_scale
        tile_scale = (0.48 if use_precond else 0.32) * control_scale
        tile_end = 0.58 if use_precond else 0.40
    else:
        wx_intensity = max(w.precipitation / 100.0, w.snow / 90.0, w.fog_density / 100.0, w.cloudiness / 130.0)
        tile_scale = float(np.clip(0.54 - 0.18 * wx_intensity, 0.34, 0.54)) * control_scale
        tile_end = float(np.clip(0.72 - 0.24 * wx_intensity, 0.45, 0.72))

    if loaded["tile"]:
        controls = [c_map, d_map, work_init]
        scales = [round(float(canny_scale), 3), round(float(depth_scale), 3), round(float(tile_scale), 3)]
        guidance_starts = [0.0, 0.0, 0.0]
        guidance_ends = [0.92, 0.96, round(float(tile_end), 2)]
    else:
        controls = [c_map, d_map]
        scales = [round(float(canny_scale * 1.05), 3), round(float(depth_scale * 1.05), 3)]
        guidance_starts = [0.0, 0.0]
        guidance_ends = [0.92, 0.96]

    num_steps = steps if steps is not None else (6 if active_lcm else 30)
    effective_steps = max(num_steps, ceil(5.0 / max(strength, 0.1)))
    guidance = 1.8 if active_lcm else 6.5

    extra = {}
    pin_cells = 0
    pin_scale = BOX_PIN_NIGHT_SOURCE if w.source_timeofday == "night" else 1.0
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
        generator=_make_generator(resolved_device, w.seed),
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
        tile=loaded["tile"],
        base_model=loaded["base_model"],
    )
    return out.resize(img.size, Image.Resampling.LANCZOS), run


# ---------------------------------------------------------------------------
# 7. Full Hybrid Pipeline
# ---------------------------------------------------------------------------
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
):
    """Turn img into the weather w describes, keeping its geometry so the original boxes stay valid.

    Returns (image, meta), or (image, meta, intermediates) with return_intermediates=True.
    use_diffusion=False runs the CPU physics-only preview; without torch installed it uses a
    ramp instead of the depth model (meta "depth_source"). protected_boxes: GT boxes
    (x1, y1, x2, y2 or BDD label dicts), pinned during denoising when box_pin=True.
    The *_effect_scale arguments override the post-diffusion physics strength (None = module
    defaults). The dusk and rain priors are module flags (DUSK_PRIOR, RAIN_PRIOR)."""
    img = img.convert("RGB")
    w = w.resolved_for(img)
    resolved_device = detect_device(device)

    depth_error = None
    try:
        disparity = estimate_disparity(img, device=resolved_device, source_timeofday=w.source_timeofday)
        depth_source = _depth_model_name or "depth_model"
    except ImportError as e:
        if use_diffusion:
            raise RuntimeError(
                f"diffusion needs torch, transformers and diffusers ({e}); "
                "install requirements-gpu.txt or call generate(..., use_diffusion=False)"
            ) from e
        disparity, depth_source, depth_error = _ramp_disparity(img.size), "ramp", f"ImportError: {e}"
    except OSError as e:  # depth model not downloadable (offline host)
        if use_diffusion:
            raise
        print(f"[weather_gen] depth model unavailable ({e}); the preview uses a depth ramp")
        disparity, depth_source, depth_error = _ramp_disparity(img.size), "ramp", f"OSError: {e}"
    distance = 1.0 - disparity

    if use_diffusion and resolved_device == "mps":
        _release_depth_pipe(resolved_device)

    pre_img, pre_info, masks = None, {}, SceneMasks(clean_source=img)
    if precondition or not use_diffusion:
        pre_img, pre_info, masks = precondition_scene(
            img,
            w,
            protected_boxes=protected_boxes,
            sky_region=sky_region,
            disparity=disparity,
            for_diffusion=use_diffusion,
            return_masks=True,
        )

    seg_info = masks.seg_info or {}
    scene = seg_info.get("scene")
    prompt_scene = scene if (w.day_to_night or w.winter) else None

    if use_diffusion:
        diffused_img, run = diffuse(
            img,
            w,
            disparity,
            steps=steps,
            strength_override=strength_override,
            device=resolved_device,
            fast_lcm=fast_lcm,
            preconditioned_img=pre_img,
            protected_boxes=protected_boxes,
            masks=masks,
            scene=prompt_scene,
            box_pin=box_pin,
        )
        c_map, d_map = run.c_map, run.d_map
        base = restore_visible_object_details(
            diffused_img,
            img,
            pre_img if pre_img is not None else masks.clean_source,
            w,
            disparity=disparity,
            masks=masks,
        )
        # label-safe physics after diffusion: it cannot move objects
        physics = PhysicsScales.after_diffusion(fog_effect_scale, precip_effect_scale, snow_effect_scale)
    else:
        base = pre_img if pre_img is not None else img
        # The preview never runs the model: report the prompt it would use, but no strength.
        prompt, negative, _, _ = build_prompt(w, preconditioned=pre_img is not None, scene=prompt_scene)
        run = DiffusionRun.preview(prompt, negative, _work_size(img.size, resolved_device, False))
        c_map, d_map = _control_maps(
            img,
            w,
            disparity,
            run.work_size,
            masks=masks,
            protected_boxes=protected_boxes,
        )
        physics = PhysicsScales()  # preview: the plain physics model

    target_time = w.target_timeofday
    arr = np.array(base)
    sun_strength = None  # preview only: diffusion relights the scene itself
    if not use_diffusion:
        # worked out once: the same value is applied and reported in meta
        sun_strength = sun_shading_strength(
            w.sun_altitude_angle,
            PREVIEW_SUN_SHADING,
            cloudiness=w.cloudiness,
            fog_density=w.fog_density,
            precipitation=w.precipitation,
        )
        arr = apply_sun_shading(arr, distance, w.sun_altitude_angle, w.sun_azimuth_angle, strength=sun_strength)
    arr = apply_rain(arr, w.precipitation, seed=w.seed, distance=distance, effect_scale=physics.precip)
    snow_skipped = w.snow > 0 and not w.night_to_day and _is_tunnel(scene)
    if not snow_skipped:
        arr = apply_snow(
            arr, w.snow, distance=distance, seed=w.seed, night=(target_time == "night"),
            effect_scale=physics.snow, ground_frost=w.night_to_day,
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
        "scene": scene,  # SegFormer scene class; "tunnel" turns off snow cover, flakes and the rain prior
        "snow_skipped": "tunnel" if snow_skipped else None,
        # True / False (priors ran without SegFormer); None when no prior ran (precondition=False)
        "segmentation": seg_info.get("available"),
        "segmentation_error": seg_info.get("error"),
        # pin times actually used (night sources are scaled by BOX_PIN_NIGHT_SOURCE)
        "box_pin_small": round(BOX_PIN_SMALL * run.pin_scale, 3) if run.pin_cells else None,
        "box_pin_large": round(BOX_PIN_LARGE * run.pin_scale, 3) if run.pin_cells else None,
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


# ---------------------------------------------------------------------------
# 8. Strength sweep
# ---------------------------------------------------------------------------
def strength_sweep(img: Image.Image, w: Weather, strengths=(0.36, 0.44, 0.52, 0.60), **kwargs):
    """Run generate() once per strength (defaults span STRENGTH_RANGE) for kept-rate vs strength."""
    return [(s, *generate(img, w, strength_override=s, **kwargs)) for s in strengths]
