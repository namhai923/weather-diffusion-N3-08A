"""
weather_gen.py - Photorealistic Day/Night & Multi-Weather Diffusion Generator (BDD100K)

Architecture (v3 Halo-Free & Crisp Photorealism):
    1. Auto/Explicit Time-of-Day & Weather Parameterization (CARLA-compatible + Snow)
    2. Morphological Top-Hat Night Lamp Turn-Off + Halo-Free Color-Decontaminated Sky Matting + Retinex Relighting
    3. Float32 High-Precision Depth Estimation (Depth Anything V2 Base/Small `predicted_depth`) + Halo-Free Adaptive Canny
    4. Scheduled Triple-ControlNet Img2Img at 1024x576 (Canny + Depth full-schedule, Tile early-stop @ 42%, DPM++ 2M Karras)
    5. High-SNR Crisp Marking Preservation & Luminance Unsharp Polish + 2.5D Physical Weather Effects

Supports CUDA (Google Colab T4 / Kaggle T4 x2 / P100), Apple Silicon MPS, and CPU.
"""

from dataclasses import dataclass, asdict
from functools import lru_cache
import gc
from hashlib import sha256
from http.client import HTTPException
import json
from math import ceil, floor
from pathlib import Path
from typing import Optional
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image, ImageEnhance


DEFAULT_EXPOSURE_EV = 3.0
MAX_EXPOSURE_EV = 6.0

CACHE_DIR = Path.home() / ".cache" / "weather_diffusion"

TIME_LABELS = {
    "daytime": "Ban ngày",
    "dawn/dusk": "Chạng vạng",
    "night": "Ban đêm",
}
TARGET_ALTITUDES = {
    "daytime": 45.0,
    "golden_hour": 8.0,
    "dawn/dusk": -5.0,
    "night": -25.0,
}

# (Vietnamese label, (cloudiness, precipitation, fog_density, wetness, snow))
WEATHER_PRESETS = {
    "clear": ("Trời quang", (0, 0, 0, 0, 0)),
    "partly_cloudy": ("Ít mây", (35, 0, 0, 0, 0)),
    "overcast": ("Nhiều mây / Âm u", (85, 0, 10, 10, 0)),
    "drizzle": ("Mưa nhỏ / Đường ướt", (70, 30, 15, 60, 0)),
    "heavy_rain": ("Mưa lớn", (90, 85, 22, 90, 0)),
    "storm": ("Mưa bão + Sương mù", (100, 95, 32, 100, 0)),
    "foggy": ("Sương mù dày", (75, 0, 80, 25, 0)),
    "snowy": ("Tuyết rơi", (85, 0, 30, 45, 80)),
}
WEATHER_FIELDS = ("cloudiness", "precipitation", "fog_density", "wetness", "snow")

# ADE20K 0-based class indices from SegFormer-B0
_ADE_NON_SKY_OBSTACLES = (
    1, 4, 9, 12, 17, 20, 25, 32, 43, 48, 52, 53, 61, 66, 72,
    80, 83, 84, 87, 93, 102, 116, 127, 136,
)
# Exclude streetlight (87) and pole (93) so overhead streetlamps can be turned off cleanly in night->day!
_ADE_FOREGROUND_OBJECTS = (12, 20, 43, 80, 83, 102, 116, 127, 136)


# ---------------------------------------------------------------------------
# 0. Device detection, Resolution selection & Exposure helpers
# ---------------------------------------------------------------------------
def detect_device(preferred: Optional[str] = None) -> str:
    """Return best available torch device ('cuda', 'mps', or 'cpu')."""
    import torch

    if preferred and preferred not in ("auto", ""):
        req = preferred.lower()
        if req.startswith("cuda") and torch.cuda.is_available():
            return preferred
        if req == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if req == "cpu":
            return "cpu"
        print(f"[weather_gen] Thiết bị '{preferred}' không khả dụng, tự động chuyển sang thiết bị phù hợp.")

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _clear_Accelerator_cache(device: str):
    import torch

    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def _make_generator(device: str, seed: int):
    import torch

    gen_device = "cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    return torch.Generator(device=gen_device).manual_seed(int(seed))


def select_optimal_max_side(device: str) -> int:
    """Use 1024px wide processing (1024x576) on >=10GB CUDA GPUs (Colab T4 / Kaggle P100) for crisp details."""
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        try:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if vram_gb >= 10.0:
                return 1024
        except Exception:
            return 1024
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
    luma = arr @ np.float32([0.2126, 0.7152, 0.0722])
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
    source_timeofday: Optional[str] = None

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
        source_time: Optional[str] = None,
        seed: int = 42,
        sun_azimuth_angle: float = 0,
    ) -> "Weather":
        if preset not in WEATHER_PRESETS:
            raise ValueError(f"Preset '{preset}' không hợp lệ. Chọn một trong: {list(WEATHER_PRESETS)}")
        if target_time not in TARGET_ALTITUDES:
            raise ValueError(f"target_time '{target_time}' không hợp lệ. Chọn: {list(TARGET_ALTITUDES)}")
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
    winter = w.snow > 0 and not w.night_to_day
    upgraded = w.day_to_night or winter
    parts = ["realistic dashcam photo"] if upgraded else [
        "RAW dashcam DSLR photograph of a real driving road scene, ultra-sharp focus, "
        "high-resolution natural textures, clean crisp asphalt, authentic camera sensor realism"
    ]
    # Scene structure lock (from bdd_augment). Night->Day prompt kept unchanged.
    use_scene = scene in SCENE_ANCHORS and not w.night_to_day
    if use_scene and not upgraded:
        parts.append(
            f"{SCENE_ANCHORS[scene]}, preserve camera viewpoint, road geometry, lane layout "
            "and original object colors"
        )

    a = w.sun_altitude_angle
    if a < -10:
        if w.day_to_night:
            parts.append(
                "deep night, dark blue-black sky, warm streetlights, red taillights, reflective lane markings"
            )
        else:
            parts.append("at night, dark night sky, street lights on, car headlights and tail lights glowing")
    elif a < 0:
        parts.append("at dusk, natural twilight sky, soft ambient evening light, car headlights on")
    elif a < 15:
        parts.append("golden hour sunlight, low warm sun, soft natural shadows, crisp daylight")
    elif w.night_to_day:
        parts.append(
            "bright sunny daytime, natural outdoor sunlight evenly illuminating the entire road, "
            "vehicles, structures and roadside foliage, street lights turned off, crisp daylight colors"
        )
    else:
        parts.append("natural bright daytime lighting, clear road visibility, realistic colors")

    if winter:
        if scene == "tunnel":
            parts.append("road tunnel, wet asphalt near the entrance, snow outside")
        else:
            surface = "highway shoulders" if scene == "highway" else "sidewalks and roadside"
            parts.append(_tier(w.snow, [
                (0, f"light snowfall, dusting on {surface}"),
                (50, f"falling snow, snow-covered {surface}, slushy road"),
                (75, f"dense snowfall, thick snow on {surface}, slushy tire tracks"),
            ]))
    if upgraded:
        if use_scene:
            parts.append(scene)
        parts.append("same vehicles, lane layout and camera viewpoint")

    if a >= 0 and w.cloudiness < 20 and w.fog_density < 25 and w.precipitation < 10 and w.snow < 20:
        parts.append("clean bright blue daytime sky with subtle natural wisps of white clouds")
    else:
        parts.append(_tier(w.cloudiness, [
            (20, "partly cloudy sky"),
            (50, "cloudy overcast sky"),
            (80, "heavy overcast grey sky"),
        ]))

    parts.append(_tier(w.precipitation, [
        (10, "light drizzle"),
        (40, "rainy weather, falling rain"),
        (75, "heavy rain downpour, wet road mist"),
    ]))

    parts.append(_tier(w.fog_density, [
        (15, "subtle atmospheric haze in the far distance"),
        (45, "foggy weather, misty road visibility"),
        (75, "dense thick fog, heavy atmospheric mist, low visibility"),
    ]))

    if use_scene and scene == "highway":
        snow_tiers = [
            (20, "light snowfall, lightly dusted highway shoulders"),
            (50, "falling snow, snow along highway shoulders, slushy highway lanes"),
            (75, "heavy blizzard snowfall, thick snow on highway shoulders and guardrails, slushy lanes"),
        ]
    else:
        snow_tiers = [
            (20, "light snowfall, sparse falling snowflakes, lightly dusted snow on sidewalks and roadside"),
            (50, "falling snow, snow-covered sidewalks and roadside, slushy wet road"),
            (75, "heavy blizzard snowfall, thick snow-covered roadside, trees and rooftops, slushy wet road"),
        ]
    if not winter:
        parts.append(_tier(w.snow, snow_tiers))

    effective_wetness = max(w.wetness, w.precipitation * 0.9, w.snow * 0.4)
    parts.append(_tier(effective_wetness, [
        (20, "damp asphalt road"),
        (50, "wet asphalt road surface with realistic reflections"),
        (80, "soaked wet road, water puddles, realistic tire reflections"),
    ]))

    prompt = ", ".join(p for p in parts if p)
    negative_parts = [
        "cartoon, anime, cgi, 3d render, illustration, painting, oil painting, plastic texture, "
        "blurry, muddy, grainy noise, jpeg macroblocks, dark halo around buildings, black outline, "
        "dirty smudges in sky, zebra stripes, banding, hallucinated skyscrapers, deformed cars, "
        "text, watermark"
    ]
    if a >= 0:
        negative_parts.append(
            "nighttime, dark night road, pitch black shadows, glowing orange street lights, "
            "illuminated street lamps, car headlight beams on road, night glare, lens flare, dusk"
        )
    elif a < -10:
        negative_parts.append(
            "bright daylight, sunny blue sky, harsh noon sunlight, daytime shadows, overexposed white sky, "
            "flat grey ambient lighting, 3d simulation, video game, carla simulator, matte grey surfaces, "
            "unlit dead taillights, green sky halo"
        )
    if use_scene:
        negative_parts.append(
            "moved vehicles, added cars, removed cars, changed buildings, altered road geometry, "
            + SCENE_NEGATIVES[scene]
        )
    if w.precipitation >= 40:
        negative_parts.append("dry road, dry asphalt")
    if w.snow >= 30:
        negative_parts.append("dry road, green leaves, summer")
    if w.fog_density >= 45:
        negative_parts.append("clear visibility, sharp distant horizon")

    if upgraded:
        negative_parts.insert(0, "changed vehicles, warped lane markings, shifted camera, illustration")
    if w.day_to_night:
        negative_parts.insert(0, "daylight, bright sky, hard sun shadows, gray daylight, oversized light halos")
    if winter and scene != "tunnel":
        negative_parts.insert(0, "summer greenery, oversized snowflakes, featureless white road")
    negative = ", ".join(negative_parts)

    weather_change = max(
        w.precipitation / 100.0,
        w.fog_density / 110.0,
        w.snow / 90.0,
        w.wetness / 130.0,
        w.cloudiness / 180.0,
    )
    # Enough strength (0.55) for Realistic Vision V5.1 to synthesize crisp daytime surfaces
    # while Canny + Depth + Early-Stop Tile keep 100% of visible objects in place!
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
# 3. Float32 Depth Estimation (Depth Anything V2 Base on GPU / Small fallback)
# ---------------------------------------------------------------------------
DEPTH_MODEL_GPU = "depth-anything/Depth-Anything-V2-Base-hf"
DEPTH_MODEL_FALLBACK = "depth-anything/Depth-Anything-V2-Small-hf"

_depth_pipe = None
_depth_pipe_device = None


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
    """Smooth 32-bit relative inverse depth in 0..1 (1 = closest, 0 = farthest sky/horizon)."""
    global _depth_pipe, _depth_pipe_device
    import torch
    from transformers import pipeline

    resolved_device = detect_device(device if isinstance(device, str) else None)
    if isinstance(device, int):
        pipe_device = device if (device >= 0 and torch.cuda.is_available()) else -1
    elif resolved_device.startswith("cuda"):
        pipe_device = 1 if (resolved_device == "cuda" and torch.cuda.device_count() >= 2) else 0
    elif resolved_device == "mps":
        pipe_device = "mps"
    else:
        pipe_device = -1

    if _depth_pipe is None or _depth_pipe_device != pipe_device:
        preferred_model = DEPTH_MODEL_GPU if (isinstance(pipe_device, int) and pipe_device >= 0) else DEPTH_MODEL_FALLBACK
        dtype = torch.float16 if (isinstance(pipe_device, int) and pipe_device >= 0) else torch.float32
        try:
            _depth_pipe = pipeline(
                "depth-estimation",
                model=preferred_model,
                device=pipe_device,
                dtype=dtype,
            )
        except Exception:
            _depth_pipe = pipeline(
                "depth-estimation",
                model=DEPTH_MODEL_FALLBACK,
                device=pipe_device,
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
    legacy: bool = False,
) -> np.ndarray:
    """Composite distant and near snowfall over the winter lighting and surface prior."""
    if snow <= 0 or effect_scale <= 0:
        return img
    rng = np.random.default_rng(seed + 101)
    h, w = img.shape[:2]
    s = np.clip(snow, 0, 100) / 100.0
    out = img.astype(np.float32)
    dist = distance if distance is not None and distance.shape == (h, w) else None

    if legacy and dist is not None:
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
        if not legacy and dist is not None:
            if index == 0:
                layer *= 0.20 + 0.80 * dist
            elif index == 2:
                layer *= 0.70 + 0.30 * (1.0 - dist)
        alpha = np.clip(layer[..., None] * gain, 0, 0.72)
        out = out * (1.0 - alpha) + flake_tint * alpha

    return np.clip(out, 0, 255).astype(np.uint8)


def apply_sun_shading(
    img: np.ndarray,
    distance: np.ndarray,
    altitude: float,
    azimuth: float,
    strength: float = 0.20,
    *,
    cloudiness: float = 0.0,
    fog_density: float = 0.0,
    precipitation: float = 0.0,
) -> np.ndarray:
    """Depth-normal Lambertian relighting for non-diffusion mode, strictly masked out on sky/far horizon."""
    if altitude <= 0 or strength <= 0:
        return img
    direct_sun_factor = (
        (1.0 - 0.85 * np.clip(cloudiness, 0, 100) / 100.0)
        * (1.0 - 0.90 * np.clip(fog_density, 0, 100) / 100.0)
        * (1.0 - 0.85 * np.clip(precipitation, 0, 100) / 100.0)
    )
    eff_strength = float(strength * direct_sun_factor)
    if eff_strength < 0.02:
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
SKY_MODEL_URL = (
    "https://huggingface.co/optimum/segformer-b0-finetuned-ade-512-512/resolve/"
    "bc01a2c52665fff5002aa58ec18381ae7444b4f2/model.onnx"
)
SKY_MODEL_SHA256 = "3a89102115fe3c16230502437b894844ba50cde6f7c800f9884e87c360bcbfc9"


@lru_cache(maxsize=1)
def _load_sky_model():
    import onnxruntime as ort

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached_path = CACHE_DIR / "segformer_b0_ade_512.onnx"
    model_bytes = None
    if cached_path.is_file():
        data = cached_path.read_bytes()
        if sha256(data).hexdigest() == SKY_MODEL_SHA256:
            model_bytes = data

    if model_bytes is None:
        with urlopen(SKY_MODEL_URL, timeout=30) as response:
            model_bytes = response.read(15_142_813)
        if sha256(model_bytes).hexdigest() != SKY_MODEL_SHA256:
            raise RuntimeError("Tệp nhận diện bầu trời tải chưa đầy đủ hoặc không đúng phiên bản.")
        try:
            cached_path.write_bytes(model_bytes)
        except OSError:
            pass

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(model_bytes, options, providers=["CPUExecutionProvider"])


def _segment_scene_ade20k(img: Image.Image, *, daylight_source: bool = False) -> dict:
    """Run 150-class ADE20K SegFormer to extract sky margin, obstacle probability, foreground objects, and road."""
    w, h = img.size
    try:
        model = _load_sky_model()
    except (OSError, ImportError, HTTPException, RuntimeError):
        return {
            "available": False,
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
    luma = rgb @ np.float32([0.2126, 0.7152, 0.0722])
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 3.0)

    real_signal = np.ones((h, w), dtype=bool) if daylight_source else ((luma >= 11.0) | (grad_mag >= 2.0))
    obs_raw = (np.isin(cls_map, _ADE_NON_SKY_OBSTACLES) & real_signal).astype(np.float32)
    obstacle_prob = cv2.GaussianBlur(obs_raw, (0, 0), max(3.0, min(w, h) / 150.0))

    fg_object_mask = (np.isin(cls_map, _ADE_FOREGROUND_OBJECTS) & real_signal).astype(np.uint8)
    road_mask = (cls_map == 6).astype(np.uint8)
    streetlight_mask = (cls_map == 87).astype(np.uint8)

    # Road scene classification (inspired by bdd_augment CLIP scene lock, using free SegFormer classes)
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
        raise ValueError("Vùng trời phải có chiều ngang và chiều dọc lớn hơn 0%.")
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
        b = box.get("box2d", box) if isinstance(box, dict) else {}
        if "x1" not in b:
            continue
        x1, y1 = max(0, floor(b["x1"]) - 4), max(0, floor(b["y1"]) - 4)
        x2, y2 = min(w, ceil(b["x2"]) + 4), min(h, ceil(b["y2"]) + 4)
        if x1 < x2 and y1 < y2:
            lamp_spot[y1:y2, x1:x2] = False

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
    """Compute a tight, hole-free, edge-snapped sky matte with ZERO black halo rings around towers/trees."""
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
    luma = rgb @ np.float32([0.2126, 0.7152, 0.0722])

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
        b = box.get("box2d", box) if isinstance(box, dict) else {}
        if "x1" not in b:
            continue
        x1, y1 = max(0, floor(b["x1"]) - 2), max(0, floor(b["y1"]) - 2)
        x2, y2 = min(w, ceil(b["x2"]) + 2), min(h, ceil(b["y2"]) + 2)
        if x1 < x2 and y1 < y2:
            sky_bin[y1:y2, x1:x2] = 0

    if not sky_bin.any():
        return np.zeros((h, w), dtype=np.float32)

    # Tight edge-snapped guided matte (sigma=2.2, radius=4) -> sky meets tower/tree silhouettes cleanly!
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
    luma = clean_rgb @ np.float32([0.2126, 0.7152, 0.0722])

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
        b = box.get("box2d", box) if isinstance(box, dict) else {}
        category = box.get("category") if isinstance(box, dict) else None
        if category is None and semantic_vehicles is not None:
            continue
        if category is not None and category not in {"car", "truck", "bus", "motor", "motorcycle", "trailer"}:
            continue
        if "x1" in b:
            x1, y1 = max(0, floor(b["x1"])), max(0, floor(b["y1"]))
            x2, y2 = min(w, ceil(b["x2"])), min(h, ceil(b["y2"]))
            if x1 < x2 and y1 < y2:
                veh_mask[y1:y2, x1:x2] = 1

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
    """Composite daytime sky with boundary dark-rim color decontamination (ZERO black outline around towers!)."""
    h = pixels.shape[0]
    ys = np.where(sky_alpha > 0.08)[0]
    horizon = max(int(h * 0.36), int(ys.max()) + 1) if ys.size else int(h * 0.42)
    grad = np.clip(np.arange(h, dtype=np.float32) / horizon, 0.0, 1.0)[:, None, None] ** 0.80

    zenith = np.float32([102, 154, 214]) * (1.0 - 0.55 * cloud) + np.float32([170, 178, 188]) * (0.55 * cloud)
    horizon_col = np.float32([204, 220, 236]) * (1.0 - 0.50 * cloud) + np.float32([200, 205, 210]) * (0.50 * cloud)
    sky_rgb = zenith + (horizon_col - zenith) * grad

    raw_luma = clean_source_rgb.astype(np.float32) @ np.float32([0.2126, 0.7152, 0.0722])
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
        b = box.get("box2d", box) if isinstance(box, dict) else {}
        if "x1" not in b:
            continue
        x1, y1 = max(0, floor(b["x1"])), max(0, floor(b["y1"]))
        x2, y2 = min(width, ceil(b["x2"])), min(h, ceil(b["y2"]))
        if x1 < x2 and y1 < y2:
            protected[y1:y2, x1:x2] = True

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
    night_to_day = target_time == "daytime" and w.source_timeofday == "night"
    day_to_night = target_time == "night" and w.source_timeofday == "daytime"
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
        # Re-run SegFormer on lamp-free image so rows of overhead lamps don't create false roof arches!
        seg_info = _segment_scene_ade20k(working_img, daylight_source=False)
    else:
        seg_info = _segment_scene_ade20k(raw_rgb_img, daylight_source=(w.source_timeofday == "daytime"))

    cloud = float(np.clip(w.cloudiness, 0, 100) / 100.0)
    sky_status = "not_applicable"
    sky_coverage = 0.0
    sky_alpha = np.zeros((img.height, img.width), dtype=np.float32)
    force_blue = night_to_day and cloud < 0.25 and w.fog_density < 30 and w.precipitation < 15

    if night_to_day or day_to_night or heavy_day_weather:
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
    elif exposure_ev < 0:
        darkened = ImageEnhance.Brightness(working_img).enhance(2 ** (exposure_ev / 2.2))
        pixels = np.asarray(darkened, dtype=np.float32)
    else:
        brightened = adjust_exposure(working_img, exposure_ev)
        pixels = np.asarray(brightened, dtype=np.float32)

    if cloud > 0 and not night_to_day and not day_to_night:
        gray = pixels @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        saturation = 1.0 - 0.30 * cloud
        pixels = (pixels * saturation + gray[..., None] * (1.0 - saturation)) * (1.0 - 0.12 * cloud)

    if night_to_day:
        sky_status = "no_sky"
        if sky_alpha.max() >= 0.15:
            pixels = _grade_daytime_sky_halo_free(pixels, source_pixels, sky_alpha, cloud)
            sky_coverage = round(100 * float(np.mean(sky_alpha >= 0.25)), 2)
            sky_status = "applied"
    elif day_to_night:
        sky_status = "applied" if sky_alpha.max() >= 0.15 else "no_sky"
        sky_coverage = round(100 * float(np.mean(sky_alpha >= 0.25)), 2)
    elif heavy_day_weather and sky_alpha.max() >= 0.15:
        pixels = _grade_overcast_weather_sky(pixels, sky_alpha, w)
        sky_coverage = round(100 * float(np.mean(sky_alpha >= 0.25)), 2)
        sky_status = "weather_overcast_applied"

    if w.snow > 0 and not night_to_day and seg_info.get("scene") != "tunnel":
        pixels = _winter_prior(pixels, w, disparity, seg_info, sky_alpha, protected_boxes)

    rows = np.linspace(0, 1, img.height, dtype=np.float32)[:, None]
    wetness = float(np.clip(w.wetness, 0, 100) / 100.0)
    if wetness > 0 and not for_diffusion:
        foreground = np.clip((rows - 0.45) / 0.55, 0, 1)
        pixels *= (1.0 - 0.22 * wetness * foreground)[..., None]

    out_img = Image.fromarray(np.clip(np.rint(pixels), 0, 255).astype(np.uint8))
    info = {
        "target_timeofday": target_time,
        "source_timeofday": w.source_timeofday,
        "exposure_ev": exposure_ev,
        "sky_status": sky_status,
        "sky_coverage_percent": sky_coverage,
        "force_blue_sky": force_blue,
        "relighting": relighting,
        "shadow_cleanup": night_to_day,
    }
    if not return_masks:
        return out_img, info
    masks = {
        "clean_source": working_img,
        "halo_mask": halo_mask,
        "sky_alpha": sky_alpha,
        "seg_info": seg_info,
    }
    return out_img, info, masks


def adjust_weather(
    img: Image.Image,
    w: Weather,
    *,
    protected_boxes=(),
    sky_region=None,
    force_blue_sky: bool = False,
    use_depth: bool = False,
):
    """Fast non-diffusion weather & lighting conversion (CPU-friendly, optional depth map)."""
    w = w.resolved_for(img)
    disparity = estimate_disparity(img, source_timeofday=w.source_timeofday) if use_depth else None
    pre_img, info, masks = precondition_scene(
        img, w, protected_boxes=protected_boxes, sky_region=sky_region,
        disparity=disparity, for_diffusion=False, return_masks=True,
    )
    if force_blue_sky and w.night_to_day and info["sky_status"] != "applied":
        info["force_blue_sky"] = True

    pixels = np.asarray(pre_img, dtype=np.uint8)
    if disparity is not None:
        distance = 1.0 - disparity
    else:
        rows = np.linspace(0, 1, img.height, dtype=np.float32)[:, None]
        distance = np.broadcast_to(np.clip(0.95 - 0.90 * rows, 0.05, 1.0), (img.height, img.width))

    target_time = info["target_timeofday"]
    pixels = apply_sun_shading(
        pixels, distance, w.sun_altitude_angle, w.sun_azimuth_angle,
        cloudiness=w.cloudiness, fog_density=w.fog_density, precipitation=w.precipitation,
    )
    pixels = apply_rain(pixels, np.clip(w.precipitation, 0, 100), seed=w.seed, distance=distance)
    if w.night_to_day or masks["seg_info"].get("scene") != "tunnel":
        pixels = apply_snow(
            pixels, np.clip(w.snow, 0, 100), distance=distance, seed=w.seed,
            night=(target_time == "night"), legacy=w.night_to_day,
        )
    pixels = apply_fog(
        pixels, distance, np.clip(w.fog_density, 0, 100),
        night=(target_time == "night"), dusk=(target_time == "dawn/dusk"),
        snow=w.snow, precipitation=w.precipitation,
    )
    return Image.fromarray(pixels), {
        **asdict(w),
        **info,
        "mode": "weather",
        "used_diffusion": False,
        "used_depth": bool(use_depth),
        "sky_region_percent": sky_region,
    }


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

WORK_SIZE = (1024, 576)
STRENGTH_RANGE = {"min": 0.32, "max": 0.60}
CANNY_WEIGHT, DEPTH_WEIGHT, TILE_WEIGHT = 0.72, 0.78, 0.30

_sd_pipe = None
_sd_pipe_config = None
_sd_has_tile_cn = False


def load_controlnet(device: Optional[str] = None, base_model: str = BASE_MODEL, fast_lcm: bool = False):
    global _sd_pipe, _sd_pipe_config, _sd_has_tile_cn
    import torch
    from diffusers import (
        AutoencoderKL,
        ControlNetModel,
        DPMSolverMultistepScheduler,
        LCMScheduler,
        StableDiffusionControlNetImg2ImgPipeline,
    )

    resolved_device = detect_device(device)
    desired_cfg = (resolved_device, base_model, bool(fast_lcm))
    if _sd_pipe is not None and _sd_pipe_config == desired_cfg:
        return _sd_pipe

    if _sd_pipe is not None:
        _sd_pipe = None
        _clear_Accelerator_cache(resolved_device)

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
    except Exception as e:
        print(f"[weather_gen] Không nạp được ControlNet Tile ({e}); chạy chế độ Canny + Depth.")
        controlnets = [canny_cn, depth_cn]

    vae = _load_compact(AutoencoderKL, VAE_MODEL, torch_dtype=dtype)

    try:
        pipe = _load_compact(
            StableDiffusionControlNetImg2ImgPipeline,
            base_model,
            controlnet=controlnets,
            vae=vae,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
    except Exception as e:
        print(f"[weather_gen] Không tải được {base_model} ({e}); chuyển sang {FALLBACK_MODEL}")
        pipe = _load_compact(
            StableDiffusionControlNetImg2ImgPipeline,
            FALLBACK_MODEL,
            controlnet=controlnets,
            vae=vae,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )

    if fast_lcm:
        try:
            pipe.load_lora_weights(LCM_LORA_MODEL)
            pipe.fuse_lora()
            pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        except Exception as e:
            print(f"[weather_gen] Không nạp được LCM-LoRA ({e}); dùng DPM++ 2M Karras.")
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True
            )
            fast_lcm = False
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
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gb < 9.5:
            pipe.enable_attention_slicing()
            low_mem_device = True

    if hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    if low_mem_device and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    _sd_pipe = pipe
    _sd_pipe_config = (resolved_device, base_model, bool(fast_lcm))
    _sd_has_tile_cn = has_tile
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
            b = box.get("box2d", box) if isinstance(box, dict) else {}
            if "x1" not in b:
                continue
            x1 = max(0, floor(b["x1"] * sx))
            y1 = max(0, floor(b["y1"] * sy))
            x2 = min(w_cur, ceil(b["x2"] * sx))
            y2 = min(h_cur, ceil(b["y2"] * sy))
            if x1 < x2 and y1 < y2:
                edges[y1:y2, x1:x2] = np.maximum(edges[y1:y2, x1:x2], detail_edges[y1:y2, x1:x2])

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
    sky_alpha: Optional[np.ndarray] = None,
    halo_mask: Optional[np.ndarray] = None,
    seg_info: Optional[dict] = None,
    protected_boxes=(),
) -> Image.Image:
    """Crisp native-resolution polish WITHOUT copying noisy/muddy night-lifted shadow grain!

    - For Night->Day: ONLY locks bright high-SNR raw markings (white lane stripes, 'ONLY' road paint,
      crisp lit tower/sign edges where raw_luma >= 85) and applies a clean photographic luminance
      unsharp mask so Realistic Vision V5.1's clean daytime surfaces stay 100% sharp and grain-free.
    - For Daytime source: preserves fine daytime micro-details gently across visible objects.
    """
    target_size = raw_img.size
    diff_rgb = np.asarray(diffused_img.resize(target_size, Image.Resampling.LANCZOS).convert("RGB"), dtype=np.uint8)
    raw_u8 = np.asarray(raw_img.convert("RGB"), dtype=np.uint8)
    raw_arr = raw_u8.astype(np.float32)
    h, w_px = raw_arr.shape[:2]

    raw_luma = raw_arr @ np.float32([0.2126, 0.7152, 0.0722])
    lab_diff = cv2.cvtColor(diff_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    diff_l = lab_diff[..., 0]

    sigma_hf = max(1.3, min(w_px, h) / 450.0)
    diff_low = cv2.GaussianBlur(diff_l, (0, 0), sigma_hf)
    diff_hf = diff_l - diff_low

    if w.source_timeofday == "night":
        # Strictly high-SNR crisp features ONLY (lane paint, bright white tower rim, sign text)
        local_med = cv2.GaussianBlur(raw_luma, (0, 0), 7.0)
        high_snr = np.clip((raw_luma - 82.0) / 45.0, 0.0, 1.0) * np.clip((np.abs(raw_luma - local_med) - 10.0) / 25.0, 0.0, 1.0)
        if halo_mask is not None and halo_mask.shape == (h, w_px):
            halo_soft = cv2.GaussianBlur((halo_mask > 0).astype(np.float32), (0, 0), 5.0)
            high_snr *= np.clip(1.0 - halo_soft * 1.5, 0.0, 1.0)
        if sky_alpha is not None and sky_alpha.shape == (h, w_px):
            high_snr *= np.clip(1.0 - sky_alpha * 1.4, 0.0, 1.0)

        lab_raw = cv2.cvtColor(raw_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        raw_hf = np.clip(lab_raw[..., 0] - cv2.GaussianBlur(lab_raw[..., 0], (0, 0), sigma_hf), -18.0, 18.0)
        hf_blend = np.clip(high_snr * 0.38, 0.0, 0.38)
        fused_hf = diff_hf * (1.0 - hf_blend) + raw_hf * hf_blend
    elif w.target_timeofday == "night":
        # Day->Night: Lock original object colors (A, B in LAB) & crisp edges while keeping AI night lighting & lamp glow!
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

        lab_raw = cv2.cvtColor(raw_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        raw_hf = np.clip(lab_raw[..., 0] - cv2.GaussianBlur(lab_raw[..., 0], (0, 0), sigma_hf), -15.0, 15.0)
        hf_blend = np.clip(lit_night * (1.0 - red_glow) * (1.0 - sky_keep) * 0.32, 0.0, 0.32)
        fused_hf = diff_hf * (1.0 - hf_blend) + raw_hf * hf_blend
    else:
        # Clean daytime weather transition: transfer crisp micro-detail gently outside sky
        vis_conf = np.clip((raw_luma - 28.0) / 35.0, 0.0, 1.0)
        if sky_alpha is not None and sky_alpha.shape == (h, w_px):
            vis_conf *= np.clip(1.0 - sky_alpha * 1.3, 0.0, 1.0)
        lab_raw = cv2.cvtColor(raw_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        raw_hf = np.clip(lab_raw[..., 0] - cv2.GaussianBlur(lab_raw[..., 0], (0, 0), sigma_hf), -16.0, 16.0)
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
    clean_source_img: Optional[Image.Image] = None,
    halo_mask: Optional[np.ndarray] = None,
    sky_alpha: Optional[np.ndarray] = None,
    scene: Optional[str] = None,
):
    w = w.resolved_for(img)
    resolved_device = detect_device(device)
    pipe = load_controlnet(device=resolved_device, fast_lcm=fast_lcm)
    active_lcm = bool(_sd_pipe_config and _sd_pipe_config[2])

    use_precond = preconditioned_img is not None
    prompt, negative, strength, control_scale = build_prompt(w, preconditioned=use_precond, scene=scene)
    if strength_override is not None:
        strength = float(strength_override)
    elif not (w.night_to_day or w.day_to_night):
        strength = float(np.clip(strength, STRENGTH_RANGE["min"], STRENGTH_RANGE["max"]))

    max_side = 768 if active_lcm else select_optimal_max_side(resolved_device)
    work_size = compute_work_size(img.size, max_side=max_side)
    init_source = preconditioned_img if preconditioned_img is not None else img
    work_init = init_source.resize(work_size, Image.Resampling.LANCZOS)

    base_for_canny = clean_source_img if clean_source_img is not None else img
    raw_canny_src = _prepare_depth_input(base_for_canny, source_timeofday=w.source_timeofday)
    canny_source = raw_canny_src.resize(work_size, Image.Resampling.LANCZOS)
    edge_weight = None
    if w.day_to_night and use_precond:
        # Soften daytime shadows in dark surroundings before restoring edges in BDD boxes.
        init_gray = np.asarray(work_init.convert("L"), dtype=np.float32)
        ambient = cv2.GaussianBlur(init_gray, (0, 0), 7.0)
        edge_weight = 0.35 + 0.65 * np.clip((ambient - 10.0) / 16.0, 0.0, 1.0)
    c_map = canny_map(
        canny_source,
        adaptive=True,
        suppress_glare=(w.night_to_day and clean_source_img is None),
        protected_boxes=protected_boxes,
        orig_size=img.size,
        halo_mask=halo_mask,
        sky_alpha=sky_alpha if (w.night_to_day or w.day_to_night or w.snow > 0) else None,
        edge_weight=edge_weight,
    )

    d_map = depth_map(disparity, work_size)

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

    if _sd_has_tile_cn:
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
    ).images[0]

    resized_out = out.resize(img.size, Image.Resampling.LANCZOS)
    return resized_out, strength, scales, c_map, d_map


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
):
    global _depth_pipe, _depth_pipe_device
    img = img.convert("RGB")
    w = w.resolved_for(img)
    resolved_device = detect_device(device)

    disparity = estimate_disparity(img, device=resolved_device, source_timeofday=w.source_timeofday)
    distance = 1.0 - disparity

    if use_diffusion and resolved_device == "mps" and _depth_pipe is not None:
        _depth_pipe = None
        _depth_pipe_device = None
        _clear_Accelerator_cache(resolved_device)

    pre_img, pre_info, masks = None, {}, {}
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

    clean_src = masks.get("clean_source", img)
    halo_mask = masks.get("halo_mask")
    sky_alpha = masks.get("sky_alpha")
    seg_info = masks.get("seg_info")
    scene = (seg_info or {}).get("scene")
    prompt_scene = scene if w.day_to_night or (w.snow > 0 and not w.night_to_day) else None

    max_side = 768 if fast_lcm else select_optimal_max_side(resolved_device)
    work_size = compute_work_size(img.size, max_side=max_side)
    prompt, negative, strength, _ = build_prompt(w, preconditioned=pre_img is not None, scene=prompt_scene)
    scales = None

    if use_diffusion:
        diffused_img, strength, scales, c_map, d_map = diffuse(
            img,
            w,
            disparity,
            steps=steps,
            strength_override=strength_override,
            device=resolved_device,
            fast_lcm=fast_lcm,
            preconditioned_img=pre_img,
            protected_boxes=protected_boxes,
            clean_source_img=clean_src,
            halo_mask=halo_mask,
            sky_alpha=sky_alpha,
            scene=prompt_scene,
        )
        base = restore_visible_object_details(
            diffused_img,
            img,
            pre_img if pre_img is not None else clean_src,
            w,
            disparity=disparity,
            sky_alpha=sky_alpha,
            halo_mask=halo_mask,
            seg_info=seg_info,
            protected_boxes=protected_boxes,
        )
        # Subtle optical mist/flakes (0.28) complementing AI-synthesized wet asphalt, snow & storm clouds!
        precip_effect_scale = 0.28
        fog_effect_scale = 0.50
    else:
        base = pre_img if pre_img is not None else img
        raw_canny_src = _prepare_depth_input(clean_src, source_timeofday=w.source_timeofday)
        c_map = canny_map(
            raw_canny_src.resize(work_size, Image.Resampling.LANCZOS),
            adaptive=True,
            suppress_glare=False,
            protected_boxes=protected_boxes,
            orig_size=img.size,
            halo_mask=halo_mask,
            sky_alpha=sky_alpha if (w.night_to_day or w.day_to_night or w.snow > 0) else None,
        )
        d_map = depth_map(disparity, work_size)
        precip_effect_scale = 1.0
        fog_effect_scale = 1.0

    target_time = w.target_timeofday
    arr = np.array(base)
    if not use_diffusion:
        arr = apply_sun_shading(
            arr,
            distance,
            w.sun_altitude_angle,
            w.sun_azimuth_angle,
            strength=0.22,
            cloudiness=w.cloudiness,
            fog_density=w.fog_density,
            precipitation=w.precipitation,
        )
    arr = apply_rain(arr, w.precipitation, seed=w.seed, distance=distance, effect_scale=precip_effect_scale)
    if w.night_to_day or scene != "tunnel":
        arr = apply_snow(
            arr, w.snow, distance=distance, seed=w.seed, night=(target_time == "night"),
            effect_scale=precip_effect_scale, legacy=w.night_to_day,
        )
    arr = apply_fog(
        arr,
        distance,
        w.fog_density,
        night=(target_time == "night"),
        dusk=(target_time == "dawn/dusk"),
        snow=w.snow,
        precipitation=w.precipitation,
        effect_scale=fog_effect_scale,
    )

    final_img = Image.fromarray(arr)
    meta = {
        **asdict(w),
        **pre_info,
        "mode": "diffusion_controlnet_tile_depth_canny" if (use_diffusion and _sd_has_tile_cn) else ("diffusion_controlnet" if use_diffusion else "depth_2_5d"),
        "target_timeofday": target_time,
        "work_resolution": f"{work_size[0]}x{work_size[1]}",
        "prompt": prompt,
        "negative_prompt": negative,
        "strength": round(float(strength), 3),
        "controlnet_scales": scales,
        "base_model": BASE_MODEL if use_diffusion else None,
        "device": resolved_device,
        "fast_lcm": bool(fast_lcm and use_diffusion),
        "used_diffusion": bool(use_diffusion),
        "used_depth": True,
        "used_canny": bool(use_diffusion),
        "used_tile_controlnet": bool(use_diffusion and _sd_has_tile_cn),
        "preconditioned": bool(pre_img is not None),
    }

    if not return_intermediates:
        return final_img, meta

    intermediates = {
        "preconditioned": pre_img if pre_img is not None else img,
        "depth_color": colorize_depth(disparity, img.size),
        "depth_control": d_map.resize(img.size, Image.Resampling.BILINEAR),
        "canny": c_map.resize(img.size, Image.Resampling.NEAREST),
        "diffused_raw": base,
    }
    return final_img, meta, intermediates


# ---------------------------------------------------------------------------
# 8. Strength sweep & Visual Inspection Strip
# ---------------------------------------------------------------------------
def strength_sweep(img: Image.Image, w: Weather, strengths=(0.45, 0.52, 0.58, 0.65), **kwargs):
    return [(s, *generate(img, w, strength_override=s, **kwargs)) for s in strengths]


def make_inspection_grid(
    original: Image.Image,
    result: Image.Image,
    intermediates: dict,
    *,
    tile_width: int = 480,
) -> Image.Image:
    from PIL import ImageDraw

    panels = [
        ("1. Original", original),
        ("2. Pre-conditioned", intermediates.get("preconditioned", original)),
        ("3. Depth Map (V2)", intermediates.get("depth_color", original)),
        ("4. Adaptive Canny", intermediates.get("canny", original)),
        ("5. Final Output", result),
    ]
    aspect = original.height / max(1, original.width)
    tile_height = max(120, int(round(tile_width * aspect)))
    header_h = 30
    canvas = Image.new("RGB", (tile_width * len(panels), tile_height + header_h), (20, 26, 38))
    draw = ImageDraw.Draw(canvas)

    for idx, (label, panel_img) in enumerate(panels):
        x0 = idx * tile_width
        resized = panel_img.convert("RGB").resize((tile_width, tile_height), Image.Resampling.LANCZOS)
        canvas.paste(resized, (x0, header_h))
        draw.text((x0 + 10, 8), label, fill=(235, 242, 255))
        if idx > 0:
            draw.line([(x0, 0), (x0, tile_height + header_h)], fill=(55, 68, 92), width=1)
    return canvas
