"""2.5D physics on the depth map: fog (Koschmieder), rain streaks, snowflakes and the
preview's sun shading. These effects cannot move objects, so labels stay valid."""

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

FOG_EFFECT_SCALE = 0.95
PRECIP_EFFECT_SCALE = 0.55
SNOW_EFFECT_SCALE = 0.28
PREVIEW_SUN_SHADING = 0.22  # Lambert sun shading strength, physics-only preview (diffusion relights)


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
