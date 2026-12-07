"""Scene priors before diffusion: relight to the target time (Retinex night to day,
physics day to night, dusk grade, exposure), overcast sky, winter snow cover and rain grade,
so the model starts from the target condition. precondition_scene() runs them for a plan."""

from dataclasses import dataclass
from math import ceil
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageEnhance

from .boxes import box_slices
from .imaging import LUMA_WEIGHTS, adjust_exposure
from .models import Models, shared_models
from .plan import EditPlan
from .segmentation import SceneSegmentation
from .sky import sky_mask
from .weather import Weather


@dataclass
class SceneMasks:
    """Per-image maps from precondition_scene(), shared by the control maps, diffusion and the
    detail restore. clean_source: the source after night lamp removal (or the source itself).
    segmentation: None when no scene prior ran (generate(..., precondition=False))."""

    clean_source: Optional[Image.Image] = None
    halo_mask: Optional[np.ndarray] = None
    sky_alpha: Optional[np.ndarray] = None
    segmentation: Optional[SceneSegmentation] = None



@dataclass(frozen=True)
class PreconditionInfo:
    """What the scene priors did (reported in generate()'s meta, in this order)."""

    target_timeofday: str
    source_timeofday: Optional[str]
    exposure_ev: float  # exposure change applied; 0 on paths relit by their own model
    sky_status: str  # "not_applicable", "no_sky", "applied" or "weather_overcast_applied"
    sky_coverage_percent: float
    relighting: str  # "exposure", "retinex_daylight", "physics_night_headlight_taillight", "dusk_twilight_grade"
    shadow_cleanup: bool
    wet_darkening: bool  # preview only: diffusion paints wet roads itself
    rain_prior: str  # "off", "grade" or "grade+wet_road"


@dataclass(frozen=True)
class Precondition:
    """Result of precondition_scene(): the image diffusion starts from, what was done, the
    masks later steps share, and the plan with the scene class segmentation found."""

    image: Image.Image
    info: PreconditionInfo
    masks: SceneMasks
    plan: EditPlan


def suppress_night_point_lamps(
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

    # Saturated traffic signals can have white centers. Read color from the surrounding glow.
    red, green, blue = np.moveaxis(cv2.blur(rgb.astype(np.float32), (9, 9)), -1, 0)
    colored_signal = (
        (green > 1.35 * np.maximum(red, 0.85 * blue))
        | (blue > 1.45 * np.maximum(red, green))
        | (red > 2.4 * np.maximum(green, blue))
    )
    lamp_spot = (tophat >= 28.0) & (max_c >= 80) & ~colored_signal
    lamp_spot[int(h * 0.52) :] = False

    if disparity is not None and disparity.shape == (h, w):
        lamp_spot[disparity >= 0.26] = False

    protected = np.zeros((h, w), dtype=bool)
    if fg_object_mask is not None and fg_object_mask.shape == (h, w):
        protected |= fg_object_mask > 0
    for box in protected_boxes or ():
        region = box_slices(box, lamp_spot.shape, pad=4)
        if region:
            protected[region] = True
    lamp_spot[protected] = False

    if not lamp_spot.any():
        return img, np.zeros((h, w), dtype=np.uint8)

    halo_mask = cv2.dilate(lamp_spot.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    alpha = cv2.GaussianBlur(halo_mask.astype(np.float32) / 255.0, (0, 0), 4.0)[..., None]
    # Dilation and feathering can reach objects even when the lamp core is outside them.
    halo_mask[protected] = 0
    alpha[protected] = 0
    cleaned = np.clip(rgb * (1.0 - 0.96 * alpha) + opened_rgb * (0.96 * alpha), 0, 255).astype(np.uint8)
    return Image.fromarray(cleaned), halo_mask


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
    *,
    road_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, float]:
    """Lift visible night detail while limiting shadow noise and artificial light spill."""
    source = np.asarray(clean_img.convert("RGB"), dtype=np.uint8)
    luma = source @ LUMA_WEIGHTS
    shadow = np.clip((48.0 - luma) / 42.0, 0.0, 1.0)
    denoised = cv2.bilateralFilter(source, 7, 11, 4)
    blend = (0.85 * shadow)[..., None]
    base = np.rint(source * (1.0 - blend) + denoised * blend).astype(np.uint8)

    ev = round(float(np.clip(_daylight_exposure(clean_img) + 0.55, 2.6, 4.5)), 2)
    lifted = np.asarray(adjust_exposure(Image.fromarray(base), ev), dtype=np.uint8)
    lab = cv2.cvtColor(lifted, cv2.COLOR_RGB2LAB).astype(np.float32)
    luminance = lab[..., 0]
    ground = 1.0 - sky_alpha
    # Normalize the illumination field over non-sky pixels to avoid bright rims at skylines.
    surroundings = cv2.GaussianBlur(
        np.stack((luminance * ground, ground), axis=-1),
        (0, 0),
        max(3.0, min(luma.shape) / 20.0),
    )
    illumination = surroundings[..., 0] / np.maximum(surroundings[..., 1], 1e-4)
    illumination = np.where(surroundings[..., 1] > 0.05, illumination, luminance)
    gain = np.clip(
        ((130.0 - 16.0 * cloud) / np.maximum(illumination, 28.0)) ** 0.40, 0.76, 1.65
    )
    value = luminance / 255.0
    # Bounded exposure with a smooth highlight shoulder preserves contrast in lit areas.
    tone = value * gain / (1.0 + value * (gain - 1.0))
    black_level = 13.0 - 4.0 * cloud
    lab[..., 0] = black_level + (248.0 - black_level) * tone

    chroma = lab[..., 1:] - 128.0
    saturation = np.linalg.norm(chroma, axis=2)
    if road_mask is not None:
        road_neutrals = (road_mask > 0) & (luma >= 12.0) & (luma < 100.0) & (saturation < 34.0)
        if np.count_nonzero(road_neutrals) >= max(16, luma.size // 1000):
            cast = np.clip(np.median(chroma[road_neutrals], axis=0), -12.0, 16.0)
            correction = np.clip((44.0 - saturation) / 32.0, 0.0, 1.0)[..., None]
            chroma -= 0.80 * correction * cast
    # Color estimates in near-black regions mainly encode sensor noise.
    lab[..., 1:] = 128.0 + chroma * (1.0 - 0.52 * shadow[..., None])

    relit = cv2.cvtColor(np.rint(np.clip(lab, 0, 255)).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return relit.astype(np.float32), ev


def _physics_day_to_night_relight(
    source_pixels: np.ndarray,
    disparity: Optional[np.ndarray],
    seg: SceneSegmentation,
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

    road_prob = cv2.GaussianBlur(seg.road_mask.astype(np.float32), (0, 0), 15.0)
    fg_prob = cv2.GaussianBlur(seg.fg_object_mask.astype(np.float32), (0, 0), 7.0)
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
    sl_mask = seg.streetlight_mask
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
    semantic_vehicles = seg.vehicle_mask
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
        region = box_slices(box, veh_mask.shape)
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
    # Decontaminate the matte transition only. The opaque side of a building edge keeps its color.
    matte_edge = 4.0 * sky_alpha * (1.0 - sky_alpha)
    darkness = np.clip((40.0 - raw_luma) / 30.0, 0.0, 1.0)
    decontam_w = (0.32 * matte_edge * darkness)[..., None]
    decontaminated = pixels * (1.0 - decontam_w) + sky_rgb * decontam_w
    alpha = (0.97 * sky_alpha)[..., None]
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
    seg: SceneSegmentation,
    sky_alpha: np.ndarray,
    protected_boxes,
) -> np.ndarray:
    """Seed snow accumulation and distant winter haze without obscuring road markings."""
    h, width = pixels.shape[:2]
    amount = float(np.clip(w.snow / 100.0, 0, 1))
    rows = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    distance = 1.0 - disparity if disparity is not None else np.broadcast_to(1.0 - rows, (h, width))

    surface = seg.snow_surface_mask
    if surface is None:
        # Only approximate exposed ground where its color indicates vegetation or soil.
        red, green, blue = np.moveaxis(pixels, -1, 0)
        surface = (rows > 0.48) & (green > blue + 9) & (red > blue)

    protected = (seg.fg_object_mask > 0) | (seg.road_mask > 0)
    for box in protected_boxes or ():
        region = box_slices(box, protected.shape)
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
    foreground = seg.fg_object_mask > 0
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
    seg: SceneSegmentation,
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

    road = seg.road_mask if seg is not None else None
    if road is None or road.shape != (h, w_px) or float(road.mean()) < 0.02:
        return np.clip(x, 0.0, 255.0), False
    keep_off = seg.fg_object_mask.astype(np.uint8).copy()
    for box in protected_boxes or ():
        region = box_slices(box, keep_off.shape, pad=4)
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
    plan: EditPlan,
    *,
    protected_boxes=(),
    sky_region=None,
    disparity: Optional[np.ndarray] = None,
    for_diffusion: bool = True,
    models: Optional[Models] = None,
) -> "Precondition":
    """Physics start for the plan's target condition (relight, sky, winter, rain), before diffusion.
    plan: EditPlan.for_image(w, img). models: segmentation comes from models.segmentation
    (default shared_models())."""
    segmenter = (models or shared_models()).segmentation
    w = plan.weather
    light_levels = {"daytime": 0.0, "dawn/dusk": -1.5, "night": -3.0}
    target_time = plan.target_time
    target_level = light_levels[target_time]
    exposure_ev = target_level - light_levels.get(plan.source_time, target_level)
    night_to_day = plan.night_to_day

    raw_rgb_img = img.convert("RGB")
    halo_mask = np.zeros((img.height, img.width), dtype=np.uint8)
    working_img = raw_rgb_img

    if night_to_day:
        init_seg = segmenter.segment(raw_rgb_img, daylight_source=False)
        working_img, halo_mask = suppress_night_point_lamps(
            raw_rgb_img,
            disparity=disparity,
            fg_object_mask=init_seg.fg_object_mask,
            protected_boxes=protected_boxes,
        )
        # Re-segment changed images so rows of overhead lamps don't read as roof arches.
        seg = segmenter.segment(working_img, daylight_source=False) if halo_mask.any() else init_seg
    else:
        seg = segmenter.segment(raw_rgb_img, daylight_source=(plan.source_time == "daytime"))
    plan = plan.with_scene(seg.scene)

    cloud = float(np.clip(w.cloudiness, 0, 100) / 100.0)
    sky_status = "not_applicable"
    sky_coverage = 0.0
    sky_alpha = np.zeros((img.height, img.width), dtype=np.float32)

    if plan.needs_sky_mask and (not (night_to_day and plan.tunnel) or sky_region is not None):
        sky_alpha = sky_mask(
            working_img,
            protected_boxes,
            region=sky_region,
            daylight_source=(plan.source_time == "daytime"),
            disparity=disparity,
            seg=seg,
            lamp_mask=halo_mask if night_to_day else None,
        )

    relighting = "exposure"
    source_pixels = np.asarray(working_img, dtype=np.float32)
    if night_to_day:
        # Sky feathering and explicit sky regions can overlap a protected box.
        for box in protected_boxes or ():
            region = box_slices(box, sky_alpha.shape)
            if region:
                sky_alpha[region] = 0.0
        pixels, exposure_ev = _retinex_night_to_day_tone(
            working_img, sky_alpha, cloud=cloud, road_mask=seg.road_mask
        )
        relighting = "retinex_daylight"
    elif plan.day_to_night:
        pixels = _physics_day_to_night_relight(
            source_pixels,
            disparity,
            seg,
            sky_alpha,
            cloud=cloud,
            protected_boxes=protected_boxes,
        )
        relighting = "physics_night_headlight_taillight"
        exposure_ev = 0.0  # relit by the physics model, not by an exposure change
    elif plan.path == "day_to_dusk":
        pixels = _dusk_relight(source_pixels, sky_alpha, disparity, cloud=cloud)
        relighting = "dusk_twilight_grade"
        exposure_ev = 0.0
    elif exposure_ev < 0:
        darkened = ImageEnhance.Brightness(working_img).enhance(2 ** (exposure_ev / 2.2))
        pixels = np.asarray(darkened, dtype=np.float32)
    else:
        brightened = adjust_exposure(working_img, exposure_ev)
        pixels = np.asarray(brightened, dtype=np.float32)

    if cloud > 0 and not plan.relights_scene:
        gray = pixels @ LUMA_WEIGHTS
        saturation = 1.0 - 0.30 * cloud
        pixels = (pixels * saturation + gray[..., None] * (1.0 - saturation)) * (1.0 - 0.12 * cloud)

    if night_to_day:
        sky_status = "no_sky"
        if sky_alpha.max() >= 0.15:
            pixels = _grade_daytime_sky_halo_free(pixels, source_pixels, sky_alpha, cloud)
            sky_coverage = _sky_coverage_percent(sky_alpha)
            sky_status = "applied"
    elif plan.day_to_night:
        sky_status = "applied" if sky_alpha.max() >= 0.15 else "no_sky"
        sky_coverage = _sky_coverage_percent(sky_alpha)
    elif plan.heavy_day_weather and sky_alpha.max() >= 0.15:
        pixels = _grade_overcast_weather_sky(pixels, sky_alpha, w)
        sky_coverage = _sky_coverage_percent(sky_alpha)
        sky_status = "weather_overcast_applied"

    if plan.snow_cover:
        pixels = _winter_prior(pixels, w, disparity, seg, sky_alpha, protected_boxes)

    rain_prior = "off"
    if for_diffusion and plan.rain_prior:
        pixels, wet_road = _rain_prior(pixels, w, seg, protected_boxes)
        rain_prior = "grade+wet_road" if wet_road else "grade"

    rows = np.linspace(0, 1, img.height, dtype=np.float32)[:, None]
    wetness = float(np.clip(w.wetness, 0, 100) / 100.0)
    wet_darkening = wetness > 0 and not for_diffusion  # preview only: diffusion paints wet roads itself
    if wet_darkening:
        foreground = np.clip((rows - 0.45) / 0.55, 0, 1)
        pixels *= (1.0 - 0.22 * wetness * foreground)[..., None]

    info = PreconditionInfo(
        target_timeofday=target_time,
        source_timeofday=plan.source_time,
        exposure_ev=exposure_ev,
        sky_status=sky_status,
        sky_coverage_percent=sky_coverage,
        relighting=relighting,
        shadow_cleanup=night_to_day,
        wet_darkening=wet_darkening,
        rain_prior=rain_prior,
    )
    return Precondition(
        image=Image.fromarray(np.clip(np.rint(pixels), 0, 255).astype(np.uint8)),
        info=info,
        masks=SceneMasks(working_img, halo_mask, sky_alpha, seg),
        plan=plan,
    )
