"""Reconstruct visible dashcam foreground detail under daylight exposure."""

import cv2
import numpy as np
from PIL import Image

from weather_gen.boxes import box_slices
from weather_gen.imaging import LUMA_WEIGHTS


def _blur(values: np.ndarray, radius: float) -> np.ndarray:
    return cv2.GaussianBlur(values, (0, 0), radius)


def _ramp(values: np.ndarray, start: float, end: float) -> np.ndarray:
    t = np.clip((values - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


def _object_support(shape, labels, scale):
    support = np.zeros(shape, dtype=np.float32)
    for label in labels:
        region = box_slices(label, shape)
        if region is None:
            continue
        rows, cols = region
        span = max(rows.stop - rows.start, cols.stop - cols.start)
        pad = round(np.clip(0.24 * span, 12 * scale, 33 * scale))
        support[box_slices(label, shape, pad=pad)] = 1
    return _blur(support, max(1.0, 4 * scale))


def finish_night_scene(source: Image.Image, daylight: Image.Image, labels) -> Image.Image:
    """Reduce spill from old lights and restore road markings from visible source signals."""
    raw_rgb = np.asarray(source.convert("RGB"), dtype=np.float32)
    day_rgb = np.asarray(daylight.convert("RGB"), dtype=np.float32)
    raw = raw_rgb @ LUMA_WEIGHTS
    day = day_rgb @ LUMA_WEIGHTS
    chroma = day_rgb - day[..., None]
    height, width = day.shape
    scale = min(height, width) / 720

    # Use only source-observed lights to locate spill. Keep the bright optical cores.
    peak = raw_rgb.max(axis=2)
    local_peak = _blur(peak, max(2.0, 13 * scale))
    hotspot = _ramp(peak, 130, 230) * _ramp(peak - local_peak, 25, 95)
    size = max(3, 2 * round(13 * scale) + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    footprint = cv2.dilate(hotspot, kernel)
    halo = np.clip(1.6 * _blur(footprint, max(2.0, 13 * scale)), 0, 1)
    halo *= 1 - 0.64 * _ramp(hotspot, 0.15, 0.90)
    nearby_color = _blur(chroma, max(3.0, 28 * scale))
    chroma += 0.67 * halo[..., None] * (0.46 * nearby_color - chroma)
    smooth = _blur(day, max(1.0, 6 * scale))
    ambient = _blur(day, max(3.0, 23 * scale))
    day -= 1.15 * halo * np.maximum(smooth - ambient, 0)

    # Blend observed markings and asphalt texture into the exposure already set by E.
    # The foreground ramp avoids injecting noise into unobserved sky and background.
    rows = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    foreground = _ramp(rows, 0.49, 0.75)
    visible = _ramp(_blur(raw, max(0.8, 2 * scale)), 10, 27)
    without_light = 1 - 0.90 * _blur(footprint, max(1.0, 7 * scale))
    log_light = np.log1p(raw / 15)
    middle = _blur(log_light, max(2.0, 20 * scale))
    lower = _blur(log_light, max(4.0, 47 * scale))
    detail = np.clip(76 * (log_light - middle) + 52 * (middle - lower), -69, 82)
    day_base = _blur(day, max(2.0, 20 * scale))
    gain = 0.82 * foreground * visible * without_light
    day += gain * np.clip(day_base + detail - day, -85, 75)
    chroma *= 1 - 0.24 * gain[..., None]

    # Vehicle and signal restoration has its own local logic. Preserve their surroundings here.
    weight = 1 - _object_support(day.shape, labels, scale)
    result = day_rgb + weight[..., None] * (day[..., None] + chroma - day_rgb)
    return Image.fromarray(np.rint(np.clip(result, 0, 255)).astype(np.uint8))


def night_foreground_only(daylight: Image.Image, polished: Image.Image) -> Image.Image:
    """Keep the sky and traffic region while transferring the foreground correction."""
    rows = np.linspace(0, 1, daylight.height, dtype=np.float32)[:, None]
    mask = (255 * _ramp(rows, 0.57, 0.73)).round().astype(np.uint8)
    alpha = Image.fromarray(np.broadcast_to(mask, (daylight.height, daylight.width)).copy())
    return Image.composite(polished, daylight, alpha)
