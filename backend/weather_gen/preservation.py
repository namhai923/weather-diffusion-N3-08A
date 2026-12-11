"""Relight source structure in the generated scene: the generator's last step."""

import cv2
import numpy as np
from PIL import Image

from .boxes import box_slices
from .imaging import LUMA_WEIGHTS
from .night_finish import suppress_signal_bloom
from .plan import EditPlan


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma)


def _box_weights(shape: tuple[int, int], boxes) -> tuple[np.ndarray, int]:
    small = np.zeros(shape, dtype=np.float32)
    large = np.zeros_like(small)
    count = 0
    for box in boxes:
        region = box_slices(box, shape)
        if region is None:
            continue
        rows, cols = region
        category = box.get("category", "") if isinstance(box, dict) else ""
        control = str(category).strip().lower().replace("_", " ") in ("traffic sign", "traffic light")
        area = (rows.stop - rows.start) * (cols.stop - cols.start)
        if control or area < 32**2:
            small[region] = 1.0
        else:
            large[region] = 0.65
        count += 1
    return np.maximum(_blur(small, 1.1), _blur(large, 2.3)), count


def _finish_lighting(styled: np.ndarray, source: np.ndarray, plan: EditPlan) -> np.ndarray:
    """Polish daytime curves, suppressing halos inherited from the night input."""
    w = plan.weather
    luma = styled @ LUMA_WEIGHTS
    chroma = styled - luma[..., None]

    if plan.night_to_day:
        hot = source.max(axis=2)
        hotspot = np.clip((hot - _blur(hot, 11) - 27) / 95, 0, 1) * np.clip((hot - 95) / 125, 0, 1)
        halo = _blur(cv2.dilate(hotspot, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))), 8)
        local_chroma = _blur(chroma, 16)
        chroma += 0.78 * halo[..., None] * (local_chroma - chroma)
        # Lower the soft bloom around lamps while keeping the light cores.
        bloom = np.maximum(_blur(luma, 3) - _blur(luma, 15), 0)
        luma -= 0.85 * halo * bloom
        # A small contrast curve reduces the washed-out appearance without clipping shadows.
        luma += 12 * np.sin(2 * np.pi * (luma / 255 - 0.5))
    elif plan.target_time == "daytime" and w.cloudiness >= 70 and not plan.heavy_weather:
        # Diffuse light compresses highlights and reduces hard, sunny shadows.
        amount = np.clip((w.cloudiness - 65) / 30, 0, 1)
        luma += amount * (16 - 0.22 * luma)
        # Stronger desaturation of blue sky leaves the colors of ground objects readable.
        row = np.linspace(0, 1, luma.shape[0], dtype=np.float32)[:, None]
        blue = np.clip((styled[..., 2] - styled[..., 0] - 8) / 32, 0, 1)
        sky = _blur(blue * np.clip((0.64 - row) / 0.34, 0, 1), 6)
        chroma *= (1 - amount * (0.37 + 0.56 * sky))[..., None]
        luma += amount * 0.27 * sky * (182 - luma)
    elif plan.path == "day_to_dusk":
        # Hold the bright horizon while letting the daylight foreground fall into shadow.
        row = np.linspace(0, 1, luma.shape[0], dtype=np.float32)[:, None]
        luma *= 1 - (0.09 + 0.22 * row) * (1 - (luma / 255)**2)

    return luma[..., None] + chroma


def relight_details(
    source: Image.Image,
    generated: Image.Image,
    protected_boxes,
    *,
    plan: EditPlan,
) -> tuple[Image.Image, dict]:
    """Reconstruct aligned contours under the output's light and weather."""
    raw = np.asarray(source, dtype=np.float32)
    target = _finish_lighting(np.asarray(generated, dtype=np.float32), raw, plan)
    shape = raw.shape[:2]
    weights, count = _box_weights(shape, protected_boxes)
    src_luma = raw @ LUMA_WEIGHTS
    out_luma = target @ LUMA_WEIGHTS

    # Mid-scale residuals recover silhouettes, fine residuals recover characters and edges.
    src_fine_base = _blur(src_luma, 1.35)
    out_fine_base = _blur(out_luma, 1.35)
    src_base = _blur(src_luma, 5.5)
    out_base = _blur(out_luma, 5.5)
    src_fine = src_luma - src_fine_base
    src_mid = src_fine_base - src_base
    out_fine = out_luma - out_fine_base
    out_mid = out_fine_base - out_base
    source_signal = np.clip((np.abs(src_mid) + np.abs(src_fine) - 2) / 12, 0, 1)
    signal_mask = _blur(cv2.dilate(source_signal, np.ones((3, 3), dtype=np.uint8)), 1)
    # Guide unlabelled details only where the output already has nearby structure.
    aligned = np.clip((np.abs(out_mid) + np.abs(out_fine) - 2) / 10, 0, 1)
    weights = np.maximum(weights, 0.26 * aligned)
    contrast = np.clip((out_base + 24) / (src_base + 24), 0.18, 1.25)
    if plan.source_time == "night":
        # Avoid amplifying sensor noise in unlit shadows and original glare.
        visibility = np.clip((src_base - 7) / 35, 0, 1)
        contrast *= np.maximum(visibility, 0.6 * weights)
        contrast *= 1 - 0.45 * np.clip((raw.max(axis=2) - 155) / 100, 0, 1)

    fog = np.clip(plan.weather.fog_density / 100, 0, 1)
    weather_visibility = 1 - 0.68 * fog
    luma_delta = (0.78 * src_mid + 0.62 * src_fine) * contrast - (0.65 * out_mid + 0.12 * out_fine)
    if plan.night_to_day:
        # Match low-contrast object silhouettes at a wider scale, using only a capped residual.
        src_coarse = src_base - _blur(src_base, 13)
        out_coarse = out_base - _blur(out_base, 13)
        luma_delta += weights * np.clip(src_coarse * contrast - out_coarse, -20, 20) * 0.65
    luma_delta = np.clip(luma_delta, -40, 40)
    # Color boundaries carry sign identity. Transfer only spatial differences;
    # the generated local color cast, brightness and weather remain in the base.
    src_chroma = raw - src_luma[..., None]
    out_chroma = target - out_luma[..., None]
    chroma_delta = np.clip(
        (src_chroma - _blur(src_chroma, 4.0)) * contrast[..., None]
        - (out_chroma - _blur(out_chroma, 4.0)) * 0.35,
        -22, 22,
    )
    gain = (signal_mask * weights * weather_visibility)[..., None]
    output = target + gain * (luma_delta[..., None] + 0.55 * chroma_delta)
    stats = {"mode": "relight", "detail_box_count": count}
    if plan.night_to_day:
        output, stats["signals_relighted"] = suppress_signal_bloom(raw, output, protected_boxes)
    return Image.fromarray(np.rint(np.clip(output, 0, 255)).astype(np.uint8)), stats


def biggest_change(before: Image.Image, after: Image.Image, share: float = 0.2) -> tuple[int, int, int, int] | None:
    """The 16:9 window, `share` of the width, where the details changed most: (x1, y1, x2, y2).

    Compares the fine contrast, so a change of the overall light does not count. None when
    nothing changed enough to show, or the image is too small.
    """
    fine = []
    for image in (before, after):
        luma = np.asarray(image.convert("RGB"), dtype=np.float32) @ LUMA_WEIGHTS
        fine.append(luma - _blur(luma, 5.5))
    change = np.abs(fine[1] - fine[0])
    height, width = change.shape
    w = round(width * share)
    h = round(w * 9 / 16)
    if w < 32 or h >= height:
        return None
    total = cv2.integral(change)
    mean = (total[h:, w:] - total[:-h, w:] - total[h:, :-w] + total[:-h, :-w]) / (w * h)
    y, x = np.unravel_index(int(mean.argmax()), mean.shape)
    if mean[y, x] < 0.2:  # fog leaves only a faint change (0.5-1 without labels)
        return None
    return int(x), int(y), int(x) + w, int(y) + h
