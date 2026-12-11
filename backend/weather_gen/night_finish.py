"""Remove night bloom without moving the visible light sources."""

import cv2
import numpy as np

from .boxes import box_slices
from .imaging import LUMA_WEIGHTS


def _signal_patch(source, styled, box, light_color):
    h, w = source.shape[:2]
    rows, cols = box
    length = min(rows.stop - rows.start, cols.stop - cols.start)
    if length < 5:
        return
    pad = max(5, round(length * 1.75))
    y0, y1 = max(0, rows.start - pad), min(h, rows.stop + pad)
    x0, x1 = max(0, cols.start - pad), min(w, cols.stop + pad)
    region = np.s_[y0:y1, x0:x1]
    bounds = np.s_[rows.start-y0:rows.stop-y0, cols.start-x0:cols.stop-x0]
    raw = source[region]
    patch = styled[region]
    peaks = cv2.GaussianBlur(raw.max(axis=2), (0, 0), 0.9)
    roi = peaks[bounds]
    peak = float(roi.max())
    floor = float(np.median(peaks))
    if peak < 105 or peak - floor < 40:
        return
    # The saturated center locates the observed lens. Low-frequency bloom is much wider.
    core_y, core_x = np.unravel_index(int(roi.argmax()), roi.shape)
    core = roi >= floor + 0.80 * (peak - floor)
    core_labels = cv2.connectedComponents(core.astype(np.uint8))[1]
    core = core_labels == core_labels[core_y, core_x]
    core_radius = float(np.clip(np.sqrt(core.sum() / np.pi), 1.1, length * 0.28))
    core_y += rows.start - y0
    core_x += cols.start - x0
    y, x = np.ogrid[:patch.shape[0], :patch.shape[1]]
    distance = np.hypot(x - core_x, y - core_y)
    reach = max(core_radius * 3.2, length * 1.04)
    ring = (distance > reach) & (distance < reach * 1.4)
    if np.count_nonzero(ring) < 12:
        return
    ambient = np.median(patch[ring], axis=0)
    lamp_map = np.exp(-0.5 * (distance / max(core_radius, 1.0))**2)
    halo_map = np.clip(1 - distance / reach, 0, 1)**1.4
    # Replace only the smooth color cast. Keep housing edges and pole texture from the target.
    smooth = cv2.GaussianBlur(patch, (0, 0), max(2.0, core_radius * 1.6))
    raw_peak = raw[core_y, core_x]
    raw_chroma = raw_peak - float(raw_peak @ LUMA_WEIGHTS)
    lens = np.clip(184 + raw_chroma * 0.85, 0, 250)
    # A clipped center can look white. Use the observed signal state to retain some color.
    colors = {"green": (84, 220, 173), "red": (242, 97, 75), "yellow": (247, 185, 71)}
    if light_color in colors:
        lens = 0.65 * lens + 0.35 * np.array(colors[light_color], dtype=np.float32)
    corrected_base = ambient + lamp_map[..., None] * (lens - ambient)
    return region, 0.91 * halo_map[..., None] * (corrected_base - smooth)


def suppress_signal_bloom(source: np.ndarray, styled: np.ndarray, labels) -> tuple[np.ndarray, int]:
    """Relight the lens and reduce the surrounding glow using an ambient estimate."""
    correction = np.zeros_like(styled)
    count = 0
    for label in labels:
        if not isinstance(label, dict):
            continue
        if str(label.get("category", "")).strip().lower().replace("_", " ") != "traffic light":
            continue
        box = box_slices(label, source.shape)
        if box is None:
            continue
        color = (label.get("attributes") or {}).get("trafficLightColor")
        patch = _signal_patch(source, styled, box, color)
        if patch is not None:
            region, delta = patch
            # Nearby labels can overlap. Keep the correction with the larger magnitude.
            previous = correction[region]
            selected = np.linalg.norm(delta, axis=2) > np.linalg.norm(previous, axis=2)
            previous[selected] = delta[selected]
            count += 1
    return np.clip(styled + correction, 0, 255), count

