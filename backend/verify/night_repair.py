"""Reconstruct vehicle contrast in missed night-to-day crops and verify the result."""

from collections.abc import Callable, Sequence

import cv2
import numpy as np
from PIL import Image

from weather_gen.boxes import box_slices
from weather_gen.imaging import LUMA_WEIGHTS

from .check import Verification

_VEHICLES = {"car", "truck", "bus"}


def _vehicle_patch(source, daylight, label):
    box = box_slices(label, source.shape)
    if box is None:
        return None
    y, x = box
    length = min(y.stop - y.start, x.stop - x.start)
    if length < 12:
        return None

    pad = max(4, round(length * 0.22))
    region = box_slices(label, source.shape, pad=pad)
    rows, cols = region
    raw = source[region] @ LUMA_WEIGHTS
    current = daylight[region]
    luminance = current @ LUMA_WEIGHTS

    # Compress clipped lights with a log curve and center it on the daylight crop exposure.
    log_light = np.log1p(raw / 10)
    dark, middle, bright = np.percentile(log_light, (20, 50, 85))
    if bright - dark < 0.19:
        return None
    scale = min(72, 65 / max(0.5, bright - dark))
    remapped = np.median(luminance) + np.clip((log_light - middle) * scale, -56, 58)

    yy, xx = np.ogrid[rows.start : rows.stop, cols.start : cols.stop]
    distance = np.hypot(
        np.maximum(np.maximum(y.start - yy, yy - y.stop), 0),
        np.maximum(np.maximum(x.start - xx, xx - x.stop), 0),
    )
    alpha = np.clip(1 - distance / pad, 0, 1)
    alpha = cv2.GaussianBlur(alpha * alpha * (3 - 2 * alpha), (0, 0), 2)
    alpha *= np.clip((pad - distance) / 2, 0, 1)
    # Change luminance only. Material colors and shading remain anchored to the daylight image.
    difference = np.clip(0.86 * np.clip(remapped - luminance, -78, 78), -75, 75)
    return region, (alpha * difference)[..., None]


def _keep_candidate(before: Verification, after: Verification, targets: set[int]) -> bool:
    already_kept = {obj.index for obj in before.objects if obj.kept}
    now_kept = {obj.index for obj in after.objects if obj.kept}
    return (
        already_kept <= now_kept
        and bool(targets & (now_kept - already_kept))
        and after.invented <= before.invented
        and after.weather_ok is not False
    )


def repair_night_vehicles(
    original: Image.Image,
    daytime: Image.Image,
    labels: Sequence[dict],
    verify: Callable[[Image.Image], Verification],
) -> tuple[Image.Image, Verification, tuple[int, ...]]:
    """Use source-supported, unoccluded vehicles only and keep the initial E on failure."""
    baseline = verify(daytime)
    missing = {
        obj.index
        for obj in baseline.objects
        if not obj.kept
        and obj.category in _VEHICLES
        and obj.index < len(labels)
        and not (labels[obj.index].get("attributes") or {}).get("occluded", False)
    }
    if not missing:
        return daytime, baseline, ()

    source = np.asarray(original, dtype=np.float32)
    daylight = np.asarray(daytime, dtype=np.float32)
    patches = {}
    for index in sorted(missing):
        patch = _vehicle_patch(source, daylight, labels[index])
        if patch is not None:
            patches[index] = patch
    if not patches:
        return daytime, baseline, ()

    def apply(image, selections):
        array = np.asarray(image, dtype=np.float32).copy()
        for index in selections:
            area, delta = patches[index]
            array[area] += delta
        return Image.fromarray(np.rint(np.clip(array, 0, 255)).astype(np.uint8))

    # Try the batch first. When one crop harms another detection, verify each crop separately.
    candidate = apply(daytime, patches)
    checked = verify(candidate)
    if _keep_candidate(baseline, checked, missing):
        return candidate, checked, tuple(patches)
    if len(patches) == 1:
        return daytime, baseline, ()

    accepted = []
    for index in patches:
        if any(obj.index == index and obj.kept for obj in baseline.objects):
            continue
        candidate = apply(daytime, (index,))
        checked = verify(candidate)
        if _keep_candidate(baseline, checked, {index}):
            daytime, baseline = candidate, checked
            accepted.append(index)
    return daytime, baseline, tuple(accepted)


def polish_night_scene(
    original: Image.Image,
    daytime: Image.Image,
    labels: Sequence[dict],
    baseline: Verification,
    verify: Callable[[Image.Image], Verification],
    photo_score: Callable[[Image.Image], float],
) -> tuple[Image.Image, Verification, str]:
    """Preserve verified objects, layout agreement and photographic appearance."""
    from weather_gen.night_scene import finish_night_scene, night_foreground_only

    polished = finish_night_scene(original, daytime, labels)
    already_kept = {obj.index for obj in baseline.objects if obj.kept}
    photo_floor = photo_score(daytime) - 0.03
    for mode, strength in (
        ("full", 1.0),
        ("full", 0.75),
        ("full", 0.5),
        ("foreground", 1.0),
        ("full", 0.25),
    ):
        if mode == "foreground":
            candidate = night_foreground_only(daytime, polished)
        else:
            candidate = Image.blend(daytime, polished, strength)
        checked = verify(candidate)
        now_kept = {obj.index for obj in checked.objects if obj.kept}
        if (
            already_kept <= now_kept
            and checked.invented <= baseline.invented
            and checked.weather_ok is not False
            and checked.layout_ssim >= baseline.layout_ssim + 0.001
            and photo_score(candidate) >= photo_floor
        ):
            return candidate, checked, f"{mode}:{strength}"
    return daytime, baseline, "off"
