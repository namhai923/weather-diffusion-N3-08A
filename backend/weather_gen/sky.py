"""Sky matte: a soft, halo-free sky mask from the SegFormer sky margin, colour and depth."""

from math import ceil, floor
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from .boxes import box_slices
from .imaging import LUMA_WEIGHTS, adjust_exposure
from .segmentation import SceneSegmentation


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


def sky_mask(
    img: Image.Image,
    protected_boxes,
    *,
    region=None,
    daylight_source: bool = False,
    disparity: Optional[np.ndarray] = None,
    seg: SceneSegmentation,
    lamp_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute a tight, hole-free, edge-snapped sky matte with less black halo rings around towers/trees.
    seg: the segmentation of img (Models.segmentation.segment)."""
    h, w = img.height, img.width
    if region is not None:
        left, top, right, bottom = sky_region_bounds(img.size, region)
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[top:bottom, left:right] = 1
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        return np.clip(distance / max(3.0, h / 36.0), 0, 1)

    sky_margin = seg.sky_margin
    obs_prob = seg.obstacle_prob

    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    luma = rgb @ LUMA_WEIGHTS

    if daylight_source:
        cand = ((sky_margin > 0.28) & (obs_prob < 0.32)).astype(np.uint8)
        if not seg.available and disparity is not None:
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
        cand[bright_struct | seg_obs] = 0
        if lamp_mask is not None and lamp_mask.any():
            # A removed lamp can still leave a bright hole. Extend nearby sky into
            # the cleaned area only where segmentation also supports sky.
            radius = max(4, round(min(h, w) / 36))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
            near_sky = cv2.dilate(cand, kernel) > 0
            sky_support = (sky_margin > 0.25) | (near_sky & (sky_margin > 0))
            lamp_sky = (lamp_mask > 0) & sky_support & (obs_prob < 0.28)
            cand[lamp_sky] = 1
        cand[int(h * 0.52) :] = 0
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
        region = box_slices(box, sky_bin.shape, pad=2)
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
