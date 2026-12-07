"""Box matching for the label check: IoU, class-aware Hungarian matching and object sizes."""

from typing import Sequence

import numpy as np

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in source pixels

# BDD100K categories (2018 and 2020 label formats) -> COCO class names of the detector.
# Categories missing here (traffic sign, lane, drivable area) cannot be checked by a COCO
# detector and are left out of the kept rate.
BDD_TO_COCO = {
    "car": "car",
    "bus": "bus",
    "truck": "truck",
    "train": "train",
    "person": "person",
    "pedestrian": "person",
    "rider": "person",
    "bike": "bicycle",
    "bicycle": "bicycle",
    "motor": "motorcycle",
    "motorcycle": "motorcycle",
    "traffic light": "traffic light",
}
CHECKED_CLASSES = frozenset(BDD_TO_COCO.values())

# COCO size buckets by box area in source pixels
SMALL_MAX_AREA = 32**2
LARGE_MIN_AREA = 96**2


def size_bucket(box: Box) -> str:
    """Size bucket of a box: "small" (< 32x32 px), "medium" or "large" (>= 96x96 px)."""
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    if area < SMALL_MAX_AREA:
        return "small"
    return "large" if area >= LARGE_MIN_AREA else "medium"


def iou_matrix(a: Sequence[Box], b: Sequence[Box]) -> np.ndarray:
    """IoU of every box in a with every box in b, shape (len(a), len(b))."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)[:, None, :]
    b = np.asarray(b, dtype=np.float64)[None, :, :]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def match(
    a_boxes: Sequence[Box],
    a_classes: Sequence[str],
    b_boxes: Sequence[Box],
    b_classes: Sequence[str],
    min_iou: float = 0.5,
) -> list[tuple[int, int, float]]:
    """One-to-one matches (i, j, iou) between a and b: Hungarian assignment on 1 - IoU, with
    pairs of different classes impossible and only pairs with IoU >= min_iou kept."""
    from scipy.optimize import linear_sum_assignment

    iou = iou_matrix(a_boxes, b_boxes)
    if not iou.size:
        return []
    same_class = (
        np.asarray(a_classes, dtype=object)[:, None] == np.asarray(b_classes, dtype=object)[None, :]
    )
    iou = np.where(same_class, iou, 0.0)
    rows, cols = linear_sum_assignment(1.0 - iou)
    return [
        (int(i), int(j), float(iou[i, j]))
        for i, j in zip(rows, cols, strict=True)
        if iou[i, j] >= min_iou
    ]
