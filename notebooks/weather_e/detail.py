"""Compare the positions and orientations of traffic-sign edges after relighting."""

import cv2
import numpy as np
from PIL import Image

from weather_gen.boxes import box_slices

_TRAFFIC_CONTROL = {"traffic sign", "traffic light"}


def _gradients(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), 0.65)
    return np.stack((cv2.Sobel(gray, -1, 1, 0), cv2.Sobel(gray, -1, 0, 1)), axis=-1)


def traffic_control_edges(source: Image.Image, generated: Image.Image, labels) -> dict:
    """Average aligned gradient correlation, independent of brightness and contrast."""
    source_edges, generated_edges = _gradients(source), _gradients(generated)
    scores = []
    for label in labels:
        category = str(label.get("category", "")).strip().lower().replace("_", " ")
        if category not in _TRAFFIC_CONTROL:
            continue
        region = box_slices(label, source_edges.shape, pad=1)
        if region is None:
            continue
        a = source_edges[region]
        b = generated_edges[region]
        source_energy = np.linalg.norm(a)
        if source_energy <= 1:
            continue
        energy = source_energy * np.linalg.norm(b)
        scores.append(float(np.clip(np.sum(a * b) / energy, 0, 1)) if energy > 1 else 0.0)
    return {
        "traffic_edges": float(np.mean(scores)) if scores else None,
        "traffic_boxes": len(scores),
    }
