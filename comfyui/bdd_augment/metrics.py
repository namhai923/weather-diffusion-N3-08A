"""N3-08A Pilot evaluation metrics: throughput, geometric edge preservation, and QA review."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class SampleMetric:
    """Per-image inference timing and structural consistency metrics."""

    output_name: str
    source_name: str
    elapsed_seconds: float
    num_labels: int
    edge_consistency_f1: float
    review_status: str = "pending"  # "approved", "rejected", or "pending"


def compute_edge_consistency_f1(
    source_image: Image.Image,
    augmented_image: Image.Image,
    labels: list[dict[str, Any]] | None = None,
    canny_low: int = 100,
    canny_high: int = 200,
    tolerance_px: int = 2,
) -> float:
    """Compute dilated Canny edge F1 overlap between source and augmented images.

    When ``labels`` contain ``box2d`` regions, evaluates alignment strictly across
    labeled object regions; otherwise evaluates across the full frame.
    """
    src_rgb = np.asarray(source_image.convert("RGB"), dtype=np.uint8)
    aug_rgb = np.asarray(
        augmented_image.convert("RGB").resize(source_image.size, Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )

    src_edges = cv2.Canny(cv2.cvtColor(src_rgb, cv2.COLOR_RGB2GRAY), canny_low, canny_high) > 0
    aug_edges = cv2.Canny(cv2.cvtColor(aug_rgb, cv2.COLOR_RGB2GRAY), canny_low, canny_high) > 0

    height, width = src_edges.shape
    mask = np.zeros((height, width), dtype=bool)
    has_box = False

    for lbl in labels or []:
        box = lbl.get("box2d") if isinstance(lbl, dict) else None
        if not isinstance(box, dict):
            continue
        x1 = max(0, min(width, int(round(float(box["x1"])))))
        y1 = max(0, min(height, int(round(float(box["y1"])))))
        x2 = max(0, min(width, int(round(float(box["x2"])))))
        y2 = max(0, min(height, int(round(float(box["y2"])))))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True
            has_box = True

    if not has_box:
        mask[:, :] = True

    src_roi = src_edges & mask
    aug_roi = aug_edges & mask

    src_count = int(src_roi.sum())
    aug_count = int(aug_roi.sum())
    if src_count == 0 and aug_count == 0:
        return 1.0
    if src_count == 0 or aug_count == 0:
        return 0.0

    ksize = max(1, 2 * tolerance_px + 1)
    kernel = np.ones((ksize, ksize), dtype=np.uint8)
    src_dilated = cv2.dilate(src_roi.astype(np.uint8), kernel) > 0
    aug_dilated = cv2.dilate(aug_roi.astype(np.uint8), kernel) > 0

    recall = float((src_roi & aug_dilated).sum()) / src_count
    precision = float((aug_roi & src_dilated).sum()) / aug_count
    if recall + precision == 0.0:
        return 0.0
    return round(2.0 * precision * recall / (precision + recall), 4)


def build_pilot_report(
    sample_metrics: list[SampleMetric],
    total_elapsed_seconds: float,
    baseline_images_per_hour: float = 15.0,
) -> dict[str, Any]:
    """Build the N3-08A pilot KPI summary comparing baseline vs automated throughput."""
    total_images = len(sample_metrics)
    total_boxes = sum(m.num_labels for m in sample_metrics)

    safe_elapsed = max(total_elapsed_seconds, 1e-6) if total_images > 0 else 0.0
    images_per_hour = (total_images / safe_elapsed * 3600.0) if total_images > 0 else 0.0
    boxes_per_hour = (total_boxes / safe_elapsed * 3600.0) if total_images > 0 else 0.0
    avg_seconds_per_image = (total_elapsed_seconds / total_images) if total_images > 0 else 0.0

    approved = sum(1 for m in sample_metrics if m.review_status == "approved")
    rejected = sum(1 for m in sample_metrics if m.review_status == "rejected")
    reviewed = approved + rejected
    pending = total_images - reviewed
    approval_rate_pct = (approved / reviewed * 100.0) if reviewed > 0 else None

    mean_edge_f1 = (
        sum(m.edge_consistency_f1 for m in sample_metrics) / total_images
        if total_images > 0
        else 0.0
    )

    speedup_vs_baseline = (
        images_per_hour / baseline_images_per_hour
        if baseline_images_per_hour > 0 and total_images > 0
        else 0.0
    )

    return {
        "task_code": "N3-08A",
        "summary": {
            "total_augmented_images": total_images,
            "total_preserved_labels": total_boxes,
            "total_elapsed_seconds": round(total_elapsed_seconds, 2),
            "avg_seconds_per_image": round(avg_seconds_per_image, 2),
            "pilot_images_per_hour": round(images_per_hour, 1),
            "pilot_labels_per_hour": round(boxes_per_hour, 1),
            "baseline_images_per_hour": baseline_images_per_hour,
            "throughput_speedup_x": round(speedup_vs_baseline, 2),
            "mean_edge_consistency_f1": round(mean_edge_f1, 4),
            "human_review": {
                "reviewed_count": reviewed,
                "approved_count": approved,
                "rejected_count": rejected,
                "pending_count": pending,
                "label_preservation_rate_pct": (
                    round(approval_rate_pct, 2) if approval_rate_pct is not None else None
                ),
            },
        },
        "samples": [asdict(m) for m in sample_metrics],
    }


def save_pilot_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Write ``pilot_report.json`` cleanly to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def export_approved_labels(
    augmented_records: list[dict[str, Any]],
    approved_names: set[str],
    output_path: str | Path,
) -> Path:
    """Filter ``augmented_records`` down to human-approved images and write JSON."""
    approved = [rec for rec in augmented_records if rec.get("name") in approved_names]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(approved, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
