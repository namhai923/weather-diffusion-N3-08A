"""Review metrics for geometry, detector retention and CLIP image similarity."""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import VALID_TIMEOFDAYS, VALID_WEATHERS
from .exporter import sanitize_filename_token
from .metrics import compute_edge_consistency_f1
from .prompt_generator import TIME_DESCRIPTIONS, WEATHER_DESCRIPTIONS, PromptPair

Box = tuple[float, float, float, float]
COCO_CLASSES = {
    name: name
    for name in (
        "person",
        "car",
        "truck",
        "bus",
        "train",
        "motorcycle",
        "bicycle",
        "traffic light",
    )
}
COCO_CLASSES.update({"pedestrian": "person", "motor": "motorcycle", "bike": "bicycle"})


def label_box(label: dict[str, Any], size: tuple[int, int]) -> Box | None:
    raw = label.get("box2d")
    if not isinstance(raw, dict):
        return None
    try:
        coords = tuple(float(raw[key]) for key in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(value) for value in coords):
        return None
    x1, y1, x2, y2 = coords
    width, height = size
    box = (max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2))
    return box if box[2] > box[0] and box[3] > box[1] else None


def is_small(box: Box) -> bool:
    return box[2] - box[0] < 96 and box[3] - box[1] < 96


def _iou(a: Box, b: Box) -> float:
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0,
        min(a[3], b[3]) - max(a[1], b[1]),
    )
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area - overlap) if overlap else 0.0


def retention(
    ground_truth: list[tuple[str, Box]],
    detections: list[tuple[str, Box]],
) -> dict[str, int | float | None]:
    """Match GT and detections by class and IoU ≥ 0.5 with unique detections."""
    eligible = [(name, box) for name, box in ground_truth if name in COCO_CLASSES]
    pairs = []
    for i, (category, gt_box) in enumerate(eligible):
        for j, (detected, detected_box) in enumerate(detections):
            if COCO_CLASSES[category] == detected:
                score = _iou(gt_box, detected_box)
                if score >= 0.5:
                    pairs.append((score, i, j))

    # Assign detections with augmenting paths to maximize the number of matched GT.
    edges: dict[int, list[int]] = {}
    for _, i, j in sorted(pairs, reverse=True):
        edges.setdefault(i, []).append(j)
    owners: dict[int, int] = {}

    def match(i: int, seen: set[int]) -> bool:
        for j in edges.get(i, []):
            if j in seen:
                continue
            seen.add(j)
            if j not in owners or match(owners[j], seen):
                owners[j] = i
                return True
        return False

    for i in sorted(edges, key=lambda index: not is_small(eligible[index][1])):
        match(i, set())
    small_count = sum(is_small(box) for _, box in eligible)
    small_matched = sum(is_small(eligible[i][1]) for i in owners.values())
    return {
        "supported_boxes": len(eligible),
        "matched_boxes": len(owners),
        "kept_rate": len(owners) / len(eligible) if eligible else None,
        "small_boxes": small_count,
        "small_kept_rate": small_matched / small_count if small_count else None,
    }


@lru_cache(maxsize=2)
def _load_detector(weights: str) -> Any:
    from ultralytics import YOLO

    return YOLO(weights)


@lru_cache(maxsize=2)
def _load_clip(model_id: str, device: str) -> tuple[Any, Any]:
    from transformers import CLIPModel, CLIPProcessor

    return CLIPProcessor.from_pretrained(model_id), CLIPModel.from_pretrained(model_id).to(
        device
    ).eval()


def _weather_pair(prompts: PromptPair) -> tuple[str, str] | None:
    attrs = (
        (prompts.source_time, prompts.target_time, VALID_TIMEOFDAYS, TIME_DESCRIPTIONS),
        (prompts.source_weather, prompts.target_weather, VALID_WEATHERS, WEATHER_DESCRIPTIONS),
    )
    changed = [
        (old, new, descriptions)
        for old, new, valid, descriptions in attrs
        if old != new and old in valid
    ]
    if not changed or any(old != new and old not in valid for old, new, valid, _ in attrs):
        return None
    before = ", ".join(descriptions[old] for old, _, descriptions in changed)
    after = ", ".join(descriptions[new] for _, new, descriptions in changed)
    return f"a dashcam photo {before}", f"a dashcam photo {after}"


def evaluate(
    source: Image.Image,
    before_physics: Image.Image,
    output: Image.Image,
    labels: list[dict[str, Any]],
    prompts: PromptPair,
) -> dict[str, Any]:
    valid = [(label, box) for label in labels if (box := label_box(label, source.size)) is not None]
    result: dict[str, Any] = {
        "edge_f1": compute_edge_consistency_f1(
            source, before_physics, [label for label, _ in valid]
        ),
        "labeled_objects": len(labels),
        "valid_boxes": len(valid),
        "clip_pairwise": None,
        "detector": None,
        "gate": "review",
        "notes": [],
        "thresholds": {"kept_rate": 0.7, "clip_margin_gt": 0, "iou": 0.5},
    }
    weights, clip_id = os.getenv("BDD_YOLO_WEIGHTS"), os.getenv("BDD_CLIP_MODEL")
    device = os.getenv("BDD_QA_DEVICE", "cpu")
    if weights and valid:
        try:
            prediction = _load_detector(weights).predict(
                before_physics,
                conf=0.25,
                imgsz=1280,
                device=device,
                verbose=False,
            )[0]
            detections = [
                (prediction.names[int(class_id)], tuple(coords))
                for class_id, coords in zip(
                    prediction.boxes.cls.cpu().tolist(), prediction.boxes.xyxy.cpu().tolist()
                )
            ]
            gt = [(str(label.get("category", "")).lower(), box) for label, box in valid]
            result["detector"] = retention(gt, detections)
        except Exception as exc:
            result["notes"].append(f"YOLO: {exc}")
    pair = _weather_pair(prompts)
    if clip_id and pair:
        try:
            import torch

            processor, model = _load_clip(clip_id, device)
            inputs = processor(
                images=output, text=list(pair), padding=True, return_tensors="pt"
            ).to(device)
            with torch.inference_mode():
                scores = model(**inputs).logits_per_image[0].cpu().tolist()
            result["clip_pairwise"] = {
                "source_prompt": pair[0],
                "target_prompt": pair[1],
                "margin": scores[1] - scores[0],
                "pass": scores[1] > scores[0],
            }
        except Exception as exc:
            result["notes"].append(f"CLIP: {exc}")

    result["models"] = {"yolo": weights, "clip": clip_id}
    detector = result["detector"] or {}
    kept, clip_pair = detector.get("kept_rate"), result["clip_pairwise"]
    only_supported_boxes = detector.get("supported_boxes") == len(labels) and all(
        not any(label.get(key) for key in ("poly2d", "box3d", "rle", "graph")) for label in labels
    )
    if (kept is not None and kept < 0.7) or (clip_pair is not None and not clip_pair["pass"]):
        result["gate"] = "fail"
    elif kept is not None and clip_pair is not None and only_supported_boxes:
        result["gate"] = "pass"
    return result


def group_kid(reference: Path, run_folder: Path, items: list[dict[str, Any]]) -> dict[str, Any]:
    """Estimate unbiased polynomial MMD for each target group using CLIP embeddings."""
    import torch

    if not reference.is_dir():
        raise ValueError(f"Không tìm thấy thư mục ảnh BDD100K tham chiếu: {reference}")
    groups: dict[str, list[Path]] = {}
    for item in items:
        target = item["target"]
        group = "_".join(sanitize_filename_token(target[key]) for key in ("timeofday", "weather"))
        groups.setdefault(group, []).append(run_folder / item["folder"] / item["output_name"])

    device = os.getenv("BDD_QA_DEVICE", "cpu")
    clip_id = os.getenv("BDD_CLIP_MODEL", "openai/clip-vit-base-patch32")

    def features(paths: list[Path]) -> np.ndarray:
        processor, model = _load_clip(clip_id, device)
        batches = []
        for i in range(0, len(paths), 12):
            batch = []
            for path in paths[i : i + 12]:
                with Image.open(path) as img:
                    batch.append(img.convert("RGB"))
            inputs = processor(images=batch, return_tensors="pt").to(device)
            with torch.inference_mode():
                output = model.get_image_features(**inputs)
                output = getattr(output, "pooler_output", output)
            batches.append(output.detach().cpu().numpy().astype(np.float64))
        return np.concatenate(batches)

    scores = {}
    for group, generated in groups.items():
        folder = reference / group
        real = sorted(
            path
            for path in folder.glob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        score = None
        if len(generated) >= 2 and len(real) >= 2:
            estimates, baseline = features(generated), features(real)
            m, n = len(estimates), len(baseline)
            scale = estimates.shape[1]
            gg = (1 + estimates @ estimates.T / scale) ** 3
            rr = (1 + baseline @ baseline.T / scale) ** 3
            gr = (1 + estimates @ baseline.T / scale) ** 3
            gap = (
                (gg.sum() - np.trace(gg)) / (m * (m - 1))
                + (rr.sum() - np.trace(rr)) / (n * (n - 1))
                - 2 * gr.mean()
            )
            score = round(float(gap) * 1000, 4)
        scores[group] = {"generated": len(generated), "real": len(real), "kid_x1000": score}
    measured = [group["kid_x1000"] for group in scores.values() if group["kid_x1000"] is not None]
    return {
        "kid_x1000": round(float(np.mean(measured)), 4) if measured else None,
        "kid_groups": scores,
        "kid_clip_model": clip_id,
    }
