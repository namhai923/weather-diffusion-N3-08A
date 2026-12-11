"""Recover labelled objects from daylight candidates and expose per-label evidence."""

from collections.abc import Sequence

import cv2
import numpy as np
from PIL import Image

from verify.adapters import Detection, Detector
from verify.check import layout_ssim
from verify.labels import GTBox
from verify.matching import match
from weather_gen.boxes import box_slices


def match_labels(boxes: Sequence[GTBox], detections: Sequence[Detection]) -> dict[int, float]:
    """Return the IoU of each one-to-one match of the correct class at IoU >= 0.5."""
    categories = [box.coco_class for box in boxes]
    pairs = match(
        [box.box for box in boxes],
        categories,
        [d.box for d in detections],
        [d.label for d in detections],
    )
    return {i: overlap for i, _, overlap in pairs}


def _daylight_patch(image: Image.Image, reference: Image.Image, labels, indices) -> Image.Image:
    mask = np.zeros((image.height, image.width), dtype=np.float32)
    for index in indices:
        region = box_slices(labels[index], mask.shape)
        if region is None:
            continue
        rows, cols = region
        span = max(rows.stop - rows.start, cols.stop - cols.start)
        mask[box_slices(labels[index], mask.shape, pad=round(np.clip(span * 0.25, 4, 26)))] = 1
    alpha = cv2.GaussianBlur(mask, (0, 0), 3.0)
    return Image.composite(reference, image, Image.fromarray(np.rint(255 * alpha).astype(np.uint8)))


def refine_night_labels(
    original: Image.Image,
    reference: Image.Image,
    generated: Image.Image,
    labels: Sequence[dict],
    boxes: Sequence[GTBox],
    detectors: Sequence[Detector],
    photo_score,
    is_daylight,
) -> tuple[Image.Image, dict]:
    """Keep verified class/position matches, using daylight pixels for local repair."""
    if len(labels) != len(boxes) or not detectors:
        raise ValueError("Night verification requires aligned labels and at least one detector.")
    originals = [match_labels(boxes, model.detect(original)) for model in detectors]
    refs = [match_labels(boxes, model.detect(reference)) for model in detectors]
    current = [match_labels(boxes, model.detect(generated)) for model in detectors]
    supported = [set(a) | set(b) for a, b in zip(originals, refs, strict=True)]
    # A label observed in both the source and D by the guard is the first priority.
    protected = set(originals[-1]) & set(refs[-1])

    def rank(matches):
        counts = [len(set(m) & s) for m, s in zip(matches, supported, strict=True)]
        return len(protected & set(matches[-1])), sum(counts)

    lost = set().union(*(set(a) - set(b) for a, b in zip(refs, current, strict=True)))
    chosen, chosen_matches, method = generated, current, "original_e"
    if lost:
        base_photo = photo_score(generated)
        edge_floor = min(layout_ssim(original, reference), layout_ssim(original, generated)) - 0.015
        candidates = [
            ("daylight_patches", _daylight_patch(generated, reference, labels, lost)),
            ("daylight_blend", Image.blend(generated, reference, 0.45)),
            ("daylight_reference", reference),
        ]
        jointly_kept = set.intersection(*(set(m) for m in current))
        for name, candidate in candidates:
            matches = (
                refs
                if candidate is reference
                else [match_labels(boxes, model.detect(candidate)) for model in detectors]
            )
            candidate_rank = rank(matches)
            if candidate_rank <= rank(chosen_matches):
                continue
            # Only a recovery of protected reference labels can outweigh another match.
            if candidate_rank[0] <= rank(current)[0] and not jointly_kept <= set.intersection(
                *(set(m) for m in matches)
            ):
                continue
            if not is_daylight(candidate) or layout_ssim(original, candidate) < edge_floor:
                continue
            if photo_score(candidate) < base_photo - 0.08:
                continue
            chosen, chosen_matches, method = candidate, matches, name

    detail = []
    for i, box in enumerate(boxes):
        ious = [matched.get(i) for matched in chosen_matches]
        if box.coco_class is None:
            status = "unsupported_class"
        elif all(iou is not None for iou in ious):
            status = "matched_by_all"
        elif any(iou is not None for iou in ious):
            status = "matched_by_one"
        else:
            status = "unconfirmed"
        detail.append(
            {
                "index": i,
                "category": box.category,
                "box": list(box.box),
                "status": status,
                "source_votes": sum(i in matches for matches in originals),
                "reference_votes": sum(i in matches for matches in refs),
                "iou_votes": ious,
            }
        )
    return chosen, {
        "method": method,
        "protected_labels": len(protected),
        "protected_labels_kept": len(protected & set(chosen_matches[-1])),
        "labels": detail,
    }
