"""verify - checks that generated images keep their ground-truth labels (CLAUDE.md section 8).

    verify_pair(original, generated, gt_boxes, detector=..., judge=..., target_text=...)
        -> Verification (kept rate, lost by size, invented, layout SSIM, weather check,
           pass / review / reject)
    run_batch(images, conditions, out_dir, detector=..., judge=...)
        -> generate + verify a batch, write images, meta, CSVs and a summary
    python -m verify run --images DIR --labels FILE   (the same from the command line)
    Verifier(detector, judge).check(original, generated, weather, labels)
        -> one API request's check as a dict (decision, reasons, per-object boxes)

Detector: Ultralytics YOLO (YoloDetector). Weather check: OpenCLIP (OpenClipJudge). Both load
on first use (requirements-verify.txt); tests pass fakes with the same methods.
"""

from .adapters import Detection, Detector, OpenClipJudge, WeatherJudge, YoloDetector
from .batch import run_batch, summarize
from .check import BASELINE_TEXT, ObjectResult, Rules, Verification, decide, verify_pair
from .conditions import CONDITION_TAGS, Condition, condition, target_text
from .labels import GTBox, LabeledImage, load_labels
from .matching import BDD_TO_COCO, iou_matrix, match, size_bucket
from .service import Verifier, VerifierUnavailable, shared_verifier

__all__ = [
    "BASELINE_TEXT",
    "BDD_TO_COCO",
    "CONDITION_TAGS",
    "Condition",
    "Detection",
    "Detector",
    "GTBox",
    "LabeledImage",
    "ObjectResult",
    "OpenClipJudge",
    "Rules",
    "Verification",
    "Verifier",
    "VerifierUnavailable",
    "WeatherJudge",
    "YoloDetector",
    "condition",
    "decide",
    "iou_matrix",
    "load_labels",
    "match",
    "run_batch",
    "shared_verifier",
    "size_bucket",
    "summarize",
    "target_text",
    "verify_pair",
]
