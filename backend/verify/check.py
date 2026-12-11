"""The label check for one generated image (CLAUDE.md section 8).

1. Detect objects on the original and on the generated image.
2. Fair baseline: only ground-truth boxes the detector also finds on the original count for
   the kept rate, so detector misses are not blamed on generation. They do keep an image from
   passing: a pass needs most of the given boxes to be matched.
3. Match the baseline boxes to the generated detections (Hungarian, IoU >= 0.5, same class).
4. Kept rate, lost objects (by size), invented objects, layout SSIM and the weather check.
5. Decision: pass / review / reject (thresholds in Rules, to be calibrated by human review),
   with the reasons for anything short of pass. The check never drops an image: a human
   makes the final keep / fix labels / regenerate / dump call.
"""

from dataclasses import dataclass, field
from typing import Optional, Sequence

import cv2
import numpy as np
from PIL import Image

from .adapters import Detection, Detector, WeatherJudge
from .labels import GTBox
from .matching import CHECKED_CLASSES, Box, iou_matrix, match, size_bucket

BASELINE_TEXT = "a photo of a street on a clear sunny day"


@dataclass(frozen=True)
class Rules:
    """Thresholds of the check. The pass / reject levels are the spec's starting values."""

    min_iou: float = 0.5  # a box counts as found / kept from this IoU (same class)
    invented_score: float = 0.5  # detections at least this confident can count as invented
    # pass: kept rate >= this, and this share of the checkable boxes was matched, no large object
    # lost, weather agrees
    pass_kept: float = 0.9
    pass_matched: float = 0.5  # pass: at least this share of all the boxes given was matched
    reject_kept: float = 0.7  # reject: kept rate below this
    weather_agree: float = 0.5  # CLIP agreement with the target from this probability


@dataclass(frozen=True)
class ObjectResult:
    """One baseline ground-truth box (found by the detector on the original)."""

    index: int  # position in the image's ground-truth list
    category: str  # BDD category
    box: Box  # ground-truth box, x1, y1, x2, y2 in source pixels
    size: str  # "small", "medium" or "large"
    kept: bool  # still detected on the generated image
    iou: Optional[float]  # IoU of the generated match (None when lost)


@dataclass(frozen=True)
class Verification:
    gt_boxes: int  # ground-truth boxes given
    checkable: int  # of them, classes the detector knows (not traffic signs)
    baseline: int  # of them, found on the original image
    kept: int  # of the baseline, found on the generated image
    kept_rate: Optional[float]  # kept / baseline (None when the baseline is empty)
    large_lost: int
    invented: int  # confident detections on the generated image with no GT and no original match
    layout_ssim: float  # SSIM of the Canny edge maps, original vs generated
    weather_agreement: Optional[float]  # CLIP probability of the target text (None: not checked)
    weather_ok: Optional[bool]
    decision: str  # "pass", "review" or "reject"
    reasons: tuple[str, ...] = ()  # why not pass, for the human reviewer (empty on pass)
    target_text: Optional[str] = None  # what the weather check compared against
    objects: tuple[ObjectResult, ...] = field(default=())
    invented_objects: tuple[Detection, ...] = ()  # the confident new detections

    def row(self) -> dict:
        """Flat fields for a CSV row (per-object lists left out, reasons joined)."""
        row = {k: v for k, v in self.__dict__.items() if k not in ("objects", "invented_objects")}
        row["reasons"] = "; ".join(self.reasons)
        return row


def layout_ssim(original: Image.Image, generated: Image.Image) -> float:
    """SSIM between the Canny edge maps of the two images (1.0 = same edges)."""
    from skimage.metrics import structural_similarity

    if generated.size != original.size:
        generated = generated.resize(original.size, Image.Resampling.LANCZOS)
    edges = [
        cv2.Canny(cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2GRAY), 100, 200)
        for im in (original, generated)
    ]
    return float(structural_similarity(edges[0], edges[1], data_range=255))


def enough_matched(*, gt_boxes: int, checkable: int, kept: int, rules: Rules) -> bool:
    """Whether enough boxes were matched to call it a pass. The kept rate alone does not say: it
    leaves out the boxes the detector missed on the original and the classes it does not know, so
    1 box found of 6 could be 100 % kept."""
    return kept >= rules.pass_kept * checkable and kept >= rules.pass_matched * gt_boxes


def decide(
    kept_rate: Optional[float],
    large_lost: int,
    weather_ok: Optional[bool],
    rules: Rules,
    *,
    enough: bool = True,
) -> str:
    """reject if kept < reject_kept; pass if kept >= pass_kept, enough boxes were matched
    (enough_matched), no large object lost and the weather check agrees; everything else (incl.
    nothing to check, no weather check) review."""
    if kept_rate is not None and kept_rate < rules.reject_kept:
        return "reject"
    fits = kept_rate is not None and kept_rate >= rules.pass_kept and enough
    if fits and large_lost == 0 and weather_ok:
        return "pass"
    return "review"


def reasons(
    *,
    gt_boxes: int,
    checkable: int,
    baseline: int,
    kept: int,
    kept_rate: Optional[float],
    large_lost: Sequence[ObjectResult],
    weather_agreement: Optional[float],
    weather_ok: Optional[bool],
    target_text: Optional[str],
    rules: Rules,
    noun: str = "labeled objects",
) -> tuple[str, ...]:
    """Why an image is not a pass, one line per cause, in the order decide() weighs them.
    Empty exactly when decide() returns "pass". noun names the reference boxes."""
    out = []
    if kept_rate is None:
        if not gt_boxes:
            out.append(f"no {noun} to check")
        elif not checkable:
            out.append(
                f"none of the {gt_boxes} {noun} can be checked by the detector (e.g. traffic signs)"
            )
        else:
            out.append(
                f"the detector found none of the {checkable} {noun} on the original, "
                "so there is nothing to compare"
            )
    elif kept_rate < rules.pass_kept:
        limit = rules.reject_kept if kept_rate < rules.reject_kept else rules.pass_kept
        out.append(
            f"{kept} of {baseline} {noun} kept ({kept_rate:.2f} < {limit:.2f}); "
            f"{baseline - kept} lost"
        )
    elif not enough_matched(gt_boxes=gt_boxes, checkable=checkable, kept=kept, rules=rules):
        missed = (
            [f"{checkable - baseline} not found on the original"] if checkable > baseline else []
        )
        if gt_boxes > checkable:
            missed.append(f"{gt_boxes - checkable} cannot be checked by the detector")
        out.append(f"only {kept} of {gt_boxes} {noun} matched; {', '.join(missed)}")
    out += [f"large {o.category} lost (box {o.index})" for o in large_lost]
    if weather_ok is None:
        out.append(
            "weather not checked"
            + ("" if target_text else ": no weather or time-of-day change to check")
        )
    elif not weather_ok:
        out.append(
            f"does not look like '{target_text}' to CLIP "
            f"({weather_agreement:.2f} < {rules.weather_agree:.2f})"
        )
    return tuple(out)


def _checked(detections: Sequence[Detection]) -> list[Detection]:
    return [d for d in detections if d.label in CHECKED_CLASSES]


def verify_pair(
    original: Image.Image,
    generated: Image.Image,
    gt: Sequence[GTBox],
    *,
    detector: Detector,
    judge: Optional[WeatherJudge] = None,
    target_text: Optional[str] = None,
    baseline_text: str = BASELINE_TEXT,
    rules: Rules = Rules(),
    original_detections: Optional[Sequence[Detection]] = None,
    gt_noun: str = "labeled objects",
) -> Verification:
    """Check that the ground-truth boxes of original still hold on generated.
    original_detections: reuse the original's detections (one image, several conditions).
    gt_noun: what the reasons call the gt boxes (e.g. "objects detected on the original")."""
    if generated.size != original.size:
        raise ValueError(f"generated size {generated.size} != original size {original.size}")
    checkable = [(k, g) for k, g in enumerate(gt) if g.coco_class is not None]
    gt_boxes = [g.box for _, g in checkable]
    gt_classes = [g.coco_class for _, g in checkable]

    orig_dets = _checked(
        original_detections if original_detections is not None else detector.detect(original)
    )
    gen_dets = _checked(detector.detect(generated))

    # fair baseline: GT boxes the detector finds on the original
    found = match(
        gt_boxes,
        gt_classes,
        [d.box for d in orig_dets],
        [d.label for d in orig_dets],
        rules.min_iou,
    )
    baseline = sorted(i for i, _, _ in found)
    base_boxes = [gt_boxes[i] for i in baseline]
    base_classes = [gt_classes[i] for i in baseline]
    kept_pairs = match(
        base_boxes,
        base_classes,
        [d.box for d in gen_dets],
        [d.label for d in gen_dets],
        rules.min_iou,
    )
    kept_iou = {i: iou for i, _, iou in kept_pairs}

    objects = tuple(
        ObjectResult(
            index=checkable[i][0],
            category=checkable[i][1].category,
            box=tuple(gt_boxes[i]),
            size=size_bucket(gt_boxes[i]),
            kept=n in kept_iou,
            iou=kept_iou.get(n),
        )
        for n, i in enumerate(baseline)
    )
    kept = len(kept_iou)
    kept_rate = kept / len(baseline) if baseline else None
    large_lost = sum(1 for o in objects if o.size == "large" and not o.kept)

    # invented: confident new detections that match no checkable GT box and nothing the
    # detector already saw on the original (BDD labels miss objects; those are not invented)
    confident = [d for d in gen_dets if d.score >= rules.invented_score]
    invented_objects: tuple[Detection, ...] = ()
    if confident:
        known_boxes = gt_boxes + [d.box for d in orig_dets]
        known_classes = gt_classes + [d.label for d in orig_dets]
        iou = iou_matrix([d.box for d in confident], known_boxes)
        if iou.size:
            same = (
                np.asarray([d.label for d in confident], dtype=object)[:, None]
                == np.asarray(known_classes, dtype=object)[None, :]
            )
            new = (np.where(same, iou, 0.0) >= rules.min_iou).sum(axis=1) == 0
            invented_objects = tuple(d for d, n in zip(confident, new, strict=True) if n)
        else:
            invented_objects = tuple(confident)

    agreement = weather_ok = None
    if judge is not None and target_text:
        agreement = judge.agreement(generated, target_text, baseline_text)
        weather_ok = agreement >= rules.weather_agree

    enough = enough_matched(gt_boxes=len(gt), checkable=len(checkable), kept=kept, rules=rules)
    decision = decide(kept_rate, large_lost, weather_ok, rules, enough=enough)
    why = reasons(
        gt_boxes=len(gt),
        checkable=len(checkable),
        baseline=len(baseline),
        kept=kept,
        kept_rate=kept_rate,
        large_lost=[o for o in objects if o.size == "large" and not o.kept],
        weather_agreement=agreement,
        weather_ok=weather_ok,
        target_text=target_text,
        rules=rules,
        noun=gt_noun,
    )
    return Verification(
        gt_boxes=len(gt),
        checkable=len(checkable),
        baseline=len(baseline),
        kept=kept,
        kept_rate=kept_rate,
        large_lost=large_lost,
        invented=len(invented_objects),
        layout_ssim=layout_ssim(original, generated),
        weather_agreement=agreement,
        weather_ok=weather_ok,
        decision=decision,
        reasons=why,
        target_text=target_text,
        objects=objects,
        invented_objects=invented_objects,
    )
