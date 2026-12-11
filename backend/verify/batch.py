"""Batch run: generate every condition for every labeled image, check each result and write

{out}/{stem}_{tag}.jpg    generated image
{out}/{stem}_{tag}.json   generator meta + source + verification (with per-object results)
{out}/results.csv         one row per generated image (decision and its reasons, "; " joined)
{out}/objects.csv         one row per baseline ground-truth box (kept rate by object size)
{out}/summary.json, summary.md   per condition: decisions, kept rate (overall and by size),
                          weather pass rate, layout SSIM, seconds per image, images per hour
"""

import csv
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

from PIL import Image

import weather_gen as wg

from .adapters import Detector, WeatherJudge
from .check import Rules, Verification, verify_pair
from .conditions import Condition
from .labels import LabeledImage

SIZES = ("small", "medium", "large")


@dataclass(frozen=True)
class Result:
    stem: str
    tag: str
    seconds: float  # generation time (verification not included)
    verification: Verification


def run_batch(
    images: Iterable[tuple[Path, LabeledImage]],
    conditions: Sequence[Condition],
    out_dir: Path,
    *,
    detector: Detector,
    judge: Optional[WeatherJudge] = None,
    rules: Rules = Rules(),
    use_diffusion: bool = True,
    models: Optional[wg.Models] = None,
    device: Optional[str] = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Generate and verify; returns the summary (also written to out_dir)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = models or wg.shared_models()
    # load the models before the clock starts, so seconds per image is generation only
    models.preload(device, diffusion=use_diffusion)
    results: list[Result] = []
    for path, labeled in images:
        original = Image.open(path).convert("RGB")
        boxes = [g.protected_box for g in labeled.boxes]
        original_detections = detector.detect(original)  # once per image, reused per condition
        for cond in conditions:
            start = time.perf_counter()
            generated, meta = wg.generate(
                original,
                cond.weather,
                use_diffusion=use_diffusion,
                protected_boxes=boxes,
                device=device,
                models=models,
            )
            seconds = time.perf_counter() - start
            ver = verify_pair(
                original,
                generated,
                labeled.boxes,
                detector=detector,
                judge=judge,
                target_text=cond.target_text,
                rules=rules,
                original_detections=original_detections,
            )
            stem = Path(labeled.name).stem
            name = f"{stem}_{cond.tag}"
            generated.save(out_dir / f"{name}.jpg", quality=92)
            record = {
                **meta,
                "source": labeled.name,
                "condition": cond.tag,
                "generation_seconds": round(seconds, 2),
                "verification": asdict(ver),
            }
            (out_dir / f"{name}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            results.append(Result(stem, cond.tag, seconds, ver))
            kept = "-" if ver.kept_rate is None else f"{ver.kept_rate:.2f}"
            log(f"{name}: {ver.decision} (kept {kept}, {seconds:.1f} s)")

    _write_csvs(results, out_dir)
    summary = summarize(results, rules)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    return summary


def _write_csvs(results: Sequence[Result], out_dir: Path) -> None:
    if not results:
        return
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        rows = [
            {
                "stem": r.stem,
                "condition": r.tag,
                "seconds": round(r.seconds, 2),
                **r.verification.row(),
            }
            for r in results
        ]
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(out_dir / "objects.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["stem", "condition", "index", "category", "size", "kept", "iou"]
        fields += ["x1", "y1", "x2", "y2"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            for o in r.verification.objects:
                row = asdict(o)
                row.update(zip(("x1", "y1", "x2", "y2"), row.pop("box"), strict=True))
                writer.writerow({"stem": r.stem, "condition": r.tag, **row})


def _rate(num: int, den: int) -> Optional[float]:
    return round(num / den, 3) if den else None


def summarize(results: Sequence[Result], rules: Rules = Rules()) -> dict:
    """Per condition and overall ("all"). Kept rates pool all baseline boxes (micro average).
    useful = kept rate >= rules.reject_kept and the weather check agrees. Per-hour rates
    count generation time only."""
    groups: dict[str, list[Result]] = defaultdict(list)
    for r in results:
        groups[r.tag].append(r)
    if results:
        groups["all"] = list(results)  # last, after the conditions
    summary = {}
    for tag, rs in groups.items():
        vers = [r.verification for r in rs]
        objects = [o for v in vers for o in v.objects]
        hours = sum(r.seconds for r in rs) / 3600
        useful = sum(
            1
            for v in vers
            if v.kept_rate is not None and v.kept_rate >= rules.reject_kept and v.weather_ok
        )
        decisions = {
            d: sum(1 for v in vers if v.decision == d) for d in ("pass", "review", "reject")
        }
        checked = [v for v in vers if v.weather_ok is not None]
        summary[tag] = {
            "images": len(rs),
            **decisions,
            "kept_rate": _rate(sum(o.kept for o in objects), len(objects)),
            "kept_rate_by_size": {
                s: _rate(
                    sum(o.kept for o in objects if o.size == s), sum(o.size == s for o in objects)
                )
                for s in SIZES
            },
            "baseline_objects": len(objects),
            "large_lost": sum(v.large_lost for v in vers),
            "invented": sum(v.invented for v in vers),
            "weather_pass_rate": _rate(sum(bool(v.weather_ok) for v in checked), len(checked)),
            "layout_ssim": round(sum(v.layout_ssim for v in vers) / len(vers), 3),
            "seconds_per_image": round(hours * 3600 / len(rs), 2),
            "images_per_hour": round(len(rs) / hours, 1) if hours else None,
            "pass_per_hour": round(decisions["pass"] / hours, 1) if hours else None,
            "useful_per_hour": round(useful / hours, 1) if hours else None,
        }
    return summary


def summary_markdown(summary: dict) -> str:
    def fmt(v):
        return "-" if v is None else str(v)

    cols = [
        ("images", "images"),
        ("pass", "pass"),
        ("review", "review"),
        ("reject", "reject"),
        ("kept", "kept_rate"),
        ("small", None),
        ("medium", None),
        ("large", None),
        ("weather", "weather_pass_rate"),
        ("SSIM", "layout_ssim"),
        ("s/img", "seconds_per_image"),
        ("useful/h", "useful_per_hour"),
    ]
    lines = [
        "| condition | " + " | ".join(c for c, _ in cols) + " |",
        "|---" * (len(cols) + 1) + "|",
    ]
    for tag, s in summary.items():
        cells = [fmt(s[k]) if k else fmt(s["kept_rate_by_size"][c]) for c, k in cols]
        lines.append(f"| {tag} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
