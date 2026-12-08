"""python -m verify run --images DIR --labels FILE [options]
python -m verify source --images DIR --labels FILE [options]

run: generates every condition for the clear-day labeled images in DIR and checks that their
ground-truth boxes survive. Writes images, meta, CSVs and a summary to --out.
source: measures how well the photo description (time of day, weather) matches BDD's labels.
"""

import argparse
import json
import sys
from pathlib import Path

from .adapters import OpenClipJudge, YoloDetector
from .batch import run_batch
from .check import Rules
from .conditions import CONDITION_TAGS, condition
from .labels import load_labels
from .source import evaluate


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m verify", description=__doc__.split("\n\n")[1])
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="generate + verify a batch")
    run.add_argument("--images", type=Path, required=True, help="folder with the source images")
    run.add_argument(
        "--labels", type=Path, required=True, help="BDD100K label JSON (2018/2020) or simple list"
    )
    run.add_argument("--out", type=Path, default=Path("verify_out"), help="output folder")
    run.add_argument(
        "--conditions",
        default=",".join(CONDITION_TAGS),
        help=f"comma separated, from {', '.join(CONDITION_TAGS)}",
    )
    run.add_argument("--limit", type=int, default=None, help="at most this many source images")
    run.add_argument(
        "--all-times",
        action="store_true",
        help="also use non clear-day images (default: BDD weather=clear, timeofday=daytime only)",
    )
    run.add_argument(
        "--preview", action="store_true", help="physics-only preview instead of diffusion (CPU)"
    )
    run.add_argument("--device", default=None, help="generation device, e.g. cuda or cuda:1")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--detector", default="yolo11s.pt", help="Ultralytics YOLO weights")
    run.add_argument("--detector-device", default=None, help="e.g. cuda:1 (default: auto)")
    run.add_argument(
        "--clip",
        default="ViT-B-32/laion2b_s34b_b79k",
        help="OpenCLIP model/pretrained, or 'none' to skip the weather check",
    )
    run.add_argument("--pass-kept", type=float, default=Rules.pass_kept)
    run.add_argument("--reject-kept", type=float, default=Rules.reject_kept)

    src = sub.add_parser("source", help="accuracy of the photo description vs BDD attributes")
    src.add_argument("--images", type=Path, required=True, help="folder with the images")
    src.add_argument("--labels", type=Path, required=True, help="BDD100K label JSON (2018/2020)")
    src.add_argument("--limit", type=int, default=None, help="at most this many images")
    src.add_argument(
        "--out", type=Path, default=Path("verify_out/source.csv"), help="per-image CSV"
    )
    src.add_argument(
        "--clip", default="ViT-B-32/laion2b_s34b_b79k", help="OpenCLIP model/pretrained"
    )
    src.add_argument("--device", default=None, help="CLIP device, e.g. cuda (default: auto)")
    return p


def _clip(spec: str, device=None):
    model, _, pretrained = spec.partition("/")
    return OpenClipJudge(model, pretrained or "laion2b_s34b_b79k", device=device)


def _source(args) -> int:
    labeled = [li for li in load_labels(args.labels) if (args.images / li.name).is_file()]
    if args.limit is not None:
        labeled = labeled[: args.limit]
    if not labeled:
        print(f"no labeled images from {args.labels} found in {args.images}", file=sys.stderr)
        return 1
    print(f"{len(labeled)} images -> {args.out}")
    result = evaluate(
        ((args.images / li.name, li.weather, li.timeofday) for li in labeled),
        _clip(args.clip, args.device),
        args.out,
    )
    print(json.dumps(result, indent=2))
    return 0


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "source":
        return _source(args)
    tags = [t.strip() for t in args.conditions.split(",") if t.strip()]
    conditions = [condition(t, seed=args.seed) for t in tags]

    labeled = [li for li in load_labels(args.labels) if args.all_times or li.clear_day]
    pairs = [(args.images / li.name, li) for li in labeled if (args.images / li.name).is_file()]
    if args.limit is not None:
        pairs = pairs[: args.limit]
    if not pairs:
        print(f"no labeled images from {args.labels} found in {args.images}", file=sys.stderr)
        return 1
    print(f"{len(pairs)} images x {len(conditions)} conditions -> {args.out}")

    judge = None
    if args.clip.lower() != "none":
        judge = _clip(args.clip)
    summary = run_batch(
        pairs,
        conditions,
        args.out,
        detector=YoloDetector(args.detector, device=args.detector_device),
        judge=judge,
        rules=Rules(pass_kept=args.pass_kept, reject_kept=args.reject_kept),
        use_diffusion=not args.preview,
        device=args.device,
    )
    print((args.out / "summary.md").read_text(encoding="utf-8"))
    return 0 if summary else 1


if __name__ == "__main__":
    sys.exit(main())
