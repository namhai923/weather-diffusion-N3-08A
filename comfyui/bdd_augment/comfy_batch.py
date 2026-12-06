"""Generate BDD100K candidates and publish reviewed samples from a batch run."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from .comfy_mvp import ComfyWeather, WeatherEdit, read_image, write_json
from .config import VALID_DENSITIES, VALID_TIMEOFDAYS, VALID_WEATHERS
from .data_loader import SampleRecord, load_bdd_samples
from .metrics import SampleMetric, build_pilot_report, export_approved_labels

if TYPE_CHECKING:
    from .notebook_b_rain import NotebookBRain


def run_batch(
    input_dir: Path,
    json_path: Path,
    output: Path,
    edit: WeatherEdit,
    *,
    limit: int | None = None,
    save_controls: bool = False,
    engine: ComfyWeather | NotebookBRain | None = None,
    benchmark_frames: Path | None = None,
    reference_dir: Path | None = None,
) -> dict[str, Any]:
    frame_lists = None
    names = None
    if benchmark_frames is not None:
        frame_lists = json.loads(benchmark_frames.read_text(encoding="utf-8-sig"))
        if not isinstance(frame_lists, dict) or not all(
            isinstance(frame_lists.get(key), list)
            and len(frame_lists[key]) == count
            and all(isinstance(name, str) and name for name in frame_lists[key])
            for key, count in (("clear_day", 8), ("night", 4))
        ):
            raise ValueError("Danh sách benchmark cần 8 tên ảnh clear_day và 4 tên ảnh night.")
        names = set(frame_lists["clear_day"] + frame_lists["night"])
        if len(names) != 12 or limit is not None:
            raise ValueError("Benchmark cần 12 ảnh riêng biệt và chạy đủ 44 cặp.")
    samples, stats = load_bdd_samples(
        input_dir,
        json_path,
        limit=limit,
        allow_unknown_conditions=True,
        require_labels=True,
        names=names,
    )
    if not samples:
        raise ValueError("Không có ảnh khớp JSON BDD100K để xử lý.")
    jobs: list[tuple[SampleRecord, WeatherEdit]] = []
    if frame_lists is not None:
        lookup = {sample.name: sample for sample in samples}
        if names != lookup.keys() or len(samples) != 12:
            raise ValueError("Một số ảnh benchmark thiếu tệp hoặc có lỗi bản ghi BDD100K.")
        for name in frame_lists["clear_day"]:
            sample = lookup[name]
            if (
                sample.source_attributes["timeofday"] != "daytime"
                or sample.source_attributes["weather"] != "clear"
            ):
                raise ValueError(f"Ảnh {name} cần có nhãn daytime và clear.")
            for weather, timeofday in (
                (None, "night"),
                (None, "dawn/dusk"),
                ("rainy", None),
                ("foggy", None),
                ("snowy", None),
            ):
                jobs.append((sample, replace(edit, weather=weather, timeofday=timeofday)))
        for name in frame_lists["night"]:
            sample = lookup[name]
            if (
                sample.source_attributes["timeofday"] != "night"
                or sample.source_attributes["weather"] not in VALID_WEATHERS
            ):
                raise ValueError(f"Ảnh {name} cần có nhãn night và thời tiết xác định.")
            jobs.append((sample, replace(edit, weather=None, timeofday="daytime")))
    else:
        jobs = [
            (sample, replace(edit, seed=(edit.seed + index) % 2**32))
            for index, sample in enumerate(samples)
        ]

    pipeline = engine or ComfyWeather.from_env()
    pipeline.check()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Chọn thư mục output mới hoặc rỗng: {output}")
    # Reserve a run directory before starting the queue.
    (output / "candidates").mkdir()
    run_start = time.perf_counter()
    items: list[dict[str, Any]] = []
    failures = []
    names: set[str] = set()
    for index, (sample, frame_edit) in enumerate(jobs, 1):
        try:
            image = read_image(sample.image_path.read_bytes())
            candidate = pipeline.convert(
                image, sample.name, frame_edit, sample.raw_record, sample.source_attributes
            )
            name = candidate.output_name
            while name in names:
                name = f"{Path(candidate.output_name).stem}_{uuid4().hex[:8]}.jpg"
            names.add(name)
            candidate.output_name = candidate.manifest["output_name"] = name
            assert candidate.annotation is not None
            candidate.annotation["name"] = name
            folder = output / "candidates" / f"{index:05d}"
            candidate.write(folder, save_controls=save_controls)
            items.append(
                {
                    "folder": folder.relative_to(output).as_posix(),
                    "source_path": str(sample.image_path.resolve()),
                    **candidate.manifest,
                }
            )
            print(f"[{index}/{len(jobs)}] {name} · {candidate.manifest['quality']['gate']}")
        except Exception as exc:
            failures.append({"source_name": sample.name, "error": str(exc)})
            print(f"[{index}/{len(jobs)}] {sample.name} · {exc}")
        write_json(
            output / "batch_index.json",
            {
                "items": items,
                "failures": failures,
                "load_stats": asdict(stats),
                "elapsed_seconds": time.perf_counter() - run_start,
                "planned_pairs": len(jobs),
                "benchmark_frames": frame_lists,
            },
        )
    if reference_dir is not None:
        from .quality import group_kid

        write_json(output / "kid_report.json", group_kid(reference_dir, output, items))
    return publish_batch(output)


def publish_batch(
    output: Path,
    decisions: dict[str, str] | None = None,
    *,
    accept_gate: bool = False,
) -> dict[str, Any]:
    """Publish only approved records, retaining everything in the candidate review area."""
    batch = json.loads((output / "batch_index.json").read_text(encoding="utf-8"))
    reviews_path = output / "reviews.json"
    reviews = json.loads(reviews_path.read_text(encoding="utf-8")) if reviews_path.exists() else {}
    if decisions is not None:
        names = {item["output_name"] for item in batch["items"]}
        if any(
            name not in names or status not in {"approved", "rejected", "pending"}
            for name, status in decisions.items()
        ):
            raise ValueError("Quyết định duyệt không khớp ảnh hoặc trạng thái hợp lệ.")
        reviews.update(decisions)
        write_json(reviews_path, reviews)

    annotations, metrics, approved = [], [], []
    for item in batch["items"]:
        name = item["output_name"]
        folder = output / item["folder"]
        status = reviews.get(name, "pending")
        detector = item["quality"]["detector"] or {}
        if (
            name not in reviews
            and accept_gate
            and item["quality"]["gate"] == "pass"
            and detector.get("kept_rate") == 1
        ):
            status = "approved"
        metrics.append(
            SampleMetric(
                name,
                item["source_name"],
                item["elapsed_seconds"],
                item["quality"]["labeled_objects"],
                item["quality"]["edge_f1"],
                status,
            )
        )
        annotation = json.loads((folder / "labels_candidate.json").read_text(encoding="utf-8"))[0]
        annotations.append(annotation)
        if status == "approved":
            approved.append((name, folder))

    labels_path = output / "labels_approved.json"
    write_json(output / "labels_candidates.json", annotations)
    export_approved_labels(annotations, {name for name, _ in approved}, labels_path)
    report = build_pilot_report(metrics, batch["elapsed_seconds"])
    report["failures"] = batch["failures"]
    report["quality_gate"] = {
        status: sum(item["quality"]["gate"] == status for item in batch["items"])
        for status in ("pass", "fail", "review")
    }
    report["benchmark"] = _benchmark_metrics(batch)
    kid_path = output / "kid_report.json"
    if kid_path.exists():
        kid = json.loads(kid_path.read_text(encoding="utf-8"))
        report["benchmark"].update(kid)
    write_json(output / "pilot_report.json", report)
    package = output / "dataset_approved.zip"
    staged = output / f".{uuid4().hex}.zip"
    try:
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            archive.write(labels_path, "labels_augmented.json")
            for name, folder in approved:
                archive.write(folder / name, f"images/{name}")
                archive.write(folder / "manifest.json", f"manifests/{Path(name).stem}.json")
        staged.replace(package)
    finally:
        staged.unlink(missing_ok=True)
    return report


def _benchmark_metrics(batch: dict[str, Any]) -> dict[str, Any]:
    qualities = [item["quality"] for item in batch["items"]]
    detected = [q["detector"] for q in qualities if q["detector"] is not None]
    clip = [q["clip_pairwise"] for q in qualities if q["clip_pairwise"] is not None]
    comparable = [
        q
        for q in qualities
        if (q["detector"] or {}).get("kept_rate") is not None and q["clip_pairwise"] is not None
    ]
    supported = sum(d["supported_boxes"] for d in detected)
    small = sum(d["small_boxes"] for d in detected)
    useful = sum(
        q["detector"]["kept_rate"] >= 0.7 and q["clip_pairwise"]["pass"] for q in comparable
    )
    return {
        "protocol": "bdd100k_44_pairs" if batch.get("benchmark_frames") else "pilot",
        "planned_pairs": batch["planned_pairs"],
        "frame_list": batch.get("benchmark_frames"),
        "kept_rate": sum(d["matched_boxes"] for d in detected) / supported if supported else None,
        "small_kept_rate": (
            sum((d["small_kept_rate"] or 0) * d["small_boxes"] for d in detected) / small
            if small
            else None
        ),
        "clip_pass_rate": sum(c["pass"] for c in clip) / len(clip) if clip else None,
        "useful_images_per_hour": round(3600 * useful / batch["elapsed_seconds"], 1)
        if comparable and batch["elapsed_seconds"]
        else None,
        "scored_pairs": len(comparable),
        "supported_boxes": supported,
        "total_boxes": sum(q["valid_boxes"] for q in qualities),
        "kid_x1000": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--json-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weather", choices=VALID_WEATHERS)
    parser.add_argument("--time", choices=VALID_TIMEOFDAYS)
    parser.add_argument("--density", choices=VALID_DENSITIES, default="medium")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strength", type=float)
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--save-controls", action="store_true")
    parser.add_argument("--benchmark-frames", type=Path)
    parser.add_argument("--reference-dir", type=Path)
    args = parser.parse_args()
    try:
        weather = args.weather or ("rainy" if args.benchmark_frames and not args.time else None)
        edit = WeatherEdit(
            weather, args.time, args.density, args.seed, args.strength, args.max_side, args.steps
        )
        report = run_batch(
            args.input_dir,
            args.json_path,
            args.output,
            edit,
            limit=args.limit,
            save_controls=args.save_controls,
            benchmark_frames=args.benchmark_frames,
            reference_dir=args.reference_dir,
        )
    except (RuntimeError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Báo cáo: {args.output / 'pilot_report.json'}")
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
