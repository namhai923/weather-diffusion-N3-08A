"""End-to-end execution orchestrator tying Steps 1 through 5 together."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from .config import PipelineConfig
from .data_loader import LoadStats, load_bdd_samples
from .exporter import AugmentationExporter, build_augmented_record, build_output_filename
from .metrics import (
    SampleMetric,
    build_pilot_report,
    compute_edge_consistency_f1,
    save_pilot_report,
)
from .pipeline import ControlNetAugmentationPipeline, resolve_denoising_strength
from .prompt_generator import generate_prompts

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunSummary:
    """Aggregated summary returned after executing the augmentation pipeline."""

    load_stats: LoadStats
    processed_count: int
    skipped_prompt_count: int
    failed_count: int
    labels_path: Path | None
    output_dir: Path
    dry_run: bool
    pilot_report_path: Path | None = None
    images_per_hour: float = 0.0


def run_augmentation(
    input_dir: str | Path,
    json_path: str | Path,
    output_dir: str | Path,
    target_time: str | None = None,
    target_weather: str | None = None,
    limit: int | None = None,
    config: PipelineConfig | None = None,
    pipeline: ControlNetAugmentationPipeline | None = None,
    append_labels: bool = False,
    dry_run: bool = False,
) -> RunSummary:
    """Execute the full BDD100K weather/time augmentation workflow.

    Steps executed:
    1. Read and filter BDD100K JSON labels and verify input image files.
    2. Build dynamic positive and negative prompts from source/target conditions.
    3. Extract Depth and Canny control maps at inference resolution.
    4. Run Multi-ControlNet Img2Img inference and restore original dimensions.
    5. Save augmented images and write ``output/labels_augmented.json``.
    """
    if target_time is None and target_weather is None:
        raise ValueError("At least one of 'target_time' or 'target_weather' must be specified.")

    cfg = config or PipelineConfig()
    samples, load_stats = load_bdd_samples(
        input_dir=input_dir,
        json_path=json_path,
        limit=limit,
    )

    logger.info(
        "Loaded %d valid samples (total=%d, missing_images=%d, "
        "skipped_undefined=%d, defaulted_scene=%d).",
        load_stats.loaded_count,
        load_stats.total_records,
        load_stats.missing_images,
        load_stats.skipped_undefined,
        load_stats.defaulted_scene_count,
    )

    output_root = Path(output_dir)
    if dry_run:
        processed = 0
        skipped_prompt = 0
        for sample in samples:
            try:
                prompt_pair = generate_prompts(
                    sample.source_attributes,
                    target_time=target_time,
                    target_weather=target_weather,
                    rain_density=cfg.rain_density,
                    snow_density=cfg.snow_density,
                )
            except ValueError as exc:
                skipped_prompt += 1
                logger.warning("Skipping '%s' during dry-run: %s", sample.name, exc)
                continue

            strength = resolve_denoising_strength(
                prompt_pair.source_time, prompt_pair.target_time, cfg
            )
            out_name = build_output_filename(
                sample.image_id, prompt_pair.target_time, prompt_pair.target_weather
            )
            _ = build_augmented_record(
                sample, out_name, prompt_pair.target_time, prompt_pair.target_weather
            )
            logger.info(
                "[DRY-RUN] %s -> %s (strength=%.2f) | prompt='%s'",
                sample.name,
                out_name,
                strength,
                prompt_pair.positive_prompt,
            )
            processed += 1

        return RunSummary(
            load_stats=load_stats,
            processed_count=processed,
            skipped_prompt_count=skipped_prompt,
            failed_count=0,
            labels_path=None,
            output_dir=output_root,
            dry_run=True,
        )

    aug_pipeline = pipeline or ControlNetAugmentationPipeline(cfg)
    exporter = AugmentationExporter(output_dir=output_root, append_labels=append_labels)

    processed = 0
    skipped_prompt = 0
    failed = 0
    sample_metrics: list[SampleMetric] = []
    batch_start = time.perf_counter()

    for idx, sample in enumerate(tqdm(samples, desc="Augmenting BDD100K", unit="img")):
        try:
            prompt_pair = generate_prompts(
                sample.source_attributes,
                target_time=target_time,
                target_weather=target_weather,
                rain_density=cfg.rain_density,
                snow_density=cfg.snow_density,
            )
        except ValueError as exc:
            skipped_prompt += 1
            logger.warning("Skipping '%s': %s", sample.name, exc)
            continue

        sample_seed = None if cfg.seed is None else cfg.seed + idx
        img_start = time.perf_counter()
        try:
            with Image.open(sample.image_path) as img:
                rgb_img = img.convert("RGB")
                result = aug_pipeline.augment_image(
                    source_image=rgb_img,
                    prompt_pair=prompt_pair,
                    seed=sample_seed,
                )
                edge_f1 = compute_edge_consistency_f1(
                    source_image=rgb_img,
                    augmented_image=result.image,
                    labels=sample.labels,
                    canny_low=cfg.canny_low_threshold,
                    canny_high=cfg.canny_high_threshold,
                )

            saved_path, _ = exporter.save_sample(
                sample=sample,
                augmented_image=result.image,
                target_time=prompt_pair.target_time,
                target_weather=prompt_pair.target_weather,
                control_maps=result.control_maps,
                save_control_maps=cfg.save_control_maps,
            )
            elapsed = time.perf_counter() - img_start
            sample_metrics.append(
                SampleMetric(
                    output_name=saved_path.name,
                    source_name=sample.name,
                    elapsed_seconds=round(elapsed, 3),
                    num_labels=len(sample.labels),
                    edge_consistency_f1=edge_f1,
                )
            )
            processed += 1
        except Exception as exc:  # noqa: BLE001 - continue batch and track failures
            failed += 1
            logger.exception("Failed augmenting '%s': %s", sample.name, exc)

    total_elapsed = time.perf_counter() - batch_start
    labels_path = exporter.write_labels()
    report = build_pilot_report(sample_metrics, total_elapsed_seconds=total_elapsed)
    pilot_report_path = save_pilot_report(report, output_root / "pilot_report.json")
    images_per_hour = float(report["summary"]["pilot_images_per_hour"])

    logger.info(
        "Augmentation finished: processed=%d, skipped_prompt=%d, failed=%d, "
        "throughput=%.1f img/hr. Labels=%s, Report=%s",
        processed,
        skipped_prompt,
        failed,
        images_per_hour,
        labels_path,
        pilot_report_path,
    )

    return RunSummary(
        load_stats=load_stats,
        processed_count=processed,
        skipped_prompt_count=skipped_prompt,
        failed_count=failed,
        labels_path=labels_path,
        output_dir=output_root,
        dry_run=False,
        pilot_report_path=pilot_report_path,
        images_per_hour=images_per_hour,
    )
