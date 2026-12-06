"""Step 1: BDD100K JSON annotation reader, image validation, and attribute filtering."""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import DEFAULT_SCENE, is_undefined_attribute

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SampleRecord:
    """Validated BDD100K sample ready for prompt generation and augmentation."""

    name: str
    image_id: str
    image_path: Path
    source_attributes: dict[str, str]
    labels: list[dict[str, Any]]
    raw_record: dict[str, Any]


@dataclass
class LoadStats:
    """Summary counters collected while reading and filtering BDD100K labels."""

    total_records: int = 0
    loaded_count: int = 0
    missing_images: int = 0
    skipped_undefined: int = 0
    defaulted_scene_count: int = 0
    malformed_records: int = 0


def _resolve_image_path(input_dir: Path, image_name: str) -> Path | None:
    """Locate the image file under ``input_dir`` matching ``image_name``."""
    direct_candidate = input_dir / image_name
    if direct_candidate.is_file():
        return direct_candidate

    basename_candidate = input_dir / Path(image_name).name
    if basename_candidate.is_file():
        return basename_candidate

    return None


def parse_bdd_records(raw_data: Any) -> list[dict[str, Any]]:
    """Extract the list of frame dicts from a parsed BDD100K JSON payload."""
    if isinstance(raw_data, list):
        return raw_data
    if isinstance(raw_data, dict):
        for key in ("frames", "images", "data"):
            candidate = raw_data.get(key)
            if isinstance(candidate, list):
                return candidate
    raise ValueError(
        "Unsupported BDD100K JSON structure: expected a JSON list of annotation objects."
    )


def load_bdd_samples(
    input_dir: str | Path,
    json_path: str | Path,
    limit: int | None = None,
    *,
    allow_unknown_conditions: bool = False,
    require_labels: bool = False,
    names: set[str] | None = None,
) -> tuple[list[SampleRecord], LoadStats]:
    """Read BDD100K labels JSON, verify image files, and filter invalid records.

    Filtering rules:
    - Skip records whose image file cannot be found in ``input_dir``.
    - Skip records where BOTH ``weather`` and ``timeofday`` are undefined/missing.
    - Assign ``scene = "city street"`` when ``scene`` is undefined or missing.
    - Stop after collecting ``limit`` valid samples if ``limit`` is provided.
    """
    input_root = Path(input_dir)
    labels_file = Path(json_path)

    if not input_root.is_dir():
        raise FileNotFoundError(f"Input image directory does not exist: {input_root}")
    if not labels_file.is_file():
        raise FileNotFoundError(f"Annotation JSON file does not exist: {labels_file}")
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")

    with labels_file.open("r", encoding="utf-8") as fh:
        raw_payload = json.load(fh)

    records = parse_bdd_records(raw_payload)
    stats = LoadStats(total_records=len(records))
    samples: list[SampleRecord] = []

    if limit == 0:
        return samples, stats

    for idx, entry in enumerate(records):
        if limit is not None and len(samples) >= limit:
            break

        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            stats.malformed_records += 1
            logger.warning("Skipping malformed record at index %d: missing 'name'.", idx)
            continue

        image_name = entry["name"].strip()
        if names is not None and image_name not in names:
            continue
        if not image_name:
            stats.malformed_records += 1
            logger.warning("Skipping malformed record at index %d: empty 'name'.", idx)
            continue

        attributes_raw = entry.get("attributes")
        if not isinstance(attributes_raw, dict):
            attributes_raw = {}

        weather_raw = attributes_raw.get("weather")
        time_raw = attributes_raw.get("timeofday")
        scene_raw = attributes_raw.get("scene")

        if (not allow_unknown_conditions and is_undefined_attribute(weather_raw)
                and is_undefined_attribute(time_raw)):
            stats.skipped_undefined += 1
            logger.debug(
                "Skipping '%s': both weather and timeofday are undefined.", image_name
            )
            continue

        image_path = _resolve_image_path(input_root, image_name)
        if image_path is None:
            stats.missing_images += 1
            logger.warning("Skipping '%s': image file not found in '%s'.", image_name, input_root)
            continue

        if is_undefined_attribute(scene_raw):
            resolved_scene = DEFAULT_SCENE
            stats.defaulted_scene_count += 1
        else:
            resolved_scene = str(scene_raw).strip()

        resolved_weather = (
            "undefined" if is_undefined_attribute(weather_raw) else str(weather_raw).strip().lower()
        )
        resolved_time = (
            "undefined" if is_undefined_attribute(time_raw) else str(time_raw).strip().lower()
        )

        labels_raw = entry.get("labels")
        if require_labels and (not isinstance(labels_raw, list)
                               or not all(isinstance(label, dict) for label in labels_raw)):
            stats.malformed_records += 1
            logger.warning("Skipping '%s': invalid or missing labels list.", image_name)
            continue
        labels_list = copy.deepcopy(labels_raw) if isinstance(labels_raw, list) else []

        samples.append(
            SampleRecord(
                name=image_name,
                image_id=Path(image_name).stem,
                image_path=image_path,
                source_attributes={
                    "scene": resolved_scene,
                    "weather": resolved_weather,
                    "timeofday": resolved_time,
                },
                labels=labels_list,
                raw_record=copy.deepcopy(entry),
            )
        )
        stats.loaded_count += 1

    return samples, stats
