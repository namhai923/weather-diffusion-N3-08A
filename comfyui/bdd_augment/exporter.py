"""Step 5: Save augmented images and export updated BDD100K JSON annotations."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

from .data_loader import SampleRecord
from .preprocessors import ControlMaps

_FILENAME_TOKEN_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def sanitize_filename_token(value: str) -> str:
    """Sanitize attribute values such as ``'dawn/dusk'`` for safe filenames."""
    cleaned = _FILENAME_TOKEN_RE.sub("_", value.strip().lower()).strip("_")
    return cleaned or "unknown"


def build_output_filename(
    image_id: str,
    target_time: str,
    target_weather: str,
    extension: str = ".jpg",
) -> str:
    """Build the output image filename ``{image_id}_to_{time}_{weather}.jpg``."""
    safe_time = sanitize_filename_token(target_time)
    safe_weather = sanitize_filename_token(target_weather)
    ext = extension if extension.startswith(".") else f".{extension}"
    return f"{image_id}_to_{safe_time}_{safe_weather}{ext}"


def build_augmented_record(
    sample: SampleRecord,
    output_filename: str,
    target_time: str,
    target_weather: str,
    *,
    preserve_scene: bool = False,
) -> dict[str, Any]:
    """Clone a BDD100K annotation record and update attributes while preserving labels."""
    record = copy.deepcopy(sample.raw_record)
    record["name"] = output_filename

    attributes = record.get("attributes")
    if not isinstance(attributes, dict):
        attributes = {}
        record["attributes"] = attributes

    attributes["timeofday"] = target_time
    attributes["weather"] = target_weather
    if not preserve_scene:
        attributes["scene"] = sample.source_attributes["scene"]

    # Ensure bounding boxes and polygons remain intact even if missing in raw input.
    if "labels" not in record or not isinstance(record["labels"], list):
        record["labels"] = copy.deepcopy(sample.labels)

    return record


class AugmentationExporter:
    """Handles writing augmented images, optional control maps, and labels JSON."""

    def __init__(self, output_dir: str | Path, append_labels: bool = False) -> None:
        self.output_dir = Path(output_dir)
        self.images_dir = self.output_dir / "images"
        self.control_maps_dir = self.output_dir / "control_maps"
        self.labels_path = self.output_dir / "labels_augmented.json"
        self.append_labels = append_labels

        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._records: list[dict[str, Any]] = []

        if self.append_labels and self.labels_path.is_file():
            with self.labels_path.open("r", encoding="utf-8") as fh:
                existing = json.load(fh)
            if isinstance(existing, list):
                self._records = existing

    def save_sample(
        self,
        sample: SampleRecord,
        augmented_image: Image.Image,
        target_time: str,
        target_weather: str,
        control_maps: ControlMaps | None = None,
        save_control_maps: bool = False,
    ) -> tuple[Path, dict[str, Any]]:
        """Save an augmented image and register its updated BDD100K annotation record."""
        output_filename = build_output_filename(
            image_id=sample.image_id,
            target_time=target_time,
            target_weather=target_weather,
        )
        output_image_path = self.images_dir / output_filename
        augmented_image.convert("RGB").save(
            output_image_path,
            format="JPEG",
            quality=95,
            subsampling=0,
        )

        if save_control_maps and control_maps is not None:
            self.control_maps_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(output_filename).stem
            control_maps.depth.save(self.control_maps_dir / f"{stem}_depth.png")
            control_maps.canny.save(self.control_maps_dir / f"{stem}_canny.png")

        record = build_augmented_record(
            sample=sample,
            output_filename=output_filename,
            target_time=target_time,
            target_weather=target_weather,
        )
        self._upsert_record(record)
        return output_image_path, record

    def _upsert_record(self, record: dict[str, Any]) -> None:
        """Insert or replace an existing record sharing the same output filename."""
        target_name = record["name"]
        for idx, existing in enumerate(self._records):
            if existing.get("name") == target_name:
                self._records[idx] = record
                return
        self._records.append(record)

    def write_labels(self) -> Path:
        """Flush accumulated augmented records to ``output/labels_augmented.json``."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        temp_path = self.labels_path.with_suffix(".json.tmp")
        with temp_path.open("w", encoding="utf-8") as fh:
            json.dump(self._records, fh, indent=2, ensure_ascii=False)
        temp_path.replace(self.labels_path)
        return self.labels_path
