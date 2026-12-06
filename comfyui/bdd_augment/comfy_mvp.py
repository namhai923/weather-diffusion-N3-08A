"""D+ weather conversion shared by the HTML UI and BDD100K batch runs."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from .comfy import WORKFLOW_VERSION, ComfyClient, ComfyError, ComfyModels, build_workflow
from .config import DEFAULT_SCENE, VALID_DENSITIES, is_undefined_attribute
from .data_loader import SampleRecord, parse_bdd_records
from .exporter import build_augmented_record, build_output_filename, sanitize_filename_token
from .preprocessors import (
    DepthEstimator,
    apply_weather_time_prior,
    extract_canny_map,
    precipitation_layer,
)
from .prompt_generator import TIME_DESCRIPTIONS, WEATHER_DESCRIPTIONS, PromptPair, generate_prompts
from .quality import evaluate, is_small, label_box
from .road_surfaces import SURFACE_MODEL_ID
from .snow_cover import paint_snow_cover, retain_snow_cover, snow_cover_mask
from .wet_road import overcast_sky, paint_wet_road, rain_masks


@dataclass(frozen=True)
class WeatherEdit:
    weather: str | None = None
    timeofday: str | None = None
    density: str = "medium"
    seed: int = 42
    strength: float | None = None
    max_side: int = 1024
    steps: int = 24

    def __post_init__(self) -> None:
        if self.weather is None and self.timeofday is None:
            raise ValueError("Chọn ít nhất một điều kiện đích.")
        if self.density not in VALID_DENSITIES:
            raise ValueError("Mật độ phải là light, medium hoặc heavy.")
        if not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("Seed phải nằm trong khoảng 0–4294967295.")
        if self.strength is not None and not 0.15 <= self.strength <= 0.85:
            raise ValueError("Denoise phải nằm trong khoảng 0.15–0.85.")
        if not 512 <= self.max_side <= 1536 or not 12 <= self.steps <= 50:
            raise ValueError(
                "Cạnh suy luận phải trong khoảng 512–1536 và số bước trong khoảng 12–50."
            )


def read_image(content: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(content)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"} or getattr(image, "is_animated", False):
                raise ValueError("Chọn một ảnh JPEG, PNG hoặc WebP tĩnh.")
            if min(image.size) < 64 or image.width * image.height > 16_000_000:
                raise ValueError("Ảnh cần ít nhất 64 px mỗi cạnh và tối đa 16 megapixel.")
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Không đọc được ảnh đầu vào.") from exc


def match_labels(content: bytes, filename: str) -> dict[str, Any]:
    try:
        data = json.loads(content.decode("utf-8-sig"))
    except (ValueError, UnicodeError) as exc:
        raise ValueError("Không đọc được tệp JSON nhãn BDD100K.") from exc
    records = [data] if isinstance(data, dict) and "name" in data else parse_bdd_records(data)
    basename = PurePosixPath(filename.replace("\\", "/")).name
    matches = [
        row
        for row in records
        if isinstance(row, dict)
        and isinstance(row.get("name"), str)
        and PurePosixPath(row["name"].strip().replace("\\", "/")).name == basename
    ]
    if len(matches) != 1:
        raise ValueError(f"JSON phải có đúng một bản ghi khớp tên ảnh {basename}.")
    labels = matches[0].get("labels")
    if not isinstance(labels, list) or not all(isinstance(label, dict) for label in labels):
        raise ValueError("Bản ghi ảnh phải có trường labels hợp lệ.")
    return matches[0]


def source_attributes(record: dict[str, Any]) -> dict[str, str]:
    attrs = record.get("attributes")
    attrs = attrs if isinstance(attrs, dict) else {}
    return {
        key: fallback if is_undefined_attribute(attrs.get(key)) else str(attrs[key]).strip()
        for key, fallback in (
            ("scene", DEFAULT_SCENE),
            ("weather", "undefined"),
            ("timeofday", "undefined"),
        )
    }


def _protect_mask(
    size: tuple[int, int], boxes: list[tuple[float, float, float, float]]
) -> np.ndarray:
    w, h = size
    mask = np.zeros((h, w), dtype=np.float32)
    for x1, y1, x2, y2 in boxes:
        small = is_small((x1, y1, x2, y2))
        pad = 4 if small else 0
        region = mask[
            max(0, math.floor(y1) - pad) : math.ceil(y2) + pad,
            max(0, math.floor(x1) - pad) : math.ceil(x2) + pad,
        ]
        np.maximum(region, 1.0 if small else 0.66, out=region)
    blurred = cv2.GaussianBlur(mask, (0, 0), 3.5)
    # Preserve the core of even a one-pixel box and feather the area around it.
    return np.maximum(mask, blurred)


def _padded(image: Image.Image, canvas: tuple[int, int]) -> Image.Image:
    w, h = image.size
    return Image.fromarray(
        cv2.copyMakeBorder(
            np.asarray(image), 0, canvas[1] - h, 0, canvas[0] - w, cv2.BORDER_REPLICATE
        )
    )


def _composite(image: Image.Image, prior: Image.Image, protection: np.ndarray) -> Image.Image:
    if not protection.any():
        return image
    result = np.asarray(image, dtype=np.float32) / 255
    anchor = np.asarray(prior, dtype=np.float32) / 255
    # Retain fine object detail while smoothly matching the new scene lighting.
    sigma = 5
    detail = np.clip(anchor - cv2.GaussianBlur(anchor, (0, 0), sigma), -0.28, 0.28)
    result_low = cv2.GaussianBlur(result, (0, 0), sigma)
    weight = (0.82 * protection)[..., None]
    result = result * (1 - weight) + np.clip(result_low + detail, 0, 1) * weight
    return Image.fromarray(np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8))


def _apply_physics(
    image: Image.Image,
    depth: Image.Image,
    protection: np.ndarray,
    weather: str,
    timeofday: str,
    density: str,
    seed: int,
) -> Image.Image:
    if weather not in {"rainy", "foggy"}:
        return image
    result = np.asarray(image, dtype=np.float32) / 255
    disparity = np.asarray(depth.convert("L").resize(image.size), dtype=np.float32) / 255
    if weather == "foggy":
        transmission = np.exp(-1.55 * (1 - disparity) * (1 - 0.65 * protection))[..., None]
        airlight = 0.24 if timeofday == "night" else 0.82
        result = result * transmission + airlight * (1 - transmission)
    else:
        particles = precipitation_layer(image.size, weather, density, seed)
        # Distant streaks are faint; keep stronger streaks near the camera and off labels.
        particle_alpha = particles * (0.12 + 0.40 * disparity**1.35) * (1 - 0.93 * protection)
        result += (0.3 + 0.7 * result) * particle_alpha[..., None]
    return Image.fromarray(np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8))


@lru_cache(maxsize=1)
def _tokenizer() -> Any:
    from transformers import CLIPTokenizerFast

    return CLIPTokenizerFast.from_pretrained("openai/clip-vit-base-patch32")


def weather_prompt(prompts: PromptPair) -> tuple[str, str]:
    """D4: lead with the weather and fit each prompt inside one CLIP window."""
    lighting = TIME_DESCRIPTIONS[prompts.target_time]
    if prompts.target_weather == "rainy" and prompts.target_time == "daytime":
        lighting = "soft overcast daylight"
    weather = WEATHER_DESCRIPTIONS[prompts.target_weather]
    body = prompts.positive_prompt.split(f"{weather}, ", 1)[-1]
    positive = (
        f"{weather}, {lighting}, {body.split(', photorealistic', 1)[0]}, "
        f"realistic dashcam photo, same {prompts.scene}, same road and vehicles"
    )
    negative = f"missing vehicles, warped geometry, {prompts.negative_prompt}"
    tokenizer = _tokenizer()

    def fit(text: str) -> str:
        tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
        return text if len(tokens) <= 75 else tokenizer.decode(tokens[:75]).rstrip(", ")

    return fit(positive), fit(negative)


@dataclass
class Candidate:
    image: Image.Image
    output_name: str
    annotation: dict[str, Any] | None
    manifest: dict[str, Any]
    workflow: dict[str, Any]
    inputs: dict[str, Image.Image]
    before_physics: Image.Image | None = None

    def write(self, folder: Path, *, save_controls: bool = False) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.image.save(folder / self.output_name, quality=96, subsampling=0)
        write_json(folder / "manifest.json", self.manifest)
        write_json(folder / "workflow_api.json", self.workflow)
        if self.annotation is not None:
            write_json(folder / "labels_candidate.json", [self.annotation])
        if save_controls:
            if self.before_physics is not None:
                self.before_physics.save(folder / "before_physics.png")
            controls = folder / "workflow_inputs"
            controls.mkdir(exist_ok=True)
            for key, image in self.inputs.items():
                image.save(controls / f"{key}.png")


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class ComfyWeather:
    def __init__(self, client: ComfyClient, models: ComfyModels, depth: DepthEstimator) -> None:
        self.client, self.models, self.depth = client, models, depth
        self._validated = False

    @classmethod
    def from_env(cls) -> ComfyWeather:
        client = ComfyClient(
            os.getenv("COMFY_URL", "http://127.0.0.1:8188"),
            timeout=float(os.getenv("COMFY_TIMEOUT", "900")),
        )
        depth = DepthEstimator(
            device=os.getenv("BDD_DEPTH_DEVICE", "cpu"),
            model_id=os.getenv("BDD_DEPTH_MODEL") or None,
        )
        return cls(client, ComfyModels.from_env(), depth)

    def check(self) -> None:
        if not self._validated:
            self.client.check(self.models)
            self._validated = True

    def convert(
        self,
        source: Image.Image,
        filename: str,
        edit: WeatherEdit,
        record: dict[str, Any] | None,
        attrs: dict[str, str],
    ) -> Candidate:
        start = time.perf_counter()
        prompts = generate_prompts(
            attrs,
            target_time=edit.timeofday,
            target_weather=edit.weather,
            rain_density=edit.density,
            snow_density=edit.density,
            falling_snow=False,
            wet_road_rain=True,
        )
        self.check()
        width, height = source.size
        scale = min(1.0, edit.max_side / max(source.size))
        work_size = (max(8, round(width * scale)), max(8, round(height * scale)))
        canvas = tuple(math.ceil(dim / 8) * 8 for dim in work_size)
        work = source.resize(work_size, Image.Resampling.LANCZOS)
        labels = record["labels"] if record is not None else []
        valid = [
            (label, box) for label in labels if (box := label_box(label, source.size)) is not None
        ]
        protection = _protect_mask(source.size, [box for _, box in valid])
        depth = self.depth.estimate(work, target_size=work_size)
        weather_changed = prompts.target_weather != prompts.source_weather
        add_snow_cover = weather_changed and prompts.target_weather == "snowy"
        add_wet_road = weather_changed and prompts.target_weather == "rainy"
        prior = apply_weather_time_prior(
            source,
            depth,
            prompts.source_time,
            prompts.target_time,
            prompts.target_weather,
            rain_density=edit.density,
            snow_density="light" if edit.density == "light" else "medium",
            seed=edit.seed,
            include_particles=False,
            darken_road=not add_wet_road,
            labels=[label for label, _ in valid],
            apply_weather=weather_changed and prompts.target_weather != "foggy",
        )
        snow_mask = None
        rain_mask = None
        if add_snow_cover:
            snow_mask = snow_cover_mask(source, depth, protection, edit.density, edit.seed)
            if snow_mask.any():
                prior = paint_snow_cover(prior, snow_mask, prompts.target_time)
        elif add_wet_road:
            rain_mask, sky_mask = rain_masks(source, protection)
            if prompts.target_time == "daytime":
                prior = overcast_sky(prior, sky_mask, edit.density)
            prior = paint_wet_road(prior, rain_mask, depth, edit.density, edit.seed)
        work_prior = prior.resize(work_size, Image.Resampling.LANCZOS)
        inputs = {
            "prior": _padded(work_prior, canvas),
            "depth": _padded(depth, canvas),
            "canny": _padded(extract_canny_map(work, low_threshold=65, high_threshold=145), canvas),
        }
        if self.models.tile:
            inputs["tile"] = inputs["prior"]
        if valid:
            latent_mask = 1.0 - 0.97 * protection
            mask = Image.fromarray(np.rint(latent_mask * 255).astype(np.uint8))
            inputs["mask"] = _padded(mask.resize(work_size, Image.Resampling.BILINEAR), canvas)

        positive, negative = weather_prompt(prompts)
        job_id = uuid4().hex
        uploaded = {key: self.client.upload(image, key, job_id) for key, image in inputs.items()}
        denoise = edit.strength
        if denoise is None:
            denoise = 0.50 if prompts.source_time == prompts.target_time else 0.60
            if add_snow_cover:
                denoise = max(denoise, 0.57)
            if prompts.source_time == "night" and prompts.target_time != "night":
                denoise = 0.68
        graph = build_workflow(
            self.models,
            uploaded,
            positive,
            negative,
            seed=edit.seed,
            denoise=denoise,
            steps=edit.steps,
            prefix=f"bdd-weather/{job_id}/result",
            lock_boxes=bool(valid),
        )
        generated, prompt_id = self.client.run(graph)
        if generated.size != canvas:
            raise ComfyError(
                f"Kích thước ảnh ComfyUI {generated.size} khác kích thước graph {canvas}."
            )
        restored = generated.crop((0, 0, *work_size)).resize(source.size, Image.Resampling.LANCZOS)
        before_physics = _composite(restored, prior, protection)
        result = before_physics
        if snow_mask is not None and snow_mask.any():
            result = retain_snow_cover(before_physics, prior, snow_mask)
        elif weather_changed:
            if rain_mask is not None:
                result = paint_wet_road(
                    result, rain_mask, depth, edit.density, edit.seed, strength=0.32
                )
            result = _apply_physics(
                result,
                depth,
                protection,
                prompts.target_weather,
                prompts.target_time,
                edit.density,
                edit.seed,
            )
        stem = sanitize_filename_token(Path(filename).stem)[:80]
        output_name = build_output_filename(stem, prompts.target_time, prompts.target_weather)
        annotation = None
        if record is not None:
            sample = SampleRecord(filename, stem, Path(filename), attrs, labels, record)
            annotation = build_augmented_record(
                sample,
                output_name,
                prompts.target_time,
                prompts.target_weather,
                preserve_scene=True,
            )
        quality = evaluate(source, before_physics, result, labels, prompts)
        manifest = {
            "workflow_version": WORKFLOW_VERSION,
            "comfy_prompt_id": prompt_id,
            "source_name": filename,
            "output_name": output_name,
            "size": list(source.size),
            "inference_size": list(work_size),
            "canvas_size": list(canvas),
            "source": {"timeofday": prompts.source_time, "weather": prompts.source_weather},
            "target": {"timeofday": prompts.target_time, "weather": prompts.target_weather},
            "tile": self.models.tile,
            "depth_estimator": getattr(self.depth, "model_id", None),
            "snow_cover": (
                {
                    "surface_model": SURFACE_MODEL_ID,
                    "coverage_fraction": float((snow_mask > 0.1).mean()),
                }
                if snow_mask is not None
                else None
            ),
            "wet_road": (
                {
                    "surface_model": SURFACE_MODEL_ID,
                    "coverage_fraction": float((rain_mask > 0.1).mean()),
                }
                if rain_mask is not None
                else None
            ),
            "seed": edit.seed,
            "steps": edit.steps,
            "denoise": denoise,
            "density": edit.density,
            "locked_small_boxes": sum(is_small(box) for _, box in valid),
            "annotation_present": annotation is not None,
            "quality": quality,
            "elapsed_seconds": round(time.perf_counter() - start, 3),
        }
        return Candidate(
            result,
            output_name,
            annotation,
            manifest,
            graph,
            inputs,
            before_physics=before_physics if result is not before_physics else None,
        )
