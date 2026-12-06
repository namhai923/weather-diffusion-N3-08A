"""Settled snow on road shoulders and ground surfaces for the ComfyUI pipeline."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

SURFACE_MODEL_ID = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
# Ground opacity, width of the plowed-road fringe at 1280px, and minimum ground coverage.
SNOW_LEVELS = {"light": (0.68, 12, 0.25), "medium": (0.91, 34, 0.60), "heavy": (0.99, 58, 0.82)}
SNOW_LIGHT = {"daytime": 0.56, "dawn/dusk": 0.43, "night": 0.19}


@lru_cache(maxsize=1)
def _surface_model():
    processor = AutoImageProcessor.from_pretrained(SURFACE_MODEL_ID, use_fast=False)
    model = AutoModelForSemanticSegmentation.from_pretrained(SURFACE_MODEL_ID).eval()
    return processor, model


def _surface_masks(image: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    processor, model = _surface_model()
    work = image.copy()
    work.thumbnail((896, 896), Image.Resampling.LANCZOS)
    inputs = processor(images=work, do_resize=False, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits[0]
        scores = torch.nn.functional.interpolate(
            logits[None], size=(work.height, work.width), mode="bilinear", align_corners=False
        )[0]
        labels = scores.argmax(dim=0).to(torch.uint8).numpy()
    labels = cv2.resize(labels, image.size, interpolation=cv2.INTER_NEAREST)
    ids = {name.lower(): int(index) for index, name in model.config.id2label.items()}
    ground = (labels == ids["sidewalk"]) | (labels == ids["terrain"])
    border = (labels == ids["fence"]) | (labels == ids["wall"])
    return labels == ids["road"], ground, border


def _remove_small_regions(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    _, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    keep = stats[:, cv2.CC_STAT_AREA] >= min_pixels
    keep[0] = False
    return keep[components]


def snow_cover_mask(
    image: Image.Image, depth: Image.Image, protection: np.ndarray, density: str, seed: int
) -> np.ndarray:
    """Mark walkable ground and a narrow fringe next to plowed lanes in image coordinates."""
    road, ground, border = _surface_masks(image)
    width, height = image.size
    min_pixels = max(8, width * height // 3000)
    ground = _remove_small_regions(ground, min_pixels)
    border = _remove_small_regions(border, min_pixels)
    scale = width / 1280.0
    opacity, shoulder_width, ground_floor = SNOW_LEVELS[density]
    disparity = np.asarray(depth.convert("L").resize(image.size), dtype=np.float32) / 255.0

    # Distance to known ground or barriers keeps the middle of a plowed road dark.
    distance = cv2.distanceTransform((~(ground | border)).astype(np.uint8), cv2.DIST_L2, 5)
    row = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    perspective = np.maximum(disparity, np.clip((row - 0.24) * 1.8, 0.0, 1.0))
    fringe_width = shoulder_width * scale * (0.24 + 0.76 * perspective)
    lane_room = cv2.distanceTransform(road.astype(np.uint8), cv2.DIST_L2, 5).max(axis=1)[:, None]
    fringe_width = np.maximum(1.5, np.minimum(fringe_width, 0.5 * lane_room))
    shoulder = np.sqrt(np.clip(1.0 - distance / fringe_width, 0.0, 1.0)) * road

    # Snow can rest on the upper lip of a wall or guardrail beside the road.
    lip_height = max(1, round((shoulder_width / 7) * scale))
    above = np.pad(border, ((lip_height, 0), (0, 0)))[:-lip_height]
    road_distance = cv2.distanceTransform((~road).astype(np.uint8), cv2.DIST_L2, 5)
    lip = border & ~above & (road_distance < max(3, 32 * scale))

    rng = np.random.default_rng(seed)
    patches = rng.random((max(3, height // 44), max(3, width // 44)), dtype=np.float32)
    patches = cv2.resize(patches, image.size, interpolation=cv2.INTER_LINEAR)
    patch_coverage = ground_floor + (1.0 - ground_floor) * np.clip(2.2 * (patches - 0.34), 0.0, 1.0)
    surfaces = np.maximum(ground | lip, shoulder * 0.94)
    mask = opacity * patch_coverage * surfaces
    mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(0.55, 0.95 * scale))
    keep_objects = 1.0 - np.clip(protection / 0.66, 0.0, 1.0)
    hood_fade = np.clip((0.92 - row) / 0.11, 0.0, 1.0)
    return mask * (ground | road | lip) * keep_objects * hood_fade


def paint_snow_cover(image: Image.Image, mask: np.ndarray, timeofday: str) -> Image.Image:
    """Use existing light and texture to render surfaces with higher snow reflectance."""
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    luminance = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lighting = cv2.GaussianBlur(luminance, (0, 0), 3)
    texture = luminance - lighting
    gray = np.clip(SNOW_LIGHT[timeofday] + lighting * 0.48 + texture * 0.32, 0.0, 0.96)
    snow = gray[..., None] * np.array([0.94, 0.98, 1.04], dtype=np.float32)
    result = rgb + (snow - rgb) * mask[..., None]
    return Image.fromarray(np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8))


def retain_snow_cover(image: Image.Image, prior: Image.Image, mask: np.ndarray) -> Image.Image:
    """Restore weak snow only where diffusion has darkened the prepared ground."""
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    prepared = np.asarray(prior, dtype=np.float32) / 255.0
    lift = cv2.cvtColor(prepared - rgb, cv2.COLOR_RGB2GRAY)
    amount = np.clip(lift / 0.10, 0.0, 1.0) * (0.96 * np.sqrt(mask))
    result = rgb + (prepared - rgb) * amount[..., None]
    return Image.fromarray(np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8))
