"""Geometry-preserving wet asphalt and diffuse reflections for rainy scenes."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .road_surfaces import surface_masks

# Darkening and reflected-light strength for the water film on asphalt.
RAIN_FILM = {"light": (0.19, 0.25), "medium": (0.33, 0.40), "heavy": (0.44, 0.52)}
SKY_DESATURATION = {"light": 0.55, "medium": 0.76, "heavy": 0.90}


def rain_masks(image: Image.Image, protection: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    road, _, _, sky = surface_masks(image)
    scale = image.width / 1280.0
    edge_kernel = np.ones((3, 3), dtype=np.uint8)
    road_core = cv2.erode(road.astype(np.float32), edge_kernel)
    mask = cv2.GaussianBlur(road_core, (0, 0), max(1.0, 5.0 * scale))
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kernel_size = max(3, round(17 * scale) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    local_white = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(hsv)
    yellow = (hue >= 12) & (hue <= 38) & (saturation > 145) & (value > 160)
    white = (gray > 210) & (saturation < 70)
    markings = (local_white >= 24) & (white | yellow)
    markings = cv2.dilate(markings.astype(np.float32), edge_kernel)
    markings = cv2.GaussianBlur(markings, (0, 0), max(0.45, 0.9 * scale))
    preserve_boxes = 1.0 - np.clip(protection / 0.66, 0.0, 1.0)
    row = np.linspace(0.0, 1.0, image.height, dtype=np.float32)[:, None]
    hood_fade = np.clip((0.93 - row) / 0.12, 0.0, 1.0)
    sky_core = cv2.erode(sky.astype(np.float32), edge_kernel)
    sky_mask = cv2.GaussianBlur(sky_core, (0, 0), max(1.0, 3.5 * scale))
    return mask * (1 - markings) * preserve_boxes * hood_fade, sky_mask * preserve_boxes


def overcast_sky(image: Image.Image, mask: np.ndarray, density: str) -> Image.Image:
    rgb = np.asarray(image, dtype=np.float32)
    luminance = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = luminance[..., None] * np.array([0.96, 0.99, 1.035], dtype=np.float32)
    result = rgb + (gray - rgb) * (SKY_DESATURATION[density] * mask[..., None])
    return Image.fromarray(np.rint(np.clip(result, 0, 255)).astype(np.uint8))


def paint_wet_road(
    image: Image.Image,
    mask: np.ndarray,
    depth: Image.Image,
    density: str,
    seed: int,
    *,
    strength: float = 1.0,
) -> Image.Image:
    """Darken the asphalt grain and blend diffuse reflection into uneven wet patches."""
    if not mask.any():
        return image
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    darkening, reflectivity = RAIN_FILM[density]
    disparity = np.asarray(depth.convert("L").resize(image.size), dtype=np.float32) / 255.0
    rng = np.random.default_rng(seed)
    roughness = rng.random(
        (max(4, image.height // 145), max(8, image.width // 56)), dtype=np.float32
    )
    roughness = cv2.resize(roughness, image.size, interpolation=cv2.INTER_CUBIC)
    wet_patches = np.clip((roughness - 0.36) * 1.7, 0, 1)

    luminance = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[..., None]
    asphalt = (0.82 * rgb + 0.18 * luminance) * (1 - darkening)
    sky_tone = np.percentile(rgb[: max(1, image.height // 5), :], 76, axis=(0, 1))
    ambient = np.clip(sky_tone * np.array([0.78, 0.84, 0.93]), 0.0, 1.0).astype(np.float32)
    grazing = 0.60 + 0.40 * (1.0 - disparity)
    reflected = reflectivity * wet_patches * grazing
    wet = asphalt + (ambient - asphalt) * reflected[..., None]
    result = rgb + (wet - rgb) * (strength * mask[..., None])
    return Image.fromarray(np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8))
