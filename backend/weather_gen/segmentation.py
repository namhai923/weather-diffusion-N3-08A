"""Segmentation adapters: SegFormer-B0 ADE20K in ONNX (SegFormer) and a stand-in that never
segments (NoSegmentation). Both return a SceneSegmentation, the masks every prior reads.
"""

import os
from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPException as HTTPProtocolError
from pathlib import Path
from typing import Callable, Optional
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image

from .imaging import LUMA_WEIGHTS, adjust_exposure

# SegFormer ONNX cache; WEATHER_DIFFUSION_CACHE moves it (e.g. onto a Modal Volume)
CACHE_DIR = Path(os.getenv("WEATHER_DIFFUSION_CACHE") or Path.home() / ".cache" / "weather_diffusion")

# ADE20K 0-based class indices from SegFormer-B0
_ADE_NON_SKY_OBSTACLES = (
    1, 4, 9, 12, 17, 20, 25, 32, 43, 48, 52, 53, 61, 66, 72,
    80, 83, 84, 87, 93, 102, 116, 127, 136,
)
# Exclude streetlight (87) and pole (93) so overhead streetlamps can be turned off in night->day.
_ADE_FOREGROUND_OBJECTS = (12, 20, 43, 80, 83, 102, 116, 127, 136)

SEG_MODEL_URL = (
    "https://huggingface.co/optimum/segformer-b0-finetuned-ade-512-512/resolve/"
    "bc01a2c52665fff5002aa58ec18381ae7444b4f2/model.onnx"
)
SEG_MODEL_SHA256 = "3a89102115fe3c16230502437b894844ba50cde6f7c800f9884e87c360bcbfc9"
SEG_MODEL_BYTES = 15_142_813  # exact size of the ONNX file; read no more than this


class SegModelUnavailable(RuntimeError):
    """The segmentation model failed its checksum, or an earlier load already failed."""


# What SegFormer.load treats as "segmentation unavailable" (priors then run without it).
# Other errors (bugs, ONNX runtime faults) propagate.
SEG_LOAD_ERRORS = (OSError, ImportError, HTTPProtocolError, SegModelUnavailable)


def build_onnx_session():
    """ONNX Runtime session for SegFormer-B0 ADE20K: from CACHE_DIR if the file there passes
    its sha256 check, else downloaded (and cached when CACHE_DIR is writable)."""
    import onnxruntime as ort

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached_path = CACHE_DIR / "segformer_b0_ade_512.onnx"
    model_bytes = None
    if cached_path.is_file():
        data = cached_path.read_bytes()
        if sha256(data).hexdigest() == SEG_MODEL_SHA256:
            model_bytes = data

    if model_bytes is None:
        with urlopen(SEG_MODEL_URL, timeout=30) as response:
            model_bytes = response.read(SEG_MODEL_BYTES)
        if sha256(model_bytes).hexdigest() != SEG_MODEL_SHA256:
            raise SegModelUnavailable("segmentation model download is incomplete or the wrong version (sha256 mismatch)")
        try:
            cached_path.write_bytes(model_bytes)
        except OSError as e:  # still usable from memory; the next process downloads it again
            print(f"[weather_gen] could not cache the segmentation model at {cached_path} ({e})")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(model_bytes, options, providers=["CPUExecutionProvider"])


@dataclass(frozen=True)
class SceneSegmentation:
    """What segmentation found in one image (arrays at image size, rows x cols).

    Always complete: without a model (unavailable()) the masks are empty, the optional
    masks and the scene class are None, and error says why, so every prior still runs."""

    sky_margin: np.ndarray  # float32 sky logit minus the best other class (> 0 = sky)
    obstacle_prob: np.ndarray  # float32 0..1, blurred non-sky obstacle classes
    fg_object_mask: np.ndarray  # uint8 vehicles, people and other foreground objects
    road_mask: np.ndarray  # uint8
    streetlight_mask: np.ndarray  # uint8
    # None without a model: the priors fall back to colour heuristics
    snow_surface_mask: Optional[np.ndarray] = None  # uint8 grass, sidewalk, earth, field
    vehicle_mask: Optional[np.ndarray] = None  # uint8 car, bus, truck
    scene: Optional[str] = None  # "city street", "highway", "residential" or "tunnel"
    error: Optional[str] = None  # why segmentation is unavailable (None when it ran)

    @property
    def available(self) -> bool:
        return self.error is None

    @classmethod
    def unavailable(cls, size: tuple[int, int], error: str) -> "SceneSegmentation":
        """Empty segmentation for an image of size (w, h), with the reason."""
        w, h = size
        return cls(
            sky_margin=np.zeros((h, w), dtype=np.float32),
            obstacle_prob=np.zeros((h, w), dtype=np.float32),
            fg_object_mask=np.zeros((h, w), dtype=np.uint8),
            road_mask=np.zeros((h, w), dtype=np.uint8),
            streetlight_mask=np.zeros((h, w), dtype=np.uint8),
            error=error,
        )


# Overlay colours (RGB) for colorize_segmentation, drawn in this order.
SEGMENTATION_COLOURS = (
    ("sky", (96, 165, 250)),
    ("road", (167, 139, 250)),
    ("snow_surface", (134, 239, 172)),
    ("vehicle", (251, 146, 60)),
    ("streetlight", (250, 204, 21)),
)


def colorize_segmentation(seg: SceneSegmentation, img: Image.Image) -> Optional[Image.Image]:
    """The photo, dimmed, with what segmentation found painted on top (sky blue, road violet,
    snow-ready ground green, vehicles and other foreground objects orange, street lights
    yellow). None when segmentation did not run."""
    if not seg.available:
        return None
    base = np.asarray(img.convert("RGB"), dtype=np.float32) * 0.45
    h, w = base.shape[:2]
    masks = {
        "sky": seg.sky_margin > 0,
        "road": seg.road_mask > 0,
        "snow_surface": seg.snow_surface_mask > 0 if seg.snow_surface_mask is not None else None,
        "vehicle": (seg.vehicle_mask if seg.vehicle_mask is not None else seg.fg_object_mask) > 0,
        "streetlight": seg.streetlight_mask > 0,
    }
    for name, colour in SEGMENTATION_COLOURS:
        mask = masks[name]
        if mask is None:
            continue
        if mask.shape != (h, w):
            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        base[mask] = base[mask] * 0.35 + np.asarray(colour, dtype=np.float32) * 0.65
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))


class SegFormer:
    """SegFormer-B0 ADE20K (ONNX, CPU). Loaded once on first use; a failed load is remembered
    (error) and re-raised without retrying the 30 s download on every image. Set error to
    None to retry. build makes the ONNX session (replaceable in tests)."""

    def __init__(self, build: Callable = build_onnx_session) -> None:
        self._build = build
        self._session = None
        self.error: Optional[str] = None  # set after one failed load

    def load(self):
        """The ONNX session. Raises one of SEG_LOAD_ERRORS when the model is unavailable."""
        if self._session is not None:
            return self._session
        if self.error is not None:
            raise SegModelUnavailable(f"segmentation model unavailable: {self.error}")
        try:
            self._session = self._build()
        except SEG_LOAD_ERRORS as e:
            self.error = f"{type(e).__name__}: {e}"
            print(f"[weather_gen] segmentation model unavailable ({self.error}); scene priors are off")
            raise
        return self._session

    def segment(self, img: Image.Image, *, daylight_source: bool = False) -> SceneSegmentation:
        """Segmentation of img. Night sources are also segmented at +2.4 EV and blended."""
        w, h = img.size
        try:
            model = self.load()
        except SEG_LOAD_ERRORS:
            return SceneSegmentation.unavailable(img.size, self.error)

        scale = 512 / max(w, h)
        in_size = (max(64, 32 * round(w * scale / 32)), max(64, 32 * round(h * scale / 32)))

        def _infer_logits(ev: float) -> np.ndarray:
            prev = (img if ev == 0 else adjust_exposure(img, ev)).resize(in_size, Image.Resampling.BILINEAR)
            px = np.asarray(prev, dtype=np.float32) / 255.0
            px = (px - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
            (logits,) = model.run(None, {"pixel_values": px.transpose(2, 0, 1)[None].astype(np.float32)})
            return logits[0]

        if daylight_source:
            logits = _infer_logits(0.0)
        else:
            logits = 0.35 * _infer_logits(0.0) + 0.65 * _infer_logits(2.4)

        cls_small = logits.argmax(axis=0).astype(np.uint8)
        cls_map = cv2.resize(cls_small, (w, h), interpolation=cv2.INTER_NEAREST)

        other_max = np.maximum(logits[:2].max(axis=0), logits[3:].max(axis=0))
        sky_margin = cv2.resize(logits[2] - other_max, (w, h), interpolation=cv2.INTER_LINEAR)

        rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
        luma = rgb @ LUMA_WEIGHTS
        gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 3.0)

        real_signal = np.ones((h, w), dtype=bool) if daylight_source else ((luma >= 11.0) | (grad_mag >= 2.0))
        obs_raw = (np.isin(cls_map, _ADE_NON_SKY_OBSTACLES) & real_signal).astype(np.float32)
        obstacle_prob = cv2.GaussianBlur(obs_raw, (0, 0), max(3.0, min(w, h) / 150.0))

        fg_object_mask = (np.isin(cls_map, _ADE_FOREGROUND_OBJECTS) & real_signal).astype(np.uint8)
        road_mask = (cls_map == 6).astype(np.uint8)
        streetlight_mask = (cls_map == 87).astype(np.uint8)

        # Road scene classification from the SegFormer classes
        frac = lambda ids: float(np.isin(cls_map, ids).mean())
        sky_f, ceil_f = frac((2,)), frac((5,))
        building_f, house_f, tree_f = frac((1,)), frac((25,)), frac((4, 17))
        if ceil_f > 0.08 and sky_f < 0.02:
            scene = "tunnel"
        elif building_f > 0.16:
            scene = "city street"
        elif house_f > 0.03 or (tree_f > 0.18 and building_f > 0.03):
            scene = "residential"
        else:
            scene = "highway"
        return SceneSegmentation(
            sky_margin=sky_margin,
            obstacle_prob=obstacle_prob,
            fg_object_mask=fg_object_mask,
            road_mask=road_mask,
            streetlight_mask=streetlight_mask,
            snow_surface_mask=np.isin(cls_map, (9, 11, 13, 29)).astype(np.uint8),  # grass, sidewalk, earth, field
            vehicle_mask=np.isin(cls_map, (20, 80, 83)).astype(np.uint8),  # car, bus, truck
            scene=scene,
        )


class NoSegmentation:
    """Stand-in that never segments (tests, offline hosts): every image gets
    SceneSegmentation.unavailable with error = reason."""

    def __init__(self, reason: str = "segmentation disabled") -> None:
        self.error: Optional[str] = reason

    def load(self):
        raise SegModelUnavailable(f"segmentation model unavailable: {self.error}")

    def segment(self, img: Image.Image, *, daylight_source: bool = False) -> SceneSegmentation:
        return SceneSegmentation.unavailable(img.size, self.error)
