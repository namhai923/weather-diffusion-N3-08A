"""Step 3: Multi-ControlNet conditioning extractors (Depth + Canny)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from .config import DEPTH_MODEL_IDS, DepthBackend

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ControlMaps:
    """Pair of spatially aligned conditioning images for Multi-ControlNet."""

    depth: Image.Image
    canny: Image.Image


def resolve_torch_device(device: str = "auto") -> torch.device:
    """Resolve ``'auto'``, ``'cuda'``, or ``'cpu'`` into a ``torch.device``."""
    normalized = device.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
    return torch.device(normalized)


def extract_canny_map(
    image: Image.Image,
    target_size: tuple[int, int] | None = None,
    low_threshold: int = 100,
    high_threshold: int = 200,
    suppress_mask: np.ndarray | None = None,
) -> Image.Image:
    """Extract a 3-channel RGB Canny edge map aligned to ``target_size``.

    Resizing happens *before* edge detection so thin 1-pixel lane markings and
    traffic sign edges remain sharp at the model inference resolution.
    """
    if low_threshold < 0 or high_threshold <= low_threshold:
        raise ValueError(
            "Canny thresholds must satisfy 0 <= low < high, "
            f"got ({low_threshold}, {high_threshold})."
        )

    rgb_image = image.convert("RGB")
    if target_size is not None and rgb_image.size != target_size:
        rgb_image = rgb_image.resize(target_size, Image.Resampling.LANCZOS)

    rgb_array = np.asarray(rgb_image, dtype=np.uint8)
    gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, threshold1=low_threshold, threshold2=high_threshold)
    if suppress_mask is not None and suppress_mask.shape == edges.shape:
        edges = np.where(suppress_mask > 0, 0, edges).astype(np.uint8)
    edges_rgb = np.stack([edges, edges, edges], axis=-1)
    return Image.fromarray(edges_rgb, mode="RGB")


def _normalize_depth_tensor(depth_tensor: torch.Tensor, target_hw: tuple[int, int]) -> Image.Image:
    """Interpolate predicted disparity/depth to ``(H, W)`` and map to 8-bit RGB.

    Depth-Anything and MiDaS output relative inverse depth (closer objects have
    higher values, distant sky has lower values), which matches the convention
    expected by ControlNet Depth models (white = near, black = far).
    """
    if depth_tensor.ndim == 2:
        depth_4d = depth_tensor.unsqueeze(0).unsqueeze(0)
    elif depth_tensor.ndim == 3:
        depth_4d = depth_tensor.unsqueeze(1)
    elif depth_tensor.ndim == 4:
        depth_4d = depth_tensor
    else:
        raise ValueError(f"Unexpected depth tensor shape: {tuple(depth_tensor.shape)}")

    raw_span = float((depth_4d.max() - depth_4d.min()).item())
    if raw_span < 1e-5:
        zeros = np.zeros((*target_hw, 3), dtype=np.uint8)
        return Image.fromarray(zeros, mode="RGB")

    resized = F.interpolate(
        depth_4d.float(),
        size=target_hw,
        mode="bicubic",
        align_corners=False,
    ).squeeze()

    depth_np = resized.detach().cpu().numpy()
    d_min = float(depth_np.min())
    d_max = float(depth_np.max())
    denom = d_max - d_min
    if denom < max(1e-5, 1e-5 * max(abs(d_min), abs(d_max))):
        normalized = np.zeros(depth_np.shape, dtype=np.uint8)
    else:
        scaled = (depth_np - d_min) / denom
        normalized = np.clip(scaled * 255.0, 0.0, 255.0).astype(np.uint8)

    depth_rgb = np.stack([normalized, normalized, normalized], axis=-1)
    return Image.fromarray(depth_rgb, mode="RGB")


class DepthEstimator:
    """Monocular depth map extractor supporting Depth-Anything and MiDaS backends."""

    def __init__(
        self,
        backend: DepthBackend = "depth_anything",
        model_id: str | None = None,
        device: str = "auto",
        processor: Any | None = None,
        model: Any | None = None,
    ) -> None:
        if backend not in DEPTH_MODEL_IDS:
            raise ValueError(
                f"Unsupported depth backend '{backend}'. Choose 'depth_anything' or 'midas'."
            )
        self.backend: DepthBackend = backend
        self.model_id = model_id or DEPTH_MODEL_IDS[backend]
        self.device = resolve_torch_device(device)
        self._processor = processor
        self._model = model

    def load(self) -> None:
        """Lazily load the Transformers depth processor and model."""
        if self._processor is not None and self._model is not None:
            return
        logger.info("Loading depth estimator (%s): %s", self.backend, self.model_id)
        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
        self._model.to(self.device)
        self._model.eval()

    def estimate(
        self,
        image: Image.Image,
        target_size: tuple[int, int] | None = None,
    ) -> Image.Image:
        """Estimate a 3-channel RGB depth map aligned to ``target_size`` (W, H)."""
        self.load()
        assert self._processor is not None and self._model is not None

        rgb_image = image.convert("RGB")
        out_w, out_h = target_size if target_size is not None else rgb_image.size

        inputs = self._processor(images=rgb_image, return_tensors="pt")
        tensor_inputs = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()
        }

        with torch.inference_mode():
            outputs = self._model(**tensor_inputs)
            predicted_depth = outputs.predicted_depth

        return _normalize_depth_tensor(predicted_depth, target_hw=(out_h, out_w))


class ControlNetPreprocessor:
    """Extracts aligned Depth and Canny control maps for Multi-ControlNet."""

    def __init__(
        self,
        depth_estimator: DepthEstimator,
        canny_low_threshold: int = 100,
        canny_high_threshold: int = 200,
    ) -> None:
        self.depth_estimator = depth_estimator
        self.canny_low_threshold = canny_low_threshold
        self.canny_high_threshold = canny_high_threshold

    def extract_conditions(
        self,
        image: Image.Image,
        target_size: tuple[int, int],
    ) -> ControlMaps:
        """Compute Depth and Canny conditioning maps at ``target_size`` (W, H)."""
        depth_map = self.depth_estimator.estimate(image, target_size=target_size)
        canny_map = extract_canny_map(
            image,
            target_size=target_size,
            low_threshold=self.canny_low_threshold,
            high_threshold=self.canny_high_threshold,
        )
        return ControlMaps(depth=depth_map, canny=canny_map)


def build_sky_glare_mask(
    rgb_u8: np.ndarray,
    depth_map: Image.Image,
    labels: list[dict[str, Any]] | None = None,
    orig_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Detect night streetlight/glare halos in distant sky while protecting labeled boxes."""
    h, w = rgb_u8.shape[:2]
    depth_l = depth_map.convert("L").resize((w, h), Image.Resampling.BILINEAR)
    depth_f = np.asarray(depth_l, dtype=np.float32) / 255.0
    far_mask = np.clip((0.38 - depth_f) / 0.38, 0.0, 1.0)

    l_raw = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)[..., 0]
    glare = ((l_raw > 185) & (far_mask > 0.20)).astype(np.uint8) * 255

    def _clear_labeled_boxes(mask_arr: np.ndarray) -> np.ndarray:
        if not labels:
            return mask_arr
        src_w, src_h = orig_size if orig_size is not None else (w, h)
        sx, sy = w / max(1, src_w), h / max(1, src_h)
        for lbl in labels:
            box = lbl.get("box2d") if isinstance(lbl, dict) else None
            if not isinstance(box, dict):
                continue
            x1 = max(0, min(w, int(round(float(box["x1"]) * sx))))
            y1 = max(0, min(h, int(round(float(box["y1"]) * sy))))
            x2 = max(0, min(w, int(round(float(box["x2"]) * sx))))
            y2 = max(0, min(h, int(round(float(box["y2"]) * sy))))
            if x2 > x1 and y2 > y1:
                mask_arr[y1:y2, x1:x2] = 0
        return mask_arr

    glare = _clear_labeled_boxes(glare)
    if int(glare.sum()) == 0:
        return glare
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dilated = cv2.dilate(glare, kernel, iterations=1)
    return np.asarray(_clear_labeled_boxes(dilated), dtype=np.uint8)


def _relight_night_to_day(
    out: np.ndarray,
    far_mask: np.ndarray,
    target_weather: str,
    glare_mask: np.ndarray | None = None,
    seed: int | None = 42,
) -> np.ndarray:
    """Lift dark night scenes to daylight, turning sky glare into natural clouds."""
    rgb_u8 = np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)
    if glare_mask is not None and int(glare_mask.sum()) > 0:
        inpainted_u8 = np.asarray(
            cv2.inpaint(rgb_u8, glare_mask, inpaintRadius=15, flags=cv2.INPAINT_TELEA),
            dtype=np.uint8,
        )
    else:
        inpainted_u8 = rgb_u8

    lab = cv2.cvtColor(inpainted_u8, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Smooth crushed shadow noise before lifting luminance
    l_chan = lab[..., 0]
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_chan.astype(np.uint8)).astype(np.float32)
    l_lifted = np.clip(0.50 * l_clahe + 0.50 * np.power(l_chan / 255.0, 0.65) * 255.0, 0, 230)
    lab[..., 0] = l_lifted

    # Neutralize warm orange sodium-vapor streetlamp cast toward natural daylight
    b_chan = lab[..., 2]
    warm_excess = np.maximum(0.0, b_chan - 134.0)
    lab[..., 2] = np.clip(b_chan - 0.55 * warm_excess, 100.0, 165.0)

    rgb_lifted = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    res = rgb_lifted.astype(np.float32) / 255.0

    # Replace pitch-black distant night sky with daytime sky + soft cloud texture
    h, w = res.shape[:2]
    rng = np.random.default_rng(0 if seed is None else seed)
    cloud_tex = cv2.GaussianBlur(
        cv2.resize(rng.random((max(4, h // 16), max(4, w // 16))).astype(np.float32), (w, h)),
        (31, 31),
        0,
    )[..., None]
    sky_base = (
        np.array([0.62, 0.76, 0.92], dtype=np.float32)
        if target_weather in ("clear", "partly cloudy")
        else np.array([0.74, 0.77, 0.80], dtype=np.float32)
    )
    sky_with_clouds = np.clip(sky_base * (0.88 + 0.24 * cloud_tex), 0.0, 1.0)
    sky_blend = np.clip(far_mask * 0.75, 0.0, 0.78)
    res = res * (1.0 - sky_blend) + sky_with_clouds * sky_blend
    return res


def _motion_blur_kernel(length: int, angle_deg: float) -> np.ndarray:
    """Create a 2D directional motion blur kernel for angled rain streaks."""
    ksize = max(3, length | 1)
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle_deg, 1.0)
    rotated = cv2.warpAffine(kernel, rot, (ksize, ksize))
    s = float(rotated.sum())
    return rotated / s if s > 0 else kernel


_RAIN = {
    "light": (0.989, 0.14, 0.16, 11, 0.0),
    "medium": (0.976, 0.22, 0.24, 15, 0.35),
    "heavy": (0.956, 0.32, 0.34, 21, 0.85),
}
_SNOW = {
    "light": (0.990, 0.22, 0.0),
    "medium": (0.976, 0.34, 0.30),
    "heavy": (0.954, 0.48, 1.05),
}


def precipitation_layer(
    size: tuple[int, int],
    weather: str,
    density: str,
    seed: int | None,
) -> np.ndarray:
    """Return the B rain/snow brightness layer in source coordinates."""
    w, h = size
    rng = np.random.default_rng(0 if seed is None else seed)
    if weather == "rainy":
        threshold, _, alpha, length, _ = _RAIN.get(density, _RAIN["medium"])
        noise = (rng.random((h, w)) > threshold).astype(np.float32)
        streaks = cv2.filter2D(noise, -1, _motion_blur_kernel(length, 78.0))
        return streaks * (alpha / max(float(streaks.max()), 1e-4))
    if weather == "snowy":
        threshold, alpha, _ = _SNOW.get(density, _SNOW["medium"])
        near_threshold = min(0.996, threshold + 0.014)
        far = (rng.random((max(1, h // 2), max(1, w // 2))) > threshold).astype(np.float32)
        near = (rng.random((max(1, h // 5), max(1, w // 5))) > near_threshold).astype(np.float32)
        far_full = cv2.resize(far, (w, h), interpolation=cv2.INTER_LINEAR)
        near_full = cv2.resize(near, (w, h), interpolation=cv2.INTER_NEAREST)
        near_full = cv2.GaussianBlur(near_full, (5, 5), 0)
        return np.clip(far_full * 0.65 + near_full * 0.85, 0.0, 1.0) * alpha
    return np.zeros((h, w), dtype=np.float32)


def apply_weather_time_prior(
    image: Image.Image,
    depth_map: Image.Image,
    source_time: str,
    target_time: str,
    target_weather: str,
    rain_density: str = "medium",
    snow_density: str = "medium",
    seed: int | None = 42,
    *,
    include_particles: bool = True,
    apply_weather: bool = True,
    darken_road: bool = True,
    labels: list[dict[str, Any]] | None = None,
    label_size: tuple[int, int] | None = None,
) -> Image.Image:
    """Apply a geometry-preserving photometric prior to guide Img2Img latents.

    Depth and Canny maps are extracted from the *unmodified* original image so
    structure remains locked, while the RGB initialization passed to Img2Img VAE
    receives physically grounded exposure/sky/fog/precipitation cues.
    """
    rgb = image.convert("RGB")
    w, h = rgb.size
    out = np.asarray(rgb, dtype=np.float32) / 255.0
    depth_l = depth_map.convert("L").resize((w, h), Image.Resampling.BILINEAR)
    depth_f = np.asarray(depth_l, dtype=np.float32) / 255.0  # 1=near, 0=far/sky

    src_t = source_time.strip().lower()
    tgt_t = target_time.strip().lower()
    tgt_w = target_weather.strip().lower()

    far_mask = np.clip((0.38 - depth_f) / 0.38, 0.0, 1.0)[..., None]

    if tgt_t == "night" and src_t != "night":
        out = np.power(np.clip(out, 1e-4, 1.0), 2.0) * 0.45
        sky_factor = 1.0 - 0.72 * far_mask
        out = out * sky_factor * np.array([0.82, 0.90, 1.15], dtype=np.float32)
    elif tgt_t == "dawn/dusk" and src_t != "dawn/dusk":
        if src_t == "night":
            rgb_u8 = np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)
            glare_mask = build_sky_glare_mask(rgb_u8, depth_map, labels, label_size)
            out = _relight_night_to_day(out, far_mask, tgt_w, glare_mask=glare_mask, seed=seed)
        out = np.power(np.clip(out, 1e-4, 1.0), 1.35) * 0.72
        twilight_tint = np.array([1.14, 0.94, 0.84], dtype=np.float32)
        out = out * ((1.0 - far_mask) + far_mask * twilight_tint)
    elif tgt_t == "daytime" and src_t == "night":
        rgb_u8 = np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)
        glare_mask = build_sky_glare_mask(rgb_u8, depth_map, labels, label_size)
        out = _relight_night_to_day(out, far_mask, tgt_w, glare_mask=glare_mask, seed=seed)

    if not apply_weather:
        return Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8), mode="RGB")

    if tgt_w == "foggy":
        transmission = np.exp(-2.1 * (1.0 - depth_f))[..., None]
        airlight = 0.25 if tgt_t == "night" else 0.85
        out = out * transmission + airlight * (1.0 - transmission)
    elif tgt_w == "rainy":
        _, road_dark, _, _, mist_beta = _RAIN.get(rain_density, _RAIN["medium"])
        if mist_beta > 0.0:
            trans = np.exp(-mist_beta * (1.0 - depth_f))[..., None]
            air = 0.18 if tgt_t == "night" else 0.72
            out = out * trans + air * (1.0 - trans)
        if darken_road:
            y_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
            out = out * (1.0 - road_dark * np.clip((y_grad - 0.5) * 2.0, 0.0, 1.0))
        out = out * np.array([0.92, 0.96, 1.06], dtype=np.float32)
    elif tgt_w == "snowy":
        _, _, mist_beta = _SNOW.get(snow_density, _SNOW["medium"])
        if mist_beta > 0.0:
            trans = np.exp(-mist_beta * (1.0 - depth_f))[..., None]
            air = 0.28 if tgt_t == "night" else 0.84
            out = out * trans + air * (1.0 - trans)
        out = out * np.array([0.94, 0.97, 1.07], dtype=np.float32)

    if include_particles and tgt_w in {"rainy", "snowy"}:
        density = rain_density if tgt_w == "rainy" else snow_density
        out += precipitation_layer((w, h), tgt_w, density, seed)[..., None]

    out_uint8 = np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out_uint8, mode="RGB")
