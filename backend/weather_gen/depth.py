"""Depth adapters: Depth Anything V2 (DepthAnything) and a top-to-bottom ramp (RampDepth).

Disparity is relative inverse depth in 0..1 (1 = closest, 0 = farthest sky/horizon), computed
once per image and reused for the depth ControlNet, the scene priors and the fog.
"""

from typing import Optional

import cv2
import numpy as np
from PIL import Image

from .device import clear_device_cache, cuda_index, detect_device, load_with_fallback
from .imaging import adjust_exposure, infer_timeofday

DEPTH_MODEL_GPU = "depth-anything/Depth-Anything-V2-Base-hf"
DEPTH_MODEL_FALLBACK = "depth-anything/Depth-Anything-V2-Small-hf"


def prepare_depth_input(img: Image.Image, source_timeofday: Optional[str] = None) -> Image.Image:
    """Lift crushed dark shadows before running Depth Anything V2 on night frames."""
    mode = source_timeofday or infer_timeofday(img)
    if mode != "night":
        return img.convert("RGB")
    lifted = adjust_exposure(img, 2.3)
    arr = np.asarray(lifted, dtype=np.uint8)
    arr = cv2.bilateralFilter(arr, 5, 22, 22)
    return Image.fromarray(arr)


def ramp_disparity(size: tuple[int, int]) -> np.ndarray:
    """Depth stand-in: far at the top, near at the bottom."""
    width, height = size
    return np.tile(np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None], (1, width))


def colorize_depth(disparity: np.ndarray, size: Optional[tuple[int, int]] = None) -> Image.Image:
    """Create a false-color visualization (Inferno) of disparity (warm/bright = close, dark = far)."""
    d8 = np.clip(disparity * 255.0, 0, 255).astype(np.uint8)
    if size is not None and (d8.shape[1], d8.shape[0]) != size:
        d8 = cv2.resize(d8, size, interpolation=cv2.INTER_AREA)
    colored_bgr = cv2.applyColorMap(d8, cv2.COLORMAP_INFERNO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(colored_rgb)


class DepthAnything:
    """Depth Anything V2: Base on CUDA, Small on CPU / Apple MPS or when Base fails to load.

    Loaded on first use and kept until release(). model_id is the model actually loaded
    (reported as meta "depth_source"); None before the first estimate()."""

    def __init__(self) -> None:
        self._pipe = None
        self._pipe_device = None
        self.model_id: Optional[str] = None

    def estimate(
        self, img: Image.Image, device: Optional[str] = None, source_timeofday: Optional[str] = None
    ) -> np.ndarray:
        """Smooth disparity (float32, 0..1, 1 = closest) at img.size. The model runs in fp16 on GPU.
        Raises ImportError without torch/transformers and OSError when the model cannot be downloaded."""
        import torch
        from transformers import pipeline

        resolved_device = detect_device(device if isinstance(device, str) else None)
        if isinstance(device, int):
            pipe_device = device if (device >= 0 and torch.cuda.is_available()) else -1
        elif resolved_device.startswith("cuda"):
            # two GPUs: depth goes to the one diffusion does not use (CLAUDE.md §6)
            diffusion_gpu = cuda_index(resolved_device)
            pipe_device = (1 - diffusion_gpu if diffusion_gpu < 2 else 0) if torch.cuda.device_count() >= 2 else diffusion_gpu
        elif resolved_device == "mps":
            pipe_device = "mps"
        else:
            pipe_device = -1

        if self._pipe is None or self._pipe_device != pipe_device:
            preferred_model = DEPTH_MODEL_GPU if (isinstance(pipe_device, int) and pipe_device >= 0) else DEPTH_MODEL_FALLBACK
            dtype = torch.float16 if (isinstance(pipe_device, int) and pipe_device >= 0) else torch.float32
            # torch_dtype works on every transformers version allowed by requirements-gpu.txt
            self._pipe, self.model_id = load_with_fallback(
                lambda model: pipeline("depth-estimation", model=model, device=pipe_device, torch_dtype=dtype),
                preferred_model,
                DEPTH_MODEL_FALLBACK,
            )
            self._pipe_device = pipe_device

        depth_input = prepare_depth_input(img, source_timeofday=source_timeofday)
        out = self._pipe(depth_input)
        if "predicted_depth" in out:
            pred = out["predicted_depth"]
            disp = pred.detach().cpu().float().numpy() if hasattr(pred, "detach") else np.asarray(pred, dtype=np.float32)
            if disp.ndim == 3:
                disp = disp.squeeze(0)
        else:
            disp = np.array(out["depth"], dtype=np.float32)

        if (disp.shape[1], disp.shape[0]) != img.size:
            disp = cv2.resize(disp, img.size, interpolation=cv2.INTER_CUBIC)

        p_low, p_high = np.percentile(disp, [0.5, 99.6])
        disp = np.clip((disp - p_low) / max(float(p_high - p_low), 1e-6), 0.0, 1.0)
        return disp.astype(np.float32)

    def release(self, device: str) -> None:
        """Drop the loaded model and free its memory (MPS shares one memory pool with diffusion)."""
        if self._pipe is None:
            return
        self._pipe = None
        self._pipe_device = None
        clear_device_cache(device)


class RampDepth:
    """Depth stand-in without a model (tests, hosts without torch): ramp_disparity for every image."""

    model_id = "ramp"

    def estimate(
        self, img: Image.Image, device: Optional[str] = None, source_timeofday: Optional[str] = None
    ) -> np.ndarray:
        return ramp_disparity(img.size)

    def release(self, device: str) -> None:
        pass
