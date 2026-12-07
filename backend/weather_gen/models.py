"""The models the pipeline runs, behind one seam.

Models bundles a depth adapter, a segmentation adapter and a diffusion adapter. generate()
uses shared_models() unless it is given a bundle: tests and offline hosts pass
Models.offline() (depth ramp, no segmentation, no diffusion) instead of patching globals.
Each adapter loads its model on first use and keeps it, so one bundle serves every image.
"""

from dataclasses import dataclass, field
from typing import Optional, Protocol

import numpy as np
from PIL import Image

from .controlnet import ControlNetPipeline, LoadedPipeline
from .depth import DepthAnything, RampDepth
from .device import detect_device
from .segmentation import SEG_LOAD_ERRORS, NoSegmentation, SceneSegmentation, SegFormer


class DepthAdapter(Protocol):
    model_id: Optional[str]  # model actually loaded ("ramp" for the stand-in); meta "depth_source"

    def estimate(
        self, img: Image.Image, device: Optional[str] = None, source_timeofday: Optional[str] = None
    ) -> np.ndarray: ...

    def release(self, device: str) -> None: ...


class SegmentationAdapter(Protocol):
    error: Optional[str]  # why segmentation is unavailable (None when it works)

    def load(self): ...

    def segment(self, img: Image.Image, *, daylight_source: bool = False) -> SceneSegmentation: ...


class DiffusionAdapter(Protocol):
    def load(
        self, device: Optional[str] = None, base_model: str = ..., fast_lcm: bool = False
    ) -> LoadedPipeline: ...


class NoDiffusion:
    """Stand-in for bundles that must never run diffusion."""

    def __init__(self, reason: str = "diffusion disabled") -> None:
        self.reason = reason

    def load(self, device=None, base_model=None, fast_lcm=False) -> LoadedPipeline:
        raise RuntimeError(f"no diffusion model in this Models bundle ({self.reason})")


@dataclass
class Models:
    depth: DepthAdapter = field(default_factory=DepthAnything)
    segmentation: SegmentationAdapter = field(default_factory=SegFormer)
    diffusion: DiffusionAdapter = field(default_factory=ControlNetPipeline)

    @classmethod
    def offline(cls, reason: str = "offline") -> "Models":
        """No model at all: depth ramp, empty segmentation (error = reason), no diffusion.
        Runs the physics-only preview without torch, onnxruntime or a network."""
        return cls(RampDepth(), NoSegmentation(reason), NoDiffusion(reason))

    def preload(self, device: Optional[str] = None, *, diffusion: bool = True) -> None:
        """Load every model now (e.g. when a server container starts) instead of on the first
        image. A missing segmentation model is printed, not raised: the priors run without it."""
        device = detect_device(device)
        if diffusion:
            self.diffusion.load(device=device)
        self.depth.estimate(Image.new("RGB", (64, 64)), device=device)
        try:
            self.segmentation.load()
        except SEG_LOAD_ERRORS as e:
            print(f"[weather_gen] segmentation model unavailable: {e}")


_shared: Optional[Models] = None


def shared_models() -> Models:
    """The process-wide bundle of real models generate() uses by default (created on first call)."""
    global _shared
    if _shared is None:
        _shared = Models()
    return _shared
