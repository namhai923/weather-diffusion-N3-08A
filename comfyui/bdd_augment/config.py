"""Configuration models, presets, and constants for BDD100K weather/time augmentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

VALID_WEATHERS: tuple[str, ...] = (
    "clear",
    "overcast",
    "rainy",
    "snowy",
    "foggy",
    "partly cloudy",
)

VALID_TIMEOFDAYS: tuple[str, ...] = (
    "daytime",
    "night",
    "dawn/dusk",
)

VALID_SCENES: tuple[str, ...] = (
    "city street",
    "highway",
    "residential",
    "tunnel",
)

DEFAULT_SCENE = "city street"
UNDEFINED_VALUES = frozenset({"", "undefined", "none", "null"})

ModelArch = Literal["sd15", "sdxl"]
DepthBackend = Literal["depth_anything", "midas"]
WeatherDensity = Literal["light", "medium", "heavy"]
VALID_DENSITIES: tuple[str, ...] = ("light", "medium", "heavy")


@dataclass(frozen=True)
class ModelPreset:
    """Pretrained HuggingFace model identifiers for a diffusion architecture."""

    arch: ModelArch
    base_model_id: str
    depth_controlnet_id: str
    canny_controlnet_id: str


MODEL_PRESETS: dict[ModelArch, ModelPreset] = {
    "sd15": ModelPreset(
        arch="sd15",
        base_model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        depth_controlnet_id="lllyasviel/control_v11f1p_sd15_depth",
        canny_controlnet_id="lllyasviel/control_v11p_sd15_canny",
    ),
    "sdxl": ModelPreset(
        arch="sdxl",
        base_model_id="stabilityai/stable-diffusion-xl-base-1.0",
        depth_controlnet_id="diffusers/controlnet-depth-sdxl-1.0",
        canny_controlnet_id="diffusers/controlnet-canny-sdxl-1.0",
    ),
}

DEPTH_MODEL_IDS: dict[DepthBackend, str] = {
    "depth_anything": "depth-anything/Depth-Anything-V2-Small-hf",
    "midas": "Intel/dpt-hybrid-midas",
}


def round_to_multiple_of_8(value: int) -> int:
    """Round a positive integer dimension to the nearest valid multiple of 8."""
    if value <= 0:
        raise ValueError(f"Image dimension must be positive, got {value}.")
    rounded = max(8, ((value + 4) // 8) * 8)
    return rounded


def normalize_weather(value: str) -> str:
    """Validate and normalize a BDD100K weather label."""
    normalized = value.strip().lower()
    if normalized not in VALID_WEATHERS:
        valid = ", ".join(VALID_WEATHERS)
        raise ValueError(f"Unsupported weather '{value}'. Expected one of: {valid}.")
    return normalized


def normalize_timeofday(value: str) -> str:
    """Validate and normalize a BDD100K timeofday label."""
    normalized = value.strip().lower()
    if normalized not in VALID_TIMEOFDAYS:
        valid = ", ".join(VALID_TIMEOFDAYS)
        raise ValueError(f"Unsupported timeofday '{value}'. Expected one of: {valid}.")
    return normalized


def is_undefined_attribute(value: object) -> bool:
    """Return True if an attribute value is missing or marked as undefined."""
    if value is None:
        return True
    return str(value).strip().lower() in UNDEFINED_VALUES


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration parameters controlling preprocessing and Multi-ControlNet inference."""

    arch: ModelArch = "sd15"
    depth_backend: DepthBackend = "depth_anything"
    base_model_id: str | None = None
    depth_controlnet_id: str | None = None
    canny_controlnet_id: str | None = None
    depth_model_id: str | None = None
    depth_conditioning_scale: float = 0.60
    canny_conditioning_scale: float = 0.45
    control_guidance_end: float = 0.90
    canny_low_threshold: int = 100
    canny_high_threshold: int = 200
    strength_day_to_night: float = 0.78
    strength_night_to_day: float = 0.85
    default_strength: float = 0.72
    strength_override: float | None = None
    guidance_scale: float = 8.5
    num_inference_steps: int = 30
    infer_width: int = 1024
    infer_height: int = 576
    rain_density: WeatherDensity = "medium"
    snow_density: WeatherDensity = "medium"
    seed: int | None = 42
    device: str = "auto"
    enable_cpu_offload: bool = True
    enable_xformers: bool = True
    enable_relight_prior: bool = True
    save_control_maps: bool = False
    vae_model_id: str | None = None

    def __post_init__(self) -> None:
        if self.arch not in MODEL_PRESETS:
            raise ValueError(f"Unsupported arch '{self.arch}'. Use 'sd15' or 'sdxl'.")
        if self.depth_backend not in DEPTH_MODEL_IDS:
            raise ValueError(
                f"Unsupported depth_backend '{self.depth_backend}'. "
                "Use 'depth_anything' or 'midas'."
            )
        if not (0.0 <= self.depth_conditioning_scale <= 2.0):
            raise ValueError("depth_conditioning_scale must be between 0.0 and 2.0.")
        if not (0.0 <= self.canny_conditioning_scale <= 2.0):
            raise ValueError("canny_conditioning_scale must be between 0.0 and 2.0.")
        if not (0.0 < self.control_guidance_end <= 1.0):
            raise ValueError("control_guidance_end must be in (0.0, 1.0].")
        if self.canny_low_threshold < 0 or self.canny_high_threshold <= self.canny_low_threshold:
            raise ValueError("Canny thresholds must satisfy 0 <= low < high.")
        if self.num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive.")
        if self.guidance_scale < 0:
            raise ValueError("guidance_scale must be non-negative.")
        if self.rain_density not in VALID_DENSITIES:
            raise ValueError(f"Unsupported rain_density '{self.rain_density}'.")
        if self.snow_density not in VALID_DENSITIES:
            raise ValueError(f"Unsupported snow_density '{self.snow_density}'.")
        for name, val in (
            ("strength_day_to_night", self.strength_day_to_night),
            ("strength_night_to_day", self.strength_night_to_day),
            ("default_strength", self.default_strength),
        ):
            if not (0.0 < val <= 1.0):
                raise ValueError(f"{name} must be in (0.0, 1.0], got {val}.")
        if self.strength_override is not None and not (0.0 < self.strength_override <= 1.0):
            raise ValueError(
                f"strength_override must be in (0.0, 1.0], got {self.strength_override}."
            )

    @property
    def resolved_infer_size(self) -> tuple[int, int]:
        """Return inference (width, height) guaranteed to be multiples of 8."""
        return (
            round_to_multiple_of_8(self.infer_width),
            round_to_multiple_of_8(self.infer_height),
        )

    @property
    def resolved_preset(self) -> ModelPreset:
        """Return the model preset merged with any user-supplied model ID overrides."""
        preset = MODEL_PRESETS[self.arch]
        return ModelPreset(
            arch=self.arch,
            base_model_id=self.base_model_id or preset.base_model_id,
            depth_controlnet_id=self.depth_controlnet_id or preset.depth_controlnet_id,
            canny_controlnet_id=self.canny_controlnet_id or preset.canny_controlnet_id,
        )

    @property
    def resolved_depth_model_id(self) -> str:
        """Return the depth estimation HuggingFace model ID."""
        return self.depth_model_id or DEPTH_MODEL_IDS[self.depth_backend]
