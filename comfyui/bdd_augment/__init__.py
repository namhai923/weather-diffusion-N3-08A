"""BDD100K Traffic Dataset Augmentation using Multi-ControlNet (Depth + Canny)."""

from .config import (
    DEFAULT_SCENE,
    MODEL_PRESETS,
    VALID_SCENES,
    VALID_TIMEOFDAYS,
    VALID_WEATHERS,
    PipelineConfig,
)
from .data_loader import LoadStats, SampleRecord, load_bdd_samples
from .exporter import AugmentationExporter, build_augmented_record, build_output_filename
from .metrics import (
    SampleMetric,
    build_pilot_report,
    compute_edge_consistency_f1,
    export_approved_labels,
    save_pilot_report,
)
from .pipeline import AugmentationResult, ControlNetAugmentationPipeline, resolve_denoising_strength
from .preprocessors import (
    ControlMaps,
    ControlNetPreprocessor,
    DepthEstimator,
    apply_weather_time_prior,
    build_sky_glare_mask,
    extract_canny_map,
)
from .prompt_generator import PromptPair, generate_prompts
from .runner import RunSummary, run_augmentation

__all__ = [
    "AugmentationExporter",
    "AugmentationResult",
    "ControlMaps",
    "ControlNetAugmentationPipeline",
    "ControlNetPreprocessor",
    "DEFAULT_SCENE",
    "DepthEstimator",
    "LoadStats",
    "MODEL_PRESETS",
    "PipelineConfig",
    "PromptPair",
    "RunSummary",
    "SampleMetric",
    "SampleRecord",
    "VALID_SCENES",
    "VALID_TIMEOFDAYS",
    "VALID_WEATHERS",
    "apply_weather_time_prior",
    "build_augmented_record",
    "build_output_filename",
    "build_pilot_report",
    "build_sky_glare_mask",
    "compute_edge_consistency_f1",
    "export_approved_labels",
    "extract_canny_map",
    "generate_prompts",
    "load_bdd_samples",
    "resolve_denoising_strength",
    "run_augmentation",
    "save_pilot_report",
]
