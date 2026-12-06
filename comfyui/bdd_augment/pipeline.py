"""Step 4: Multi-ControlNet Img2Img pipeline configuration and inference."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    MultiControlNetModel,
    StableDiffusionControlNetImg2ImgPipeline,
    StableDiffusionXLControlNetImg2ImgPipeline,
    UniPCMultistepScheduler,
)
from PIL import Image

from .config import PipelineConfig
from .preprocessors import (
    ControlMaps,
    ControlNetPreprocessor,
    DepthEstimator,
    apply_weather_time_prior,
    resolve_torch_device,
)
from .prompt_generator import PromptPair

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AugmentationResult:
    """Output image and inference metadata produced for a single BDD100K frame."""

    image: Image.Image
    control_maps: ControlMaps
    strength: float
    infer_size: tuple[int, int]
    original_size: tuple[int, int]


def resolve_denoising_strength(
    source_time: str,
    target_time: str,
    config: PipelineConfig,
) -> float:
    """Select denoising strength according to the day/night transition direction.

    - ``day -> night`` (``daytime`` / ``dawn/dusk`` -> ``night``): ``0.65``
    - ``night -> day`` (``night`` -> ``daytime`` / ``dawn/dusk``): ``0.75``
    - Other transitions (e.g., daytime weather edits): ``default_strength`` (``0.65``)
    """
    if config.strength_override is not None:
        return config.strength_override

    src = source_time.strip().lower()
    tgt = target_time.strip().lower()

    if src == "night" and tgt in ("daytime", "dawn/dusk"):
        return config.strength_night_to_day
    if src in ("daytime", "dawn/dusk") and tgt == "night":
        return config.strength_day_to_night
    return config.default_strength


class ControlNetAugmentationPipeline:
    """Multi-ControlNet (Depth + Canny) Img2Img pipeline with UniPC scheduler."""

    def __init__(
        self,
        config: PipelineConfig,
        preprocessor: ControlNetPreprocessor | None = None,
        pipe: Any | None = None,
    ) -> None:
        self.config = config
        self.device = resolve_torch_device(config.device)

        if preprocessor is None:
            depth_estimator = DepthEstimator(
                backend=config.depth_backend,
                model_id=config.resolved_depth_model_id,
                device=config.device,
            )
            preprocessor = ControlNetPreprocessor(
                depth_estimator=depth_estimator,
                canny_low_threshold=config.canny_low_threshold,
                canny_high_threshold=config.canny_high_threshold,
            )
        self.preprocessor = preprocessor
        self._pipe = pipe

    def load_pipeline(self) -> Any:
        """Load base diffusion model, Depth & Canny ControlNets, and memory optimizations."""
        if self._pipe is not None:
            return self._pipe

        preset = self.config.resolved_preset
        torch_dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        logger.info(
            "Loading Multi-ControlNet (%s) with base model '%s' on %s (%s).",
            preset.arch,
            preset.base_model_id,
            self.device,
            torch_dtype,
        )

        depth_controlnet = ControlNetModel.from_pretrained(
            preset.depth_controlnet_id,
            torch_dtype=torch_dtype,
        )
        canny_controlnet = ControlNetModel.from_pretrained(
            preset.canny_controlnet_id,
            torch_dtype=torch_dtype,
        )
        multi_controlnet = MultiControlNetModel([depth_controlnet, canny_controlnet])

        if preset.arch == "sdxl":
            pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
                preset.base_model_id,
                controlnet=multi_controlnet,
                torch_dtype=torch_dtype,
            )
        else:
            vae_kwargs = {}
            if self.config.vae_model_id:
                vae_kwargs["vae"] = AutoencoderKL.from_pretrained(
                    self.config.vae_model_id, torch_dtype=torch_dtype
                )
            pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
                preset.base_model_id,
                controlnet=multi_controlnet,
                torch_dtype=torch_dtype,
                safety_checker=None,
                requires_safety_checker=False,
                **vae_kwargs,
            )

        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        self._apply_memory_optimizations(pipe)
        self._pipe = pipe
        return self._pipe

    def _apply_memory_optimizations(self, pipe: Any) -> None:
        """Apply CUDA memory optimizations (xformers / CPU offload) safely."""
        if self.device.type == "cuda":
            if self.config.enable_xformers:
                try:
                    pipe.enable_xformers_memory_efficient_attention()
                    logger.info("Enabled xformers memory-efficient attention.")
                except (ImportError, ModuleNotFoundError, RuntimeError, AttributeError) as exc:
                    logger.warning("xformers unavailable (%s); continuing with PyTorch SDPA.", exc)

            if self.config.enable_cpu_offload:
                pipe.enable_model_cpu_offload()
                logger.info("Enabled model CPU offload.")
            else:
                pipe.to(self.device)

            if hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()
        else:
            logger.info("Running on %s; skipping CUDA offload and xformers.", self.device)
            pipe.to(self.device)
            if hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing()

    def augment_image(
        self,
        source_image: Image.Image,
        prompt_pair: PromptPair,
        seed: int | None = None,
    ) -> AugmentationResult:
        """Transform ``source_image`` to target weather/time while preserving scene geometry."""
        pipe = self.load_pipeline()
        rgb_source = source_image.convert("RGB")
        original_size = rgb_source.size
        infer_size = self.config.resolved_infer_size

        resized_input = (
            rgb_source
            if original_size == infer_size
            else rgb_source.resize(infer_size, Image.Resampling.LANCZOS)
        )

        control_maps = self.preprocessor.extract_conditions(resized_input, target_size=infer_size)
        strength = resolve_denoising_strength(
            prompt_pair.source_time, prompt_pair.target_time, self.config
        )

        effective_seed = self.config.seed if seed is None else seed
        init_image = (
            apply_weather_time_prior(
                image=resized_input,
                depth_map=control_maps.depth,
                source_time=prompt_pair.source_time,
                target_time=prompt_pair.target_time,
                target_weather=prompt_pair.target_weather,
                rain_density=self.config.rain_density,
                snow_density=self.config.snow_density,
                seed=effective_seed,
            )
            if self.config.enable_relight_prior
            else resized_input
        )

        generator = (
            torch.Generator(device="cpu").manual_seed(effective_seed)
            if effective_seed is not None
            else None
        )

        output = pipe(
            prompt=prompt_pair.positive_prompt,
            negative_prompt=prompt_pair.negative_prompt,
            image=init_image,
            control_image=[control_maps.depth, control_maps.canny],
            width=infer_size[0],
            height=infer_size[1],
            strength=strength,
            guidance_scale=self.config.guidance_scale,
            num_inference_steps=self.config.num_inference_steps,
            controlnet_conditioning_scale=[
                self.config.depth_conditioning_scale,
                self.config.canny_conditioning_scale,
            ],
            control_guidance_end=self.config.control_guidance_end,
            generator=generator,
        )

        generated = output.images[0].convert("RGB")
        if generated.size != original_size:
            generated = generated.resize(original_size, Image.Resampling.LANCZOS)

        return AugmentationResult(
            image=generated,
            control_maps=control_maps,
            strength=strength,
            infer_size=infer_size,
            original_size=original_size,
        )
