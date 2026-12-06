"""Diffusion adapter: the Canny + Depth (+ Tile) ControlNet img2img pipeline on Realistic
Vision 5.1 (ControlNetPipeline), loaded on first use and kept for the next image."""

from dataclasses import dataclass
from typing import Any, Optional

from .device import (
    LOAD_FALLBACK_ERRORS,
    clear_device_cache,
    detect_device,
    load_with_fallback,
    vram_gb,
)

BASE_MODEL = "SG161222/Realistic_Vision_V5.1_noVAE"
FALLBACK_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
VAE_MODEL = "stabilityai/sd-vae-ft-mse"
CANNY_CN = "lllyasviel/control_v11p_sd15_canny"
DEPTH_CN = "lllyasviel/control_v11f1p_sd15_depth"
TILE_CN = "lllyasviel/control_v11f1e_sd15_tile"
LCM_LORA_MODEL = "latent-consistency/lcm-lora-sdv1-5"


@dataclass(frozen=True)
class LoadedPipeline:
    """The pipeline and what actually loaded (reported in generate()'s meta)."""

    pipe: Any
    base_model: str
    lcm: bool  # LCM-LoRA active (False when it was asked for but failed to load)
    tile: bool  # Tile ControlNet loaded (False: Canny + Depth only)


class ControlNetPipeline:
    """Loads the pipeline on first use and keeps it until a different (device, base_model,
    fast_lcm) is asked for."""

    def __init__(self) -> None:
        self._loaded: Optional[LoadedPipeline] = None
        self._request = None  # (device, base_model, fast_lcm) as requested; cache key

    def load(
        self, device: Optional[str] = None, base_model: str = BASE_MODEL, fast_lcm: bool = False
    ) -> LoadedPipeline:
        """Load (or reuse) the Canny + Depth (+ Tile) ControlNet img2img pipeline.

        Falls back on hub/file errors only: Tile missing -> Canny + Depth, base model missing ->
        FALLBACK_MODEL, LCM-LoRA missing -> DPM++ 2M Karras. Other errors (OOM) propagate."""
        import torch
        from diffusers import (
            AutoencoderKL,
            ControlNetModel,
            DPMSolverMultistepScheduler,
            LCMScheduler,
            StableDiffusionControlNetImg2ImgPipeline,
        )

        resolved_device = detect_device(device)
        request = (resolved_device, base_model, bool(fast_lcm))
        if self._loaded is not None and self._request == request:
            return self._loaded

        if self._loaded is not None:
            self._loaded = None
            clear_device_cache(resolved_device)

        dtype = torch.float32 if resolved_device == "cpu" else torch.float16

        def _load_compact(cls, repo_id, **kwargs):
            kwargs.setdefault("low_cpu_mem_usage", True)
            return cls.from_pretrained(repo_id, **kwargs)

        canny_cn = _load_compact(ControlNetModel, CANNY_CN, torch_dtype=dtype)
        depth_cn = _load_compact(ControlNetModel, DEPTH_CN, torch_dtype=dtype)
        has_tile = False
        try:
            tile_cn = _load_compact(ControlNetModel, TILE_CN, torch_dtype=dtype)
            controlnets = [canny_cn, depth_cn, tile_cn]
            has_tile = True
        except LOAD_FALLBACK_ERRORS as e:
            print(f"[weather_gen] could not load the Tile ControlNet ({type(e).__name__}: {e}); using Canny + Depth only")
            controlnets = [canny_cn, depth_cn]

        vae = _load_compact(AutoencoderKL, VAE_MODEL, torch_dtype=dtype)

        pipe, loaded_model = load_with_fallback(
            lambda model: _load_compact(
                StableDiffusionControlNetImg2ImgPipeline,
                model,
                controlnet=controlnets,
                vae=vae,
                torch_dtype=dtype,
                safety_checker=None,
                requires_safety_checker=False,
            ),
            base_model,
            FALLBACK_MODEL,
        )

        lcm_active = bool(fast_lcm)
        if lcm_active:
            try:
                pipe.load_lora_weights(LCM_LORA_MODEL)
                pipe.fuse_lora()
                pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
            except (*LOAD_FALLBACK_ERRORS, ImportError) as e:
                print(f"[weather_gen] could not load the LCM-LoRA ({type(e).__name__}: {e}); using DPM++ 2M Karras")
                # load_lora_weights may have succeeded before fuse_lora failed: take the LoRA out again
                if hasattr(pipe, "unfuse_lora"):
                    pipe.unfuse_lora()
                if hasattr(pipe, "unload_lora_weights"):
                    pipe.unload_lora_weights()
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True
                )
                lcm_active = False
        else:
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True
            )

        pipe = pipe.to(resolved_device)

        low_mem_device = False
        if resolved_device == "mps":
            pipe.vae = pipe.vae.to(dtype=torch.float32)
            pipe.vae.config.force_upcast = True
            pipe.enable_attention_slicing()
            low_mem_device = True
        elif resolved_device == "cpu":
            pipe.enable_attention_slicing()
            low_mem_device = True
        elif resolved_device.startswith("cuda") and torch.cuda.is_available():
            if vram_gb(resolved_device) < 9.5:
                pipe.enable_attention_slicing()
                low_mem_device = True

        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        if low_mem_device and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()

        self._loaded = LoadedPipeline(pipe, loaded_model, lcm_active, has_tile)
        self._request = request
        return self._loaded
