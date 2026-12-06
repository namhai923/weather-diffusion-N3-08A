"""Rain inference from notebook B, with the D+ batch and label export contract."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from .comfy_mvp import Candidate, WeatherEdit
from .config import PipelineConfig, round_to_multiple_of_8
from .data_loader import SampleRecord
from .exporter import build_augmented_record, build_output_filename, sanitize_filename_token
from .pipeline import ControlNetAugmentationPipeline
from .preprocessors import DepthEstimator, apply_weather_time_prior, build_sky_glare_mask
from .prompt_generator import (
    NIGHT_NEGATIVE_ADDITION,
    RAIN_DENSITY_DETAILS,
    TIME_DESCRIPTIONS,
    TIME_LIGHTING_DETAILS,
    PromptPair,
    generate_prompts,
)
from .quality import _load_clip, evaluate, label_box

SCENE_ANCHORS = {
    "city street": "urban city street with existing buildings, sidewalks, and traffic lights",
    "highway": "open multi-lane highway with highway guardrails and highway signs",
    "residential": "residential neighborhood street with houses, trees, and parked cars",
    "tunnel": "inside an enclosed road tunnel with concrete walls, ceiling, and roadway",
}
SCENE_NEGATIVES = {
    "city street": "open countryside, dirt road, forest",
    "highway": (
        "houses, residential buildings, storefronts, roadside city buildings, city blocks, "
        "sidewalks, pavements, pedestrian crossings, narrow streets, intersections"
    ),
    "residential": "skyscrapers, high-speed multi-lane highway, highway guardrails, tunnel",
    "tunnel": (
        "open sky, sky, clouds, cloud, sun, sunlight, blue sky, outdoor horizon, "
        "open landscape, trees, roadside buildings, sidewalks"
    ),
}
SCENE_CLIP_PROMPTS = (
    "a dashcam photo of an urban city street with buildings and sidewalks",
    "a dashcam photo of an open multi-lane highway with guardrails",
    "a dashcam photo of a residential neighborhood street with houses and trees",
    "a dashcam photo inside an enclosed road tunnel with concrete walls and ceiling",
)


def _classify_scene(image: Image.Image) -> str:
    rgb = np.asarray(image)
    if float(rgb.mean()) < 75.0:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8)).apply(lab[..., 0])
        image = Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
    processor, model = _load_clip("openai/clip-vit-base-patch32", "cpu")
    inputs = processor(text=SCENE_CLIP_PROMPTS, images=image, return_tensors="pt", padding=True)
    with torch.inference_mode():
        index = model(**inputs).logits_per_image[0].argmax().item()
    return tuple(SCENE_ANCHORS)[index]


def _rain_prompts(prompts: PromptPair, scene: str, density: str) -> PromptPair:
    lighting = TIME_LIGHTING_DETAILS[prompts.target_time]
    weather = "rainy weather"
    surface = RAIN_DENSITY_DETAILS[density]
    if scene == "tunnel":
        weather = "rainy conditions outside the tunnel"
        surface = {
            "light": "damp tunnel asphalt with subtle reflections, no visible rainfall inside",
            "medium": "wet reflective tunnel asphalt, no visible rainfall inside",
            "heavy": "very wet reflective tunnel asphalt, no visible rainfall inside",
        }[density]
        lighting = {
            "daytime": "neutral daylight illumination inside the tunnel, no direct sun",
            "night": "tunnel lights illuminating the enclosed roadway, no visible sky",
            "dawn/dusk": (
                "warm diffuse twilight at the tunnel entrance, tunnel lights softly visible"
            ),
        }[prompts.target_time]
    time_desc = TIME_DESCRIPTIONS[prompts.target_time]
    if prompts.target_time == "daytime":
        time_desc = "during bright natural daytime"
    positive = (
        f"dashcam view driving on the same {SCENE_ANCHORS[scene]}, "
        "preserve the source camera viewpoint, road geometry, lane layout, "
        f"and existing roadside structures, {time_desc}, {density} {weather}, "
        f"{lighting}, {surface}, photorealistic, raw photo, realistic street photography, "
        "8k uhd, sharp focus"
    )
    negatives = [
        "cartoon, anime, 3d render, painting, illustration, blurry, distorted cars, "
        "moved vehicles, added cars, removed cars, deformed traffic signs, warped lane lines, "
        "changed buildings, altered road geometry, lowres, watermark, artifacts",
        SCENE_NEGATIVES[scene],
    ]
    if prompts.target_time == "night":
        negatives.append(NIGHT_NEGATIVE_ADDITION)
    elif prompts.target_time == "daytime":
        negatives.append(
            "nighttime, pitch-black tunnel, glowing car headlights"
            if scene == "tunnel"
            else "night, dark sky, midnight, pitch black, glowing headlights, "
            "streetlights turned on, headlight beams, taillight glow, orange streetlamp cast, "
            "dark shadows, underexposed"
        )
    negatives.append("dry road, dry asphalt, clear dry weather")
    return replace(
        prompts, positive_prompt=positive, negative_prompt=", ".join(negatives), scene=scene
    )


def _box_aware_canny(
    frame: Image.Image,
    source_size: tuple[int, int],
    labels: list[dict[str, Any]],
    glare: np.ndarray | None,
) -> Image.Image:
    gray = cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2GRAY)
    if float(gray.mean()) < 75:
        gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    edges = cv2.Canny(gray, 85, 170)
    if labels:
        fine = cv2.Canny(gray, 45, 90)
        sx, sy = frame.width / source_size[0], frame.height / source_size[1]
        for label in labels:
            box = label_box(label, source_size)
            if box is None:
                continue
            x1, y1, x2, y2 = (round(value * ratio) for value, ratio in zip(box, (sx, sy, sx, sy)))
            region = np.s_[y1:y2, x1:x2]
            np.maximum(edges[region], fine[region], out=edges[region])
    if glare is not None:
        edges[glare > 0] = 0
    return Image.fromarray(edges).convert("RGB")


class NotebookBRain:
    """Run the original B rain recipe while saving the unchanged BDD100K annotations."""

    def __init__(self, model: str = "realistic_sd15") -> None:
        if model not in {"realistic_sd15", "sd15"}:
            raise ValueError("B_RAIN_MODEL phải là realistic_sd15 hoặc sd15.")
        config = (
            PipelineConfig(
                base_model_id="SG161222/Realistic_Vision_V5.1_noVAE",
                vae_model_id="stabilityai/sd-vae-ft-mse",
                enable_xformers=False,
            )
            if model == "realistic_sd15"
            else PipelineConfig(enable_xformers=False)
        )
        self.depth = DepthEstimator(device="cpu")
        self.pipeline = ControlNetAugmentationPipeline(config)

    def check(self) -> None:
        self.pipeline.load_pipeline()

    def convert(
        self,
        source: Image.Image,
        filename: str,
        edit: WeatherEdit,
        record: dict[str, Any] | None,
        attrs: dict[str, str],
    ) -> Candidate:
        start = time.perf_counter()
        prompts = generate_prompts(attrs, edit.timeofday, edit.weather, rain_density=edit.density)
        if prompts.target_weather != "rainy":
            raise ValueError("Pipeline mưa B cần thời tiết đích là rainy.")
        prompts = _rain_prompts(prompts, _classify_scene(source), edit.density)
        labels = record["labels"] if record is not None else []
        scale = min(1.0, edit.max_side / max(source.size))
        size = tuple(round_to_multiple_of_8(max(8, round(value * scale))) for value in source.size)
        frame = source.resize(size, Image.Resampling.LANCZOS)
        depth = self.depth.estimate(frame, size)
        night_to_day = prompts.source_time == "night" and prompts.target_time != "night"
        glare = (
            build_sky_glare_mask(np.asarray(frame), depth, labels, source.size)
            if night_to_day
            else None
        )
        canny = _box_aware_canny(frame, source.size, labels, glare)
        prior = apply_weather_time_prior(
            frame,
            depth,
            prompts.source_time,
            prompts.target_time,
            "rainy",
            rain_density=edit.density,
            seed=edit.seed,
            labels=labels,
            label_size=source.size,
        )
        if night_to_day:
            base_strength = 0.68
        elif prompts.source_time in {"daytime", "dawn/dusk"} and prompts.target_time == "night":
            base_strength = 0.74
        else:
            base_strength = 0.66
        strength = edit.strength if edit.strength is not None else round(base_strength - 0.042, 3)
        params = {
            "strength": strength,
            "guidance_scale": 6.0,
            "num_inference_steps": edit.steps,
            "controlnet_conditioning_scale": [0.755, 0.647],
            "control_guidance_end": 0.961,
        }
        pipe = self.pipeline.load_pipeline()
        result = (
            pipe(
                prompt=prompts.positive_prompt,
                negative_prompt=prompts.negative_prompt,
                image=prior,
                control_image=[depth, canny],
                width=size[0],
                height=size[1],
                generator=torch.Generator(device="cpu").manual_seed(edit.seed),
                **params,
            )
            .images[0]
            .convert("RGB")
        )
        if result.size != source.size:
            result = result.resize(source.size, Image.Resampling.LANCZOS)
        stem = sanitize_filename_token(Path(filename).stem)[:80]
        output_name = build_output_filename(stem, prompts.target_time, "rainy")
        annotation = None
        if record is not None:
            sample = SampleRecord(filename, stem, Path(filename), attrs, labels, record)
            annotation = build_augmented_record(
                sample, output_name, prompts.target_time, "rainy", preserve_scene=True
            )
        config = self.pipeline.config
        preset = config.resolved_preset
        workflow = {
            "engine": "diffusers",
            "scheduler": "UniPCMultistepScheduler",
            "checkpoint": preset.base_model_id,
            "vae": config.vae_model_id,
            "controlnets": [preset.depth_controlnet_id, preset.canny_controlnet_id],
            "positive_prompt": prompts.positive_prompt,
            "negative_prompt": prompts.negative_prompt,
            **params,
        }
        manifest = {
            "workflow_version": "notebook-b-rain",
            "source_name": filename,
            "output_name": output_name,
            "size": list(source.size),
            "inference_size": list(size),
            "source": {"timeofday": prompts.source_time, "weather": prompts.source_weather},
            "target": {"timeofday": prompts.target_time, "weather": "rainy"},
            "model": preset.base_model_id,
            "seed": edit.seed,
            "steps": edit.steps,
            "denoise": strength,
            "density": edit.density,
            "quality": evaluate(source, result, result, labels, prompts),
            "elapsed_seconds": round(time.perf_counter() - start, 3),
        }
        return Candidate(
            result,
            output_name,
            annotation,
            manifest,
            workflow,
            {"depth": depth, "canny": canny, "prior": prior},
        )
