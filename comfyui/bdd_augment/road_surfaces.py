"""Road and roadside segmentation shared by the rain and snow workflows."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

SURFACE_MODEL_ID = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"


@lru_cache(maxsize=1)
def _surface_model():
    processor = AutoImageProcessor.from_pretrained(SURFACE_MODEL_ID, use_fast=False)
    model = AutoModelForSemanticSegmentation.from_pretrained(SURFACE_MODEL_ID).eval()
    return processor, model


def surface_masks(image: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return masks for road, adjacent ground, barriers and sky in source coordinates."""
    processor, model = _surface_model()
    work = image.copy()
    work.thumbnail((896, 896), Image.Resampling.LANCZOS)
    inputs = processor(images=work, do_resize=False, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits
        scores = torch.nn.functional.interpolate(
            logits, size=(work.height, work.width), mode="bilinear", align_corners=False
        )
        labels = scores[0].argmax(dim=0).to(torch.uint8).numpy()
    labels = cv2.resize(labels, image.size, interpolation=cv2.INTER_NEAREST)
    ids = {name.lower(): int(index) for index, name in model.config.id2label.items()}
    ground = (labels == ids["sidewalk"]) | (labels == ids["terrain"])
    border = (labels == ids["fence"]) | (labels == ids["wall"])
    return labels == ids["road"], ground, border, labels == ids["sky"]
