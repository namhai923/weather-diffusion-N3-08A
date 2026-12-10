"""Model adapters for the checks: an object detector (YOLO) and a weather judge (OpenCLIP).

Both load their model on first use. Tests pass small fakes with the same methods instead.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, Sequence

from PIL import Image

from .matching import Box


def _resolve_model_path(model: str) -> Path:
    path = Path(model).expanduser()
    if (
        path.suffix.lower() != ".pt"
        or path.is_absolute()
        or path.exists()
        or path.parent != Path(".")
    ):
        return path

    cache_dir = os.getenv("YOLO_CACHE_DIR")
    if cache_dir:
        return Path(cache_dir).expanduser() / path.name
    diffusion_cache = os.getenv("WEATHER_DIFFUSION_CACHE")
    if diffusion_cache:
        return Path(diffusion_cache).expanduser() / "yolo" / path.name
    return Path.home() / ".cache" / "weather_diffusion" / "yolo" / path.name


@dataclass(frozen=True)
class Detection:
    box: Box  # x1, y1, x2, y2 in image pixels
    label: str  # COCO class name, e.g. "car"
    score: float


class Detector(Protocol):
    def detect(self, img: Image.Image) -> list[Detection]: ...


class WeatherJudge(Protocol):
    def agreement(self, img: Image.Image, target_text: str, baseline_text: str) -> float:
        """Probability (0..1) that img matches target_text rather than baseline_text."""
        ...


class YoloDetector:
    """Ultralytics YOLO with COCO weights (AGPL-3.0). imgsz 1280 keeps BDD's 1280x720 frames
    at full size, so small far objects are not shrunk away before detection."""

    def __init__(
        self,
        model: str = "yolo11s.pt",
        *,
        conf: float = 0.25,
        imgsz: int = 1280,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self._model = None

    def detect(self, img: Image.Image) -> list[Detection]:
        if self._model is None:
            from ultralytics import YOLO

            model_path = _resolve_model_path(self.model_name)
            if model_path.suffix.lower() == ".pt":
                model_path.parent.mkdir(parents=True, exist_ok=True)
            self.model_name = str(model_path)
            self._model = YOLO(self.model_name)
        result = self._model.predict(
            img.convert("RGB"),
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]
        names = result.names
        boxes = result.boxes
        xyxy = boxes.xyxy.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        scores = boxes.conf.cpu().numpy()
        return [
            Detection(tuple(float(v) for v in xyxy[k]), names[int(classes[k])], float(scores[k]))
            for k in range(len(xyxy))
        ]


class OpenClipJudge:
    """OpenCLIP zero-shot check: softmax over [target, baseline] text similarities."""

    def __init__(
        self,
        model: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        *,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model
        self.pretrained = pretrained
        self.device = device
        self._model = None
        self._text_cache: dict = {}  # text -> normalised text embedding

    def _load(self):
        import open_clip
        import torch

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained, device=self.device
        )
        self._model = model.eval()
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(self.model_name)

    def _text(self, text: str):
        import torch

        if text not in self._text_cache:
            with torch.no_grad():
                feats = self._model.encode_text(self._tokenizer([text]).to(self.device))
            self._text_cache[text] = (feats / feats.norm(dim=-1, keepdim=True))[0]
        return self._text_cache[text]

    def classify(self, img: Image.Image, texts: Sequence[str]) -> list[float]:
        """Zero-shot: the softmax over `texts` (one probability per text, same order)."""
        import torch

        if self._model is None:
            self._load()
        pixels = self._preprocess(img.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feats = self._model.encode_image(pixels)
            feats = (feats / feats.norm(dim=-1, keepdim=True))[0]
            text_feats = torch.stack([self._text(t) for t in texts])
            logits = self._model.logit_scale.exp() * text_feats @ feats
        return [float(p) for p in logits.softmax(dim=0)]

    def agreement(self, img: Image.Image, target_text: str, baseline_text: str) -> float:
        return self.classify(img, [target_text, baseline_text])[0]
