"""The label check for one API request (POST /api/generate).

Every generated image is returned whatever the check says; the verification only tells the
human reviewer how it looks (pass / review / reject) and why. Reference boxes:
- "labels": the request's boxes that carry a category (BDD names, e.g. "car", "pedestrian");
- "detector": no categories given, so the confident detections on the original stand in for
  labels (the check then shows whether the generator kept what the detector saw).
"""

import os
import threading
from dataclasses import asdict, dataclass, field
from typing import Optional, Protocol, Sequence

from PIL import Image

import weather_gen as wg

from .adapters import Detector, OpenClipJudge, WeatherJudge, YoloDetector
from .check import Rules, _checked, verify_pair
from .conditions import target_text
from .labels import GTBox
from .source import SourceLook, describe_source

# errors that mean "the check cannot run here" (packages or weights missing); others propagate
UNAVAILABLE_ERRORS = (ImportError, OSError)


class VerifierUnavailable(RuntimeError):
    """The detector or the weather judge could not be loaded (the reason is the message)."""


class PhotoChecker(Protocol):
    """What a generation needs from the check: describe the photo, check the result.

    Verifier is the real one; tests pass small fakes.
    """

    def describe_source(self, original: Image.Image) -> SourceLook: ...

    def check(
        self,
        original: Image.Image,
        generated: Image.Image,
        weather: wg.Weather,
        labels: Sequence[GTBox] = (),
    ) -> dict: ...


@dataclass
class Verifier:
    detector: Detector
    judge: Optional[WeatherJudge] = None
    rules: Rules = field(default_factory=Rules)
    reference_score: float = 0.5  # detections used as reference boxes when no labels are given
    _loaded: bool = False
    _error: Optional[str] = None  # a failed load is remembered: no retry per request

    def preload(self) -> None:
        """Load the detector and the weather judge now (raises VerifierUnavailable)."""
        if self._loaded:
            return
        if self._error:
            raise VerifierUnavailable(self._error)
        probe = Image.new("RGB", (64, 64))
        try:
            self.detector.detect(probe)
            if self.judge is not None:
                self.judge.agreement(probe, "a photo", "a photo")
        except UNAVAILABLE_ERRORS as e:
            self._error = f"{type(e).__name__}: {e}"
            raise VerifierUnavailable(self._error) from e
        self._loaded = True

    def check(
        self,
        original: Image.Image,
        generated: Image.Image,
        weather: wg.Weather,
        labels: Sequence[GTBox] = (),
    ) -> dict:
        """Verification of one generated image as a JSON-ready dict (+ "label_source")."""
        self.preload()
        original_detections = self.detector.detect(original)
        if any(g.category for g in labels):
            gt, source, noun = list(labels), "labels", "labeled objects"
        else:
            gt = [
                GTBox(d.box, d.label)
                for d in _checked(original_detections)
                if d.score >= self.reference_score
            ]
            source, noun = "detector", "objects detected on the original"
        ver = verify_pair(
            original,
            generated,
            gt,
            detector=self.detector,
            judge=self.judge,
            target_text=target_text(weather),
            rules=self.rules,
            original_detections=original_detections,
            gt_noun=noun,
        )
        return {"label_source": source, **asdict(ver)}

    def describe_source(self, original: Image.Image) -> SourceLook:
        """Time of day and weather of the uploaded photo (CLIP; brightness rule without it)."""
        try:
            self.preload()
        except VerifierUnavailable as e:
            look = describe_source(original, None)
            look.error = f"check unavailable: {e}"
            return look
        return describe_source(original, self.judge)


_shared: Optional[Verifier] = None
_shared_lock = threading.Lock()


def shared_verifier() -> Verifier:
    """The process-wide verifier the API uses: YOLO (VERIFY_DETECTOR, default yolo11s.pt) and
    OpenCLIP ViT-B-32. Models load on first use or with preload()."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = Verifier(
                YoloDetector(os.getenv("VERIFY_DETECTOR", "yolo11s.pt")), OpenClipJudge()
            )
        return _shared
