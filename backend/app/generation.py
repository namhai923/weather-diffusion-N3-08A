"""Generate and check one photo: the order and the error policy behind every generation.

POST /api/generate and the jobs both run `generate_and_check`; the HTTP layer only parses the
form and serialises the result.

Order:
1. Describe the photo (time of day and weather, CLIP; verify.source) when the time of day is
   "auto" or the check is on. With "auto" the detected time of day is what the generator
   assumes.
2. Generate (weather_gen implementation E: the photo's own details are relit into the result).
3. Check the labels and the weather (verify), unless the check is off.

Error policy (decided 2026-12-07: the check never drops an image, a human makes the last call):
- Only the generation itself can fail a request.
- A failing photo description falls back to the brightness rule (method "brightness", the
  error in `error`).
- A failing check becomes `verification_error`; the generated image is returned anyway.
Unexpected errors are logged with their traceback.

Progress (weather_gen.progress, shown by app.jobs): "source" when the photo is described and
"check" when the check is done; both are reported with skipped=True when they do not run.
"""

import dataclasses
import logging
from dataclasses import dataclass
from typing import Optional, Sequence

from PIL import Image

import weather_gen as wg
from verify.labels import GTBox
from verify.service import PhotoChecker, VerifierUnavailable
from verify.source import SourceLook, describe_source
from weather_gen import progress

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CheckedGeneration:
    """One generated image with what was found out about it."""

    image: Image.Image
    meta: dict
    verification: Optional[dict]  # None when the check did not run
    verification_error: Optional[str]  # why there is no verification
    source: Optional[dict]  # the photo's look (+ "used_timeofday"), None when not described


def _describe(img: Image.Image, checker: PhotoChecker) -> SourceLook:
    try:
        return checker.describe_source(img)
    except Exception as e:  # never lose the generation to the photo description
        log.exception("photo description failed")
        look = describe_source(img, None)
        look.error = f"description failed: {type(e).__name__}: {e}"
        return look


def _check(
    img: Image.Image,
    out: Image.Image,
    weather: wg.Weather,
    labels: Sequence[GTBox],
    checker: PhotoChecker,
) -> tuple[Optional[dict], Optional[str]]:
    try:
        return checker.check(img, out, weather, labels), None
    except VerifierUnavailable as e:
        return None, f"check unavailable: {e}"
    except Exception as e:  # the image is returned whatever happens to its check
        log.exception("label check failed")
        return None, f"check failed: {type(e).__name__}: {e}"


def generate_and_check(
    img: Image.Image,
    weather: wg.Weather,
    *,
    auto_source: bool,
    use_diffusion: bool,
    labels: Sequence[GTBox],
    verify: bool,
    models: wg.Models,
    checker: PhotoChecker,
) -> CheckedGeneration:
    """Describe, generate and check one photo (see the module docstring for the policy).

    auto_source: detect the photo's time of day instead of trusting
    `weather.source_timeofday`. labels: boxes to pin during diffusion; those with a category
    are what the check looks for.
    """
    source = None
    if auto_source or verify:
        look = _describe(img, checker)
        if auto_source:
            weather = dataclasses.replace(weather, source_timeofday=look.timeofday)
        source = {**look.to_dict(), "used_timeofday": weather.source_timeofday}
        progress.report(
            "source", timeofday=look.timeofday, weather=look.weather, method=look.method
        )
    else:
        progress.report("source", skipped=True)

    out, meta = wg.generate(
        img,
        weather,
        use_diffusion=use_diffusion,
        preservation=True,
        # with their categories: E treats traffic signs and lights differently
        protected_boxes=[
            {"box": g.box, "category": g.category} if g.category else g.box for g in labels
        ],
        models=models,
    )

    if verify:
        verification, verification_error = _check(img, out, weather, labels, checker)
        progress.report("check")
    else:
        verification, verification_error = None, "not requested (verify=false)"
        progress.report("check", skipped=True)
    return CheckedGeneration(out, meta, verification, verification_error, source)
