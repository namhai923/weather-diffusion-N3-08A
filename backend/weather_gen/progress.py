"""Progress reports of a running generate() call, for a caller that shows the work as it happens.

The pipeline calls report(step, **data) when a step has finished (and on every diffusion step).
Nothing listens unless a caller wraps the run in reporting(listener); then the listener gets
(step, data) in the thread that runs generate(). generate() keeps its signature: the listener
travels in a context variable, so each thread (each job) has its own.

Steps, in pipeline order (the preview reports "prompt" before "controls" and has no diffusion):
    depth      data: image (colourised depth map, PIL)
    scene      data: scene (SegFormer scene class or None), image (the photo with what
               segmentation found painted on, PIL; None without segmentation), error (why
               there is no segmentation, else None)
    controls   data: canny, depth (control images at the diffusion work size, PIL)
    prompt     data: prompt, negative, dropped (phrases cut to fit 77 tokens), strength (None
               in the preview), scales (ControlNet scales, None in the preview), work_size
               ([w, h] the diffusion runs at)
    diffusion  data: step, steps (denoising steps done / in this run), preview (rough RGB
               decode of the latents, PIL, every few steps; absent on the others)
    physics    data: image (the result with rain, snow and fog on, PIL)
    details    data: image (the result with the source's contours relit into it, PIL), before
               (the result without them, PIL); only
               with preservation=True (E)

A listener that raises stops the generation: keep listeners cheap and safe.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterator, Optional

Listener = Callable[[str, dict[str, Any]], None]

_listener: ContextVar[Optional[Listener]] = ContextVar("weather_gen_progress", default=None)

# Rough linear map from SD 1.5 latents (4 channels) to RGB: enough for a blurry live preview
# without running the VAE decoder. Rows: latent channels; columns: R, G, B.
LATENT_RGB = (
    (0.3512, 0.2297, 0.3227),
    (0.3250, 0.4974, 0.2350),
    (-0.2829, 0.1762, 0.2721),
    (-0.2120, -0.2616, -0.5458),
)
PREVIEW_EVERY = 3  # diffusion steps between latent previews


def active() -> bool:
    """True when a listener is set: skip work (images, previews) that only a listener needs."""
    return _listener.get() is not None


def report(step: str, /, **data: Any) -> None:
    # step is positional-only: the diffusion step reports its own step=N in data
    listener = _listener.get()
    if listener is not None:
        listener(step, data)


@contextmanager
def reporting(listener: Listener) -> Iterator[None]:
    """Send this thread's progress reports to listener while the block runs."""
    token = _listener.set(listener)
    try:
        yield
    finally:
        _listener.reset(token)


def latent_preview(latents):
    """Rough RGB image (PIL) of SD latents (torch tensor, batch first), at latent size."""
    import torch
    from PIL import Image

    factors = torch.tensor(LATENT_RGB, dtype=torch.float32, device=latents.device)
    rgb = torch.einsum("chw,cr->hwr", latents[0].float(), factors)
    rgb = ((rgb + 1.0) / 2.0).clamp(0.0, 1.0).mul(255).to(torch.uint8).cpu().numpy()
    return Image.fromarray(rgb)
