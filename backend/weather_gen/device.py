"""Device selection (CUDA / Apple MPS / CPU), memory helpers, work resolution and the
shared model-loading fallback (hub/file errors only)."""

import gc
from typing import Optional


def detect_device(preferred: Optional[str] = None) -> str:
    """Return best available torch device ('cuda', 'mps', or 'cpu'); 'cpu' without torch
    (the API's physics-only mode runs without it)."""
    try:
        import torch
    except ImportError:
        return "cpu"

    if preferred and preferred not in ("auto", ""):
        req = preferred.lower()
        if req.startswith("cuda") and torch.cuda.is_available():
            return preferred
        if req == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if req == "cpu":
            return "cpu"
        print(f"[weather_gen] device '{preferred}' is not available, using the best available one")

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def clear_device_cache(device: str):
    import torch

    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        try:
            torch.mps.empty_cache()
        except (RuntimeError, AttributeError):  # older torch builds without an MPS allocator
            pass


def make_generator(device: str, seed: int):
    import torch

    # the generator must live on the pipeline's GPU ("cuda:1" for a second process on T4 x2)
    gen_device = device if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    return torch.Generator(device=gen_device).manual_seed(int(seed))


def cuda_index(device: str) -> int:
    """'cuda:1' -> 1, 'cuda' -> 0."""
    _, _, index = device.partition(":")
    return int(index) if index.isdigit() else 0


def vram_gb(device: str) -> float:
    import torch

    return torch.cuda.get_device_properties(cuda_index(device)).total_memory / (1024 ** 3)


def select_optimal_max_side(device: str) -> int:
    """Use 1024px wide processing (1024x576) on >=10GB CUDA GPUs (Colab T4 / Kaggle P100) for crisp details."""
    if not device.startswith("cuda"):
        return 768
    import torch

    if torch.cuda.is_available():
        try:
            if vram_gb(device) >= 10.0:
                return 1024
        except RuntimeError:  # cannot read device properties: use the safe size
            return 768
    return 768


def compute_work_size(size: tuple[int, int], max_side: int = 1024) -> tuple[int, int]:
    """Keep aspect ratio and round dimensions to multiples of 8 (1280x720 -> 1024x576 on GPU)."""
    width, height = size
    scale = min(1.0, max_side / max(width, height))
    w8 = max(64, int(round((width * scale) / 8.0)) * 8)
    h8 = max(64, int(round((height * scale) / 8.0)) * 8)
    return (w8, h8)


# Hub/network/file errors that justify a fallback (base model, Tile, LCM, depth). Everything else
# (CUDA OOM, RuntimeError) propagates so it is not hidden behind a quieter model.
LOAD_FALLBACK_ERRORS = (OSError, ValueError)


def load_with_fallback(load, preferred: str, fallback: str, *, errors: tuple = LOAD_FALLBACK_ERRORS):
    """load(preferred); on one of `errors` print why and load(fallback). Returns (object, model id
    actually loaded). Other errors (OOM, bugs) propagate, so they are never hidden (CLAUDE.md §7.5)."""
    try:
        return load(preferred), preferred
    except errors as e:
        if preferred == fallback:
            raise
        print(f"[weather_gen] could not load {preferred} ({type(e).__name__}: {e}); falling back to {fallback}")
        return load(fallback), fallback
