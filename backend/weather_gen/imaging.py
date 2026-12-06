"""Small image helpers shared by every step: Rec. 709 luma, time-of-day guess from
brightness, exposure lift."""

import numpy as np
from PIL import Image

DEFAULT_EXPOSURE_EV = 3.0
MAX_EXPOSURE_EV = 6.0
LUMA_WEIGHTS = np.float32([0.2126, 0.7152, 0.0722])  # Rec. 709 luma from RGB


def infer_timeofday(img: Image.Image) -> str:
    """Automatically estimate whether a road image was captured at night, dawn/dusk, or daytime."""
    preview = img.convert("RGB")
    preview.thumbnail((320, 180), Image.Resampling.BILINEAR)
    arr = np.asarray(preview, dtype=np.float32)
    luma = arr @ LUMA_WEIGHTS
    upper = luma[: max(1, int(luma.shape[0] * 0.55))]
    median_luma = float(np.median(luma))
    upper_p75 = float(np.percentile(upper, 75))
    dark_fraction = float(np.mean(luma < 38.0))
    if (median_luma < 48.0 and dark_fraction > 0.45) or upper_p75 < 42.0:
        return "night"
    if median_luma < 92.0 and upper_p75 < 115.0:
        return "dawn/dusk"
    return "daytime"


def adjust_exposure(img: Image.Image, exposure_ev: float = DEFAULT_EXPOSURE_EV) -> Image.Image:
    """Brighten existing RGB pixels in linear space with smooth highlight roll-off."""
    exposure_ev = float(exposure_ev)
    if not 0 <= exposure_ev <= MAX_EXPOSURE_EV:
        raise ValueError(f"exposure_ev must be between 0 and {MAX_EXPOSURE_EV:g}")

    rgb_image = img.convert("RGB")
    if exposure_ev == 0:
        return rgb_image

    rgb = np.asarray(rgb_image, dtype=np.float32) / 255.0
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    peak = linear.max(axis=2, keepdims=True)
    gain = 2.0 ** exposure_ev
    linear *= gain / (1.0 + (gain - 1.0) * peak)
    rgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    return Image.fromarray(np.rint(np.clip(rgb, 0, 1) * 255.0).astype(np.uint8))
