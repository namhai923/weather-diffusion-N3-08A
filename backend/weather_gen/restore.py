"""Detail restore after diffusion: fine source detail put back without the grain of
lifted night shadows."""

from typing import Optional

import cv2
import numpy as np
from PIL import Image

from .imaging import LUMA_WEIGHTS
from .plan import EditPlan
from .scene import SceneMasks


def restore_visible_object_details(
    diffused_img: Image.Image,
    raw_img: Image.Image,
    preconditioned_img: Image.Image,
    plan: EditPlan,
    *,
    disparity: np.ndarray,
    masks: Optional[SceneMasks] = None,
) -> Image.Image:
    """Native-resolution detail restore that does not copy the grain of lifted night shadows.

    - For Night->Day: ONLY locks bright high-SNR raw markings (white lane stripes, 'ONLY' road paint,
      crisp lit tower/sign edges where raw_luma >= 85) and applies a clean photographic luminance
      unsharp mask so Realistic Vision V5.1's clean daytime surfaces stay sharp and low-grain.
    - For Daytime source: preserves fine daytime micro-details gently across visible objects.
    """
    masks = masks or SceneMasks()
    sky_alpha, halo_mask = masks.sky_alpha, masks.halo_mask
    target_size = raw_img.size
    diff_rgb = np.asarray(diffused_img.resize(target_size, Image.Resampling.LANCZOS).convert("RGB"), dtype=np.uint8)
    raw_u8 = np.asarray(raw_img.convert("RGB"), dtype=np.uint8)
    raw_arr = raw_u8.astype(np.float32)
    h, w_px = raw_arr.shape[:2]

    raw_luma = raw_arr @ LUMA_WEIGHTS
    lab_diff = cv2.cvtColor(diff_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    diff_l = lab_diff[..., 0]

    sigma_hf = max(1.3, min(w_px, h) / 450.0)
    diff_low = cv2.GaussianBlur(diff_l, (0, 0), sigma_hf)
    diff_hf = diff_l - diff_low
    # high-frequency detail of the source luminance; each branch clips it to its own range
    raw_l = cv2.cvtColor(raw_u8, cv2.COLOR_RGB2LAB).astype(np.float32)[..., 0]
    raw_hf_full = raw_l - cv2.GaussianBlur(raw_l, (0, 0), sigma_hf)

    if plan.source_time == "night":
        # Strictly high-SNR crisp features ONLY (lane paint, bright white tower rim, sign text)
        local_med = cv2.GaussianBlur(raw_luma, (0, 0), 7.0)
        high_snr = np.clip((raw_luma - 82.0) / 45.0, 0.0, 1.0) * np.clip((np.abs(raw_luma - local_med) - 10.0) / 25.0, 0.0, 1.0)
        if halo_mask is not None and halo_mask.shape == (h, w_px):
            halo_soft = cv2.GaussianBlur((halo_mask > 0).astype(np.float32), (0, 0), 5.0)
            high_snr *= np.clip(1.0 - halo_soft * 1.5, 0.0, 1.0)
        if sky_alpha is not None and sky_alpha.shape == (h, w_px):
            high_snr *= np.clip(1.0 - sky_alpha * 1.4, 0.0, 1.0)

        raw_hf = np.clip(raw_hf_full, -18.0, 18.0)
        hf_blend = np.clip(high_snr * 0.38, 0.0, 0.38)
        fused_hf = diff_hf * (1.0 - hf_blend) + raw_hf * hf_blend
    elif plan.target_time == "night":
        # Day->Night: Lock original object colors (A, B in LAB) and edges while keeping the generated night lighting and lamp glow.
        pre_u8 = np.asarray(preconditioned_img.resize(target_size, Image.Resampling.LANCZOS).convert("RGB"), dtype=np.uint8)
        lab_pre = cv2.cvtColor(pre_u8, cv2.COLOR_RGB2LAB).astype(np.float32)

        lit_night = np.clip((diff_l - 20.0) / 42.0, 0.0, 1.0)
        # Do NOT overwrite glowing red taillights or warm streetlamp halos synthesized by AI
        red_glow = np.clip((diff_rgb[..., 0].astype(np.float32) - diff_rgb[..., 1].astype(np.float32) - 42.0) / 45.0, 0.0, 1.0)
        sky_keep = np.clip(sky_alpha * 1.4, 0.0, 1.0) if (sky_alpha is not None and sky_alpha.shape == (h, w_px)) else 0.0

        # Restore 78% of true preconditioned object chrominance (yellow lane lines, silver/white cars, green railings)
        color_lock = np.clip(lit_night * (1.0 - red_glow) * (1.0 - sky_keep) * 0.78, 0.0, 0.78)
        lab_diff[..., 1] = lab_diff[..., 1] * (1.0 - color_lock) + lab_pre[..., 1] * color_lock
        lab_diff[..., 2] = lab_diff[..., 2] * (1.0 - color_lock) + lab_pre[..., 2] * color_lock

        raw_hf = np.clip(raw_hf_full, -15.0, 15.0)
        hf_blend = np.clip(lit_night * (1.0 - red_glow) * (1.0 - sky_keep) * 0.32, 0.0, 0.32)
        fused_hf = diff_hf * (1.0 - hf_blend) + raw_hf * hf_blend
    else:
        # Clean daytime weather transition: transfer crisp micro-detail gently outside sky
        vis_conf = np.clip((raw_luma - 28.0) / 35.0, 0.0, 1.0)
        if sky_alpha is not None and sky_alpha.shape == (h, w_px):
            vis_conf *= np.clip(1.0 - sky_alpha * 1.3, 0.0, 1.0)
        raw_hf = np.clip(raw_hf_full, -16.0, 16.0)
        hf_blend = np.clip(vis_conf * 0.28, 0.0, 0.28)
        fused_hf = diff_hf * (1.0 - hf_blend) + raw_hf * hf_blend

    # Clean photographic unsharp polish on Diffusion luminance (gentle in dark night regions & dense fog)
    distance = 1.0 - disparity
    fog_atten = np.exp(-1.5 * (plan.weather.fog_density / 100.0) * np.clip(distance, 0.0, 1.0))
    if plan.target_time == "night" and plan.source_time != "night":
        fog_atten *= np.clip((diff_l - 18.0) / 45.0, 0.15, 1.0)
    edge_gate = np.clip((np.abs(fused_hf) - 1.5) / 5.0, 0.0, 1.0)
    sharpen_gain = 1.0 + 0.28 * edge_gate * fog_atten

    lab_diff[..., 0] = np.clip(diff_low + fused_hf * sharpen_gain, 0.0, 255.0)
    return Image.fromarray(cv2.cvtColor(lab_diff.astype(np.uint8), cv2.COLOR_LAB2RGB))
