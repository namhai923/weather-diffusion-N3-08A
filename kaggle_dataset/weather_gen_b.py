"""
weather_gen_b.py - implementation B as a module.

Converted from notebooks/bdd100k_weather_augmentation.ipynb so it can be imported like
weather_gen_a.py and weather_gen_c.py. Code is the notebook's own (where the notebook
defines a function several times, the last definition is used, as it is when the notebook
runs). Widgets, data loading and the batch loop are left out; generate() below runs the
notebook's per-image loop body for one image.

Pipeline per image: CLIP road-scene class -> prompts -> box-lock params -> depth +
box-aware Canny -> physics prior painted onto the input -> Multi-ControlNet img2img
(Depth + Canny) -> resize back.
"""

import re
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import (
    ControlNetModel,
    MultiControlNetModel,
    StableDiffusionControlNetImg2ImgPipeline,
    StableDiffusionXLControlNetImg2ImgPipeline,
    UniPCMultistepScheduler,
)
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


ARCH = "realistic_sd15"


DEPTH_BACKEND = "depth_anything"


INFER_WIDTH = 1024


INFER_HEIGHT = 576


CANNY_LOW = 100


CANNY_HIGH = 200


GUIDANCE_SCALE = 6.0


NUM_INFERENCE_STEPS = 30


ENABLE_RELIGHT_PRIOR = True


SCENE_CLASSIFIER_MODEL = "openai/clip-vit-base-patch32"


SEED = 42


TIME_OPTIONS = ["night", "dawn/dusk", "daytime"]


WEATHER_OPTIONS = ["clear", "partly cloudy", "overcast", "rainy", "snowy", "foggy"]


DENSITY_OPTIONS = ["light", "medium", "heavy"]


SUN_OPTIONS = ["off", "soft", "bright", "golden"]


DEFAULT_SCENE = "city street"


UNDEFINED_VALUES = frozenset({"", "undefined", "none", "null"})


def is_undefined_attribute(value: object) -> bool:
    if value is None:
        return True
    return str(value).strip().lower() in UNDEFINED_VALUES


TIME_DESCRIPTIONS = {
    "daytime": "during bright natural daytime",
    "night": "pitch-dark midnight, at night",
    "dawn/dusk": "during dim twilight at dusk",
}


WEATHER_DESCRIPTIONS = {
    "clear": "clear weather",
    "overcast": "overcast cloudy weather",
    "rainy": "rainy weather",
    "snowy": "snowy winter weather",
    "foggy": "thick foggy weather",
    "partly cloudy": "partly cloudy sky",
}


RAIN_DENSITY_DETAILS = {
    "light": "light drizzle, sparse falling rain droplets, damp asphalt road with subtle reflections",
    "medium": "wet asphalt road with realistic reflections, falling rain droplets, rainwater puddles",
    "heavy": (
        "heavy torrential downpour, dense falling rain streaks, "
        "wet asphalt road with realistic reflections, water spray"
    ),
}


CLOUD_DENSITY_DETAILS = {
    "light": "few scattered white clouds in a bright open sky, crisp ambient light",
    "medium": "moderate cumulus clouds across the sky, balanced diffused ambient light",
    "heavy": "thick dense dark storm clouds covering the sky, heavy overcast diffused lighting",
}


SNOW_DENSITY_DETAILS = {
    "light": "light snowfall, sparse falling snowflakes, lightly dusted snow-covered sidewalks and roadside",
    "medium": "snow-covered sidewalks and roadside, slushy wet road, falling snow",
    "heavy": (
        "heavy blizzard snowfall, dense falling snow, "
        "thick snow-covered sidewalks and roadside, slushy wet road"
    ),
}


TIME_LIGHTING_DETAILS = {
    "night": (
        "glowing streetlights, bright white car headlights illuminating the road, "
        "glowing red taillights, dark night sky"
    ),
    "daytime": (
        "natural bright sunlight, clear visibility, crisp shadows, no car headlights, "
        "even daylight illumination"
    ),
    "dawn/dusk": "warm low-angle twilight light, soft elongated shadows, dim glowing streetlights",
}


WEATHER_SURFACE_DETAILS = {
    "rainy": RAIN_DENSITY_DETAILS["medium"],
    "snowy": SNOW_DENSITY_DETAILS["medium"],
    "foggy": "dense mist, low visibility in the distance, hazy atmosphere",
    "clear": "dry asphalt road, clean air",
    "overcast": f"{CLOUD_DENSITY_DETAILS['medium']}, matte asphalt road",
    "partly cloudy": CLOUD_DENSITY_DETAILS["medium"],
}


BASE_NEGATIVE_PROMPT = (
    "cartoon, anime, 3d render, painting, illustration, blurry, distorted cars, "
    "moved vehicles, added cars, removed cars, deformed traffic signs, warped lane lines, "
    "changed buildings, altered road geometry, lowres, watermark, artifacts"
)


NIGHT_NEGATIVE_ADDITION = (
    "daytime, daylight, sunlight, bright sky, white sky, blue sky, overcast daylight, sunny"
)


DAYTIME_NEGATIVE_ADDITION = (
    "night, dark sky, midnight, pitch black, glowing headlights, streetlights turned on, "
    "headlight beams, taillight glow, orange streetlamp cast, dark shadows, underexposed"
)


WEATHER_NEGATIVE_ADDITIONS = {
    "rainy": "dry road, dry asphalt, clear dry weather",
    "snowy": "dry road, green leaves, summer",
    "foggy": "clear visibility, sharp distant horizon, cloudless sky",
}


SCENE_STRUCTURAL_ANCHORS = {
    "city street": "urban city street with existing buildings, sidewalks, and traffic lights",
    "highway": "open multi-lane highway with highway guardrails and highway signs",
    "residential": "residential neighborhood street with houses, trees, and parked cars",
    "tunnel": "inside an enclosed road tunnel with concrete walls, ceiling, and roadway",
}


SCENE_NEGATIVE_CONSTRAINTS = {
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


TUNNEL_WEATHER_DESCRIPTIONS = {
    "clear": "clear conditions outside the tunnel",
    "overcast": "overcast conditions outside the tunnel",
    "rainy": "rainy conditions outside the tunnel",
    "snowy": "snowy conditions outside the tunnel",
    "foggy": "foggy conditions outside the tunnel",
    "partly cloudy": "partly cloudy conditions outside the tunnel",
}


TUNNEL_TIME_LIGHTING_DETAILS = {
    "night": "tunnel lights illuminating the enclosed roadway, no visible sky",
    "daytime": "neutral daylight illumination inside the tunnel, no direct sun",
    "dawn/dusk": "warm diffuse twilight at the tunnel entrance, tunnel lights softly visible",
}


def generate_prompts(
    source_attributes: dict[str, Any],
    target_time: str | None = None,
    target_weather: str | None = None,
    rain_density: str = "medium",
    cloud_density: str = "medium",
    snow_density: str = "medium",
    sun_level: str = "bright",
    scene_context: str | None = None,
) -> dict[str, str]:
    raw_scene = source_attributes.get("scene")
    scene = (
        scene_context
        if scene_context in SCENE_STRUCTURAL_ANCHORS
        else DEFAULT_SCENE if is_undefined_attribute(raw_scene)
        else str(raw_scene).strip().lower()
    )

    src_time = str(source_attributes.get("timeofday", "undefined")).strip().lower()
    src_weather = str(source_attributes.get("weather", "undefined")).strip().lower()
    resolved_time = (target_time or src_time).strip().lower()
    resolved_weather = (target_weather or src_weather).strip().lower()

    if scene == "tunnel":
        weather_desc = TUNNEL_WEATHER_DESCRIPTIONS[resolved_weather]
        if resolved_weather == "rainy":
            weather_desc = f"{rain_density} {weather_desc}"
            surface_detail = {
                "light": "damp tunnel asphalt with subtle reflections, no visible rainfall inside",
                "medium": "wet reflective tunnel asphalt, no visible rainfall inside",
                "heavy": "very wet reflective tunnel asphalt, no visible rainfall inside",
            }.get(rain_density, "wet reflective tunnel asphalt, no visible rainfall inside")
        elif resolved_weather == "snowy":
            weather_desc = f"{snow_density} {weather_desc}"
            surface_detail = (
                "wet or slushy asphalt near the tunnel entrance, no snowfall inside the tunnel"
            )
        elif resolved_weather == "foggy":
            surface_detail = "light haze near the distant tunnel exit"
        elif resolved_weather in ("overcast", "partly cloudy"):
            surface_detail = "soft diffuse light inside the enclosed tunnel"
        else:
            surface_detail = "dry asphalt and clean air inside the tunnel"
        time_detail = TUNNEL_TIME_LIGHTING_DETAILS[resolved_time]
    else:
        weather_desc = WEATHER_DESCRIPTIONS[resolved_weather]
        if resolved_weather == "rainy":
            weather_desc = f"{rain_density} {weather_desc}"
            surface_detail = RAIN_DENSITY_DETAILS.get(
                rain_density, RAIN_DENSITY_DETAILS["medium"]
            )
        elif resolved_weather in ("overcast", "partly cloudy"):
            weather_desc = f"{cloud_density} {weather_desc}"
            cloud_detail = CLOUD_DENSITY_DETAILS.get(
                cloud_density, CLOUD_DENSITY_DETAILS["medium"]
            )
            surface_detail = (
                f"{cloud_detail}, matte asphalt road"
                if resolved_weather == "overcast"
                else cloud_detail
            )
        elif resolved_weather == "snowy":
            weather_desc = f"{snow_density} {weather_desc}"
            surface_detail = SNOW_DENSITY_DETAILS.get(
                snow_density, SNOW_DENSITY_DETAILS["medium"]
            )
            if scene == "highway":
                surface_detail = (
                    f"{snow_density} snow along highway shoulders, "
                    "slushy highway lanes, falling snow"
                )
        else:
            surface_detail = WEATHER_SURFACE_DETAILS[resolved_weather]
        time_detail = TIME_LIGHTING_DETAILS[resolved_time]

    lighting_and_surface = f"{time_detail}, {surface_detail}"
    sun_desc = {
        "soft": "soft natural sunlight, bright sky, clear visibility",
        "bright": "bright sunny day, warm sunlight, vivid clear sky, high visibility, crisp road details",
        "golden": "warm golden sun low in the sky, natural sunbeams, bright horizon",
    }.get(sun_level, "")
    if (
        sun_desc
        and resolved_time in ("daytime", "dawn/dusk")
        and resolved_weather not in ("foggy", "rainy")
        and scene != "tunnel"
    ):
        lighting_and_surface = f"{lighting_and_surface}, {sun_desc}"

    scene_anchor = SCENE_STRUCTURAL_ANCHORS.get(scene, scene)
    positive_prompt = (
        f"dashcam view driving on the same {scene_anchor}, "
        "preserve the source camera viewpoint, road geometry, lane layout, "
        "and existing roadside structures, "
        f"{TIME_DESCRIPTIONS[resolved_time]}, {weather_desc}, "
        f"{lighting_and_surface}, photorealistic, raw photo, realistic street photography, "
        "8k uhd, sharp focus"
    )

    neg_parts = [BASE_NEGATIVE_PROMPT]
    if scene in SCENE_NEGATIVE_CONSTRAINTS:
        neg_parts.append(SCENE_NEGATIVE_CONSTRAINTS[scene])
    if scene == "tunnel":
        neg_parts.append(
            "open sky, sky, clouds, cloud, sun, sunlight, blue sky, outdoor horizon, "
            "open landscape, trees, roadside buildings, sidewalks"
        )
    if resolved_time == "daytime":
        if scene == "tunnel":
            neg_parts.append("nighttime, pitch-black tunnel, glowing car headlights")
        else:
            neg_parts.append(DAYTIME_NEGATIVE_ADDITION)
            if sun_level in ("bright", "golden") and resolved_weather in (
                "clear",
                "partly cloudy",
            ):
                neg_parts.append("haze, dim lighting, gloomy grey sky, foggy")
    elif resolved_time == "night":
        neg_parts.append(NIGHT_NEGATIVE_ADDITION)
    if resolved_weather in WEATHER_NEGATIVE_ADDITIONS:
        neg_parts.append(WEATHER_NEGATIVE_ADDITIONS[resolved_weather])

    return {
        "positive_prompt": positive_prompt,
        "negative_prompt": ", ".join(neg_parts),
        "scene": scene,
        "source_time": src_time,
        "source_weather": src_weather,
        "target_time": resolved_time,
        "target_weather": resolved_weather,
    }


class RoadSceneClassifier:
    """Phân loại loại đường bằng CLIP; không sinh caption tự do."""

    SCENE_LABELS = ("city street", "highway", "residential", "tunnel")
    SCENE_PROMPTS = (
        "a dashcam photo of an urban city street with buildings and sidewalks",
        "a dashcam photo of an open multi-lane highway with guardrails",
        "a dashcam photo of a residential neighborhood street with houses and trees",
        "a dashcam photo inside an enclosed road tunnel with concrete walls and ceiling",
    )

    def __init__(self, model_id: str = SCENE_CLASSIFIER_MODEL) -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        print(f"Đang tải bộ phân loại bối cảnh đường (CLIP): {model_id}...")
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(
            model_id, torch_dtype=dtype
        ).to(self.device).eval()

    def classify(self, image: Image.Image) -> str:
        rgb = image.convert("RGB")
        rgb_np = np.asarray(rgb, dtype=np.uint8)
        if float(rgb_np.mean()) < 75.0:
            lab = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_ch = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8)).apply(l_ch)
            rgb = Image.fromarray(
                cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2RGB),
                mode="RGB",
            )

        inputs = self.processor(
            text=self.SCENE_PROMPTS,
            images=rgb,
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        with torch.inference_mode():
            logits = self.model(**inputs).logits_per_image[0]
        return self.SCENE_LABELS[int(logits.argmax().item())]


DEPTH_MODEL_IDS = {
    "depth_anything": "depth-anything/Depth-Anything-V2-Small-hf",
    "midas": "Intel/dpt-hybrid-midas",
}


def round_to_multiple_of_8(value: int) -> int:
    return max(8, ((value + 4) // 8) * 8)


def extract_box_aware_canny_map(
    image: Image.Image,
    target_size: tuple[int, int],
    labels: list[dict[str, Any]] | None = None,
    orig_size: tuple[int, int] | None = None,
    low_threshold: int = 100,
    high_threshold: int = 200,
    box_lock_strictness: float = 0.85,
    suppress_mask: np.ndarray | None = None,
) -> Image.Image:
    """Trích xuất Canny toàn cảnh kết hợp tăng cường biên độ nhạy cao bên trong các BBox
    để khóa cứng hình dáng và vị trí của toàn bộ vật thể đã gán nhãn ở ảnh gốc."""
    rgb = image.convert("RGB")
    if rgb.size != target_size:
        rgb = rgb.resize(target_size, Image.Resampling.LANCZOS)
    gray = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)

    # Tiền xử lý nhẹ bằng CLAHE nếu ảnh quá tối để bắt được đường biên xe/vạch kẻ đường
    if float(gray.mean()) < 75.0:
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        gray_for_edges = clahe.apply(gray)
    else:
        gray_for_edges = gray

    # Biên toàn cảnh (bối cảnh xung quanh)
    bg_low = max(40, int(low_threshold * (1.15 - 0.35 * box_lock_strictness)))
    bg_high = max(90, int(high_threshold * (1.15 - 0.35 * box_lock_strictness)))
    edges = cv2.Canny(gray_for_edges, threshold1=bg_low, threshold2=bg_high)

    # Tăng cường biên chi tiết trong từng BBox gốc để không bao giờ bị mất hoặc lệch box
    if labels and box_lock_strictness > 0.0:
        src_w, src_h = orig_size if orig_size is not None else target_size
        dst_w, dst_h = target_size
        sx = dst_w / max(1, src_w)
        sy = dst_h / max(1, src_h)

        fine_low = max(25, int(low_threshold * 0.45))
        fine_high = max(65, int(high_threshold * 0.45))
        fine_edges = cv2.Canny(gray_for_edges, threshold1=fine_low, threshold2=fine_high)

        box_mask = np.zeros_like(edges)
        for lbl in labels:
            box = lbl.get("box2d") if isinstance(lbl, dict) else None
            if not isinstance(box, dict):
                continue
            x1 = max(0, min(dst_w, int(round(float(box["x1"]) * sx))))
            y1 = max(0, min(dst_h, int(round(float(box["y1"]) * sy))))
            x2 = max(0, min(dst_w, int(round(float(box["x2"]) * sx))))
            y2 = max(0, min(dst_h, int(round(float(box["y2"]) * sy))))
            if x2 > x1 and y2 > y1:
                box_mask[y1:y2, x1:x2] = 255

        edges = np.where(box_mask > 0, np.maximum(edges, fine_edges), edges)

    if suppress_mask is not None and suppress_mask.shape == edges.shape:
        edges = np.where(suppress_mask > 0, 0, edges).astype(np.uint8)
    return Image.fromarray(np.stack([edges, edges, edges], axis=-1), mode="RGB")


class DepthEstimator:
    def __init__(self, backend: str = "depth_anything", device: str = "cuda") -> None:
        self.model_id = DEPTH_MODEL_IDS[backend]
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print(f"Đang tải mô hình Depth ({backend}): {self.model_id}...")
        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        self.model = (
            AutoModelForDepthEstimation.from_pretrained(self.model_id).to(self.device).eval()
        )

    def estimate(self, image: Image.Image, target_size: tuple[int, int]) -> Image.Image:
        rgb = image.convert("RGB")
        # Nếu ảnh đầu vào là ban đêm quá tối, nâng sáng nhẹ bản sao đầu vào cho Depth model
        # để ước lượng độ sâu xe cộ và nhà cửa xung quanh chuẩn xác hơn
        rgb_np = np.asarray(rgb, dtype=np.uint8)
        if float(rgb_np.mean()) < 70.0:
            lab = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_ch = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l_ch)
            rgb_for_depth = Image.fromarray(
                cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2RGB), mode="RGB"
            )
        else:
            rgb_for_depth = rgb

        out_w, out_h = target_size
        inputs = self.processor(images=rgb_for_depth, return_tensors="pt")
        inputs = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }

        with torch.inference_mode():
            pred = self.model(**inputs).predicted_depth

        if pred.ndim == 2:
            depth_4d = pred.unsqueeze(0).unsqueeze(0)
        elif pred.ndim == 3:
            depth_4d = pred.unsqueeze(1)
        elif pred.ndim == 4:
            depth_4d = pred
        else:
            raise ValueError(f"Unexpected depth shape: {tuple(pred.shape)}")
        if float((depth_4d.max() - depth_4d.min()).item()) < 1e-5:
            return Image.fromarray(np.zeros((out_h, out_w, 3), dtype=np.uint8), mode="RGB")

        resized = F.interpolate(
            depth_4d.float(), size=(out_h, out_w), mode="bicubic", align_corners=False
        ).squeeze()
        depth_np = resized.detach().cpu().numpy()
        d_min, d_max = float(depth_np.min()), float(depth_np.max())
        denom = d_max - d_min
        if denom < max(1e-5, 1e-5 * max(abs(d_min), abs(d_max))):
            norm = np.zeros(depth_np.shape, dtype=np.uint8)
        else:
            norm = np.clip(((depth_np - d_min) / denom) * 255.0, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(np.stack([norm, norm, norm], axis=-1), mode="RGB")


def _relight_night_to_day(
    rgb_u8: np.ndarray,
    far_mask: np.ndarray,
    target_time: str,
    target_weather: str,
    glare_mask: np.ndarray | None = None,
    seed: int | None = 42,
) -> np.ndarray:
    """Nâng sáng đêm -> ngày: xóa hẳn đốm đèn thành mây + LAB CLAHE + khử ám vàng + nền trời."""
    if glare_mask is not None and int(glare_mask.sum()) > 0:
        rgb_u8 = cv2.inpaint(rgb_u8, glare_mask, inpaintRadius=15, flags=cv2.INPAINT_TELEA)

    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[..., 0]
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch.astype(np.uint8)).astype(np.float32)
    l_lifted = np.clip(0.50 * l_eq + 0.50 * np.power(l_ch / 255.0, 0.65) * 255.0, 0, 230)
    lab[..., 0] = l_lifted

    # Khử ám cam/vàng của đèn đường natri ban đêm về ánh sáng ban ngày trung tính
    b_ch = lab[..., 2]
    warm_excess = np.maximum(0.0, b_ch - 134.0)
    lab[..., 2] = np.clip(b_ch - 0.55 * warm_excess, 100.0, 165.0)
    res = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(
        np.float32
    ) / 255.0

    if target_time == "daytime":
        h, w = res.shape[:2]
        rng = np.random.default_rng(0 if seed is None else seed)
        cloud_tex = cv2.GaussianBlur(
            cv2.resize(rng.random((max(4, h // 16), max(4, w // 16))).astype(np.float32), (w, h)),
            (31, 31),
            0,
        )[..., None]
        sky_base = (
            np.array([0.76, 0.87, 0.98], dtype=np.float32)
            if target_weather in ("clear", "partly cloudy")
            else np.array([0.78, 0.81, 0.84], dtype=np.float32)
        )
        sky_with_clouds = np.clip(sky_base * (0.90 + 0.20 * cloud_tex), 0.0, 1.0)
        sky_blend = np.clip(far_mask * 0.78, 0.0, 0.82)
        res = res * (1.0 - sky_blend) + sky_with_clouds * sky_blend
    else:
        res = res * ((1.0 - far_mask) + far_mask * np.array([1.12, 0.95, 0.86], dtype=np.float32))
    return res


def _motion_blur_kernel(length: int, angle_deg: float) -> np.ndarray:
    ksize = max(3, length | 1)
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle_deg, 1.0)
    rotated = cv2.warpAffine(kernel, rot, (ksize, ksize))
    s = float(rotated.sum())
    return rotated / s if s > 0 else kernel


def build_sky_glare_mask(
    rgb_u8: np.ndarray,
    depth_map: Image.Image,
    labels: list[dict[str, Any]] | None = None,
    orig_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Phát hiện đốm sáng/quầng đèn trên nền trời đêm để xóa thành mây (bảo vệ vùng BBox)."""
    h, w = rgb_u8.shape[:2]
    depth_l = depth_map.convert("L").resize((w, h), Image.Resampling.BILINEAR)
    depth_f = np.asarray(depth_l, dtype=np.float32) / 255.0
    far_mask = np.clip((0.38 - depth_f) / 0.38, 0.0, 1.0)
    l_raw = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)[..., 0]
    glare = ((l_raw > 185) & (far_mask > 0.20)).astype(np.uint8) * 255

    def _clear_boxes(mask_arr: np.ndarray) -> np.ndarray:
        if not labels:
            return mask_arr
        src_w, src_h = orig_size if orig_size is not None else (w, h)
        sx, sy = w / max(1, src_w), h / max(1, src_h)
        for lbl in labels:
            box = lbl.get("box2d") if isinstance(lbl, dict) else None
            if not isinstance(box, dict):
                continue
            x1 = max(0, min(w, int(round(float(box["x1"]) * sx))))
            y1 = max(0, min(h, int(round(float(box["y1"]) * sy))))
            x2 = max(0, min(w, int(round(float(box["x2"]) * sx))))
            y2 = max(0, min(h, int(round(float(box["y2"]) * sy))))
            if x2 > x1 and y2 > y1:
                mask_arr[y1:y2, x1:x2] = 0
        return mask_arr

    glare = _clear_boxes(glare)
    if int(glare.sum()) == 0:
        return glare
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    return _clear_boxes(cv2.dilate(glare, kernel, iterations=1))


def _apply_sun_glow(
    out: np.ndarray,
    far_mask: np.ndarray,
    sun_level: str,
    sun_x: float,
) -> np.ndarray:
    """Add natural sunlight lift and a radial sun glow in distant sky."""
    if sun_level == "off":
        return out
    h, w = out.shape[:2]
    sun_cfg = {
        "soft": (1.06, 0.25, np.array([1.00, 0.96, 0.88], dtype=np.float32)),
        "bright": (1.14, 0.55, np.array([1.00, 0.97, 0.85], dtype=np.float32)),
        "golden": (1.10, 0.65, np.array([1.00, 0.82, 0.52], dtype=np.float32)),
    }.get(sun_level, (1.14, 0.55, np.array([1.00, 0.97, 0.85], dtype=np.float32)))
    lift, intensity, tint = sun_cfg

    out = np.clip(out * lift, 0.0, 1.0)
    cx = float(np.clip(sun_x, 0.1, 0.9)) * w
    cy = 0.18 * h
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt(((xx - cx) / max(1.0, w * 0.16)) ** 2 + ((yy - cy) / max(1.0, h * 0.18)) ** 2)
    halo = np.exp(-dist * 1.8)[..., None] * far_mask
    disc = np.exp(-(dist ** 2) * 18.0)[..., None] * far_mask
    return np.clip(out + (halo * 0.45 + disc) * intensity * tint, 0.0, 1.0)


def apply_weather_time_prior(
    image: Image.Image,
    depth_map: Image.Image,
    source_time: str,
    target_time: str,
    target_weather: str,
    rain_density: str = "medium",
    cloud_density: str = "medium",
    snow_density: str = "medium",
    sun_level: str = "bright",
    sun_x: float = 0.72,
    seed: int | None = 42,
) -> Image.Image:
    rgb = image.convert("RGB")
    w, h = rgb.size
    rgb_u8 = np.asarray(rgb, dtype=np.uint8)
    out = rgb_u8.astype(np.float32) / 255.0
    depth_l = depth_map.convert("L").resize((w, h), Image.Resampling.BILINEAR)
    depth_f = np.asarray(depth_l, dtype=np.float32) / 255.0
    far_mask = np.clip((0.38 - depth_f) / 0.38, 0.0, 1.0)[..., None]

    src_t = source_time.strip().lower()
    tgt_t = target_time.strip().lower()
    tgt_w = target_weather.strip().lower()

    if tgt_t == "night" and src_t != "night":
        out = np.power(np.clip(out, 1e-4, 1.0), 2.0) * 0.45
        sky_factor = 1.0 - 0.72 * far_mask
        out = out * sky_factor * np.array([0.82, 0.90, 1.15], dtype=np.float32)
    elif tgt_t == "dawn/dusk" and src_t == "daytime":
        out = np.power(np.clip(out, 1e-4, 1.0), 1.35) * 0.72
        twilight_tint = np.array([1.14, 0.94, 0.84], dtype=np.float32)
        out = out * ((1.0 - far_mask) + far_mask * twilight_tint)
    elif tgt_t in ("daytime", "dawn/dusk") and src_t == "night":
        glare_mask = build_sky_glare_mask(rgb_u8, depth_map)
        out = _relight_night_to_day(
            rgb_u8, far_mask, tgt_t, tgt_w, glare_mask=glare_mask, seed=seed
        )

    if tgt_t in ("daytime", "dawn/dusk") and tgt_w not in ("foggy", "rainy"):
        out = _apply_sun_glow(out, far_mask, sun_level, sun_x)

    rng = np.random.default_rng(0 if seed is None else seed)

    # Điều chỉnh mật độ mây cho partly cloudy / overcast
    if tgt_w in ("partly cloudy", "overcast"):
        cloud_cfg = {
            "light": (0.10, 0.96),
            "medium": (0.28, 0.90),
            "heavy": (0.50, 0.82),
        }.get(cloud_density, (0.28, 0.90))
        sky_darken, ground_dim = cloud_cfg
        cloud_noise = cv2.GaussianBlur(
            cv2.resize(rng.random((h // 16, w // 16)).astype(np.float32), (w, h)),
            (31, 31),
            0,
        )[..., None]
        sky_shade = 1.0 - sky_darken * far_mask * (0.65 + 0.35 * cloud_noise)
        out = out * sky_shade * ground_dim

    if tgt_w == "foggy":
        trans = np.exp(-2.1 * (1.0 - depth_f))[..., None]
        air = 0.25 if tgt_t == "night" else 0.85
        out = out * trans + air * (1.0 - trans)
    elif tgt_w == "rainy":
        rain_cfg = {
            "light": (0.989, 0.14, 0.16, 11, 0.0),
            "medium": (0.976, 0.22, 0.24, 15, 0.35),
            "heavy": (0.956, 0.32, 0.34, 21, 0.85),
        }.get(rain_density, (0.976, 0.22, 0.24, 15, 0.35))
        thresh, road_dark, streak_alpha, blur_len, mist_beta = rain_cfg
        if mist_beta > 0.0:
            trans = np.exp(-mist_beta * (1.0 - depth_f))[..., None]
            air = 0.18 if tgt_t == "night" else 0.72
            out = out * trans + air * (1.0 - trans)
        y_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        road_factor = 1.0 - road_dark * np.clip((y_grad - 0.5) * 2.0, 0.0, 1.0)
        out = out * road_factor * np.array([0.92, 0.96, 1.06], dtype=np.float32)
        noise = (rng.random((h, w)) > thresh).astype(np.float32)
        streaks = cv2.filter2D(noise, -1, _motion_blur_kernel(blur_len, 78.0))
        streaks_norm = (streaks / max(float(streaks.max()), 1e-4)).astype(np.float32)
        out = np.clip(out + streaks_norm[..., None] * streak_alpha, 0.0, 1.0)
    elif tgt_w == "snowy":
        snow_cfg = {
            "light": (0.990, 0.22, 0.0),
            "medium": (0.976, 0.34, 0.30),
            "heavy": (0.954, 0.48, 1.05),
        }.get(snow_density, (0.976, 0.34, 0.30))
        thresh, flake_alpha, mist_beta = snow_cfg
        if mist_beta > 0.0:
            trans = np.exp(-mist_beta * (1.0 - depth_f))[..., None]
            air = 0.28 if tgt_t == "night" else 0.84
            out = out * trans + air * (1.0 - trans)
        out = out * np.array([0.94, 0.97, 1.07], dtype=np.float32)
        far_flakes = (rng.random((h // 2, w // 2)) > thresh).astype(np.float32)
        far_full = cv2.resize(far_flakes, (w, h), interpolation=cv2.INTER_LINEAR)
        near_thresh = min(0.996, thresh + 0.014)
        near_flakes = (rng.random((h // 5, w // 5)) > near_thresh).astype(np.float32)
        near_full = cv2.GaussianBlur(
            cv2.resize(near_flakes, (w, h), interpolation=cv2.INTER_NEAREST), (5, 5), 0
        )
        combined = np.clip(far_full * 0.65 + near_full * 0.85, 0.0, 1.0)
        out = np.clip(out + combined[..., None] * flake_alpha, 0.0, 1.0)

    return Image.fromarray(np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8), mode="RGB")


MODEL_PRESETS = {
    "realistic_sd15": {
        "base": "SG161222/Realistic_Vision_V5.1_noVAE",
        "vae": "stabilityai/sd-vae-ft-mse",
        "depth_cn": "lllyasviel/control_v11f1p_sd15_depth",
        "canny_cn": "lllyasviel/control_v11p_sd15_canny",
    },
    "sd15": {
        "base": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "depth_cn": "lllyasviel/control_v11f1p_sd15_depth",
        "canny_cn": "lllyasviel/control_v11p_sd15_canny",
    },
    "sdxl": {
        "base": "stabilityai/stable-diffusion-xl-base-1.0",
        "depth_cn": "diffusers/controlnet-depth-sdxl-1.0",
        "canny_cn": "diffusers/controlnet-canny-sdxl-1.0",
    },
}


def load_controlnet_pipeline(arch: str = "sd15"):
    preset = MODEL_PRESETS[arch]
    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32

    print(f"Đang tải ControlNet Depth + Canny và mô hình {preset['base']} ({dtype})...")
    depth_cn = ControlNetModel.from_pretrained(preset["depth_cn"], torch_dtype=dtype)
    canny_cn = ControlNetModel.from_pretrained(preset["canny_cn"], torch_dtype=dtype)
    multi_cn = MultiControlNetModel([depth_cn, canny_cn])

    if arch == "sdxl":
        pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            preset["base"], controlnet=multi_cn, torch_dtype=dtype
        )
    else:
        extra_kwargs = {}
        if "vae" in preset:
            from diffusers import AutoencoderKL
            extra_kwargs["vae"] = AutoencoderKL.from_pretrained(preset["vae"], torch_dtype=dtype)
        pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            preset["base"],
            controlnet=multi_cn,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
            **extra_kwargs,
        )

    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    if use_cuda:
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("Đã bật xformers memory-efficient attention.")
        except Exception:
            print("Dùng PyTorch SDPA mặc định (không cần xformers).")
        pipe.enable_model_cpu_offload()
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
    else:
        pipe.to("cpu")

    return pipe


def resolve_controlnet_params(
    source_time: str,
    target_time: str,
    box_lock_strictness: float,
    strength_override: float,
) -> tuple[float, float, float, float]:
    """Tính toán động (strength, depth_scale, canny_scale, control_guidance_end)
    để vừa chuyển đổi ánh sáng triệt để (kể cả đêm -> ngày) vừa khóa chặt BBox & bối cảnh."""
    lock = float(np.clip(box_lock_strictness, 0.0, 1.0))
    depth_scale = round(0.50 + 0.30 * lock, 3)       # 0.50 -> 0.80
    canny_scale = round(0.35 + 0.35 * lock, 3)       # 0.35 -> 0.70
    guidance_end = round(0.85 + 0.13 * lock, 3)      # 0.85 -> 0.98

    if strength_override and strength_override > 0.0:
        strength = float(strength_override)
    else:
        src = source_time.strip().lower()
        tgt = target_time.strip().lower()
        if src == "night" and tgt in ("daytime", "dawn/dusk"):
            # Đêm -> ngày cần đủ strength để thay đổi chiếu sáng, nhưng giảm nhẹ khi lock cao
            base_s = 0.68
        elif src in ("daytime", "dawn/dusk") and tgt == "night":
            base_s = 0.74
        else:
            base_s = 0.66
        strength = round(max(0.45, base_s - 0.12 * (lock - 0.5)), 3)

    return strength, depth_scale, canny_scale, guidance_end


def sanitize_token(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip().lower()).strip("_") or "unknown"


def compute_edge_consistency_f1(
    source_image: Image.Image,
    augmented_image: Image.Image,
    labels: list[dict[str, Any]] | None = None,
    canny_low: int = 100,
    canny_high: int = 200,
    tolerance_px: int = 2,
) -> float:
    src_rgb = np.asarray(source_image.convert("RGB"), dtype=np.uint8)
    aug_rgb = np.asarray(
        augmented_image.convert("RGB").resize(source_image.size, Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    src_gray = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2GRAY)
    if float(src_gray.mean()) < 75.0:
        src_gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(src_gray)
    aug_gray = cv2.cvtColor(aug_rgb, cv2.COLOR_RGB2GRAY)

    src_edges = cv2.Canny(src_gray, canny_low, canny_high) > 0
    aug_edges = cv2.Canny(aug_gray, canny_low, canny_high) > 0

    h, w = src_edges.shape
    mask = np.zeros((h, w), dtype=bool)
    has_box = False
    for lbl in labels or []:
        box = lbl.get("box2d") if isinstance(lbl, dict) else None
        if not isinstance(box, dict):
            continue
        x1 = max(0, min(w, int(round(float(box["x1"])))))
        y1 = max(0, min(h, int(round(float(box["y1"])))))
        x2 = max(0, min(w, int(round(float(box["x2"])))))
        y2 = max(0, min(h, int(round(float(box["y2"])))))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True
            has_box = True
    if not has_box:
        mask[:, :] = True

    src_roi, aug_roi = src_edges & mask, aug_edges & mask
    src_cnt, aug_cnt = int(src_roi.sum()), int(aug_roi.sum())
    if src_cnt == 0 and aug_cnt == 0:
        return 1.0
    if src_cnt == 0 or aug_cnt == 0:
        return 0.0

    ksize = max(1, 2 * tolerance_px + 1)
    kernel = np.ones((ksize, ksize), dtype=np.uint8)
    src_dil = cv2.dilate(src_roi.astype(np.uint8), kernel) > 0
    aug_dil = cv2.dilate(aug_roi.astype(np.uint8), kernel) > 0
    rec = float((src_roi & aug_dil).sum()) / src_cnt
    prec = float((aug_roi & src_dil).sum()) / aug_cnt
    return 0.0 if (rec + prec) == 0.0 else round(2.0 * prec * rec / (prec + rec), 4)


# ---------------------------------------------------------------------------
# Module API (same shape as A and C): cached models + generate(img, ...) -> (img, meta)
# ---------------------------------------------------------------------------
_scene_classifier = None
_depth_estimator = None
_pipe = None


def load_models(arch: str = ARCH, depth_backend: str = DEPTH_BACKEND):
    global _scene_classifier, _depth_estimator, _pipe
    if _scene_classifier is None:
        _scene_classifier = RoadSceneClassifier()
    if _depth_estimator is None:
        _depth_estimator = DepthEstimator(backend=depth_backend)
    if _pipe is None:
        _pipe = load_controlnet_pipeline(arch)
    return _scene_classifier, _depth_estimator, _pipe


def free_models():
    global _scene_classifier, _depth_estimator, _pipe
    _scene_classifier = _depth_estimator = _pipe = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate(
    img: Image.Image,
    source_attributes: dict[str, Any],
    target_time: str,
    target_weather: str,
    labels: list[dict[str, Any]] | None = None,
    *,
    rain_density: str = "medium",
    cloud_density: str = "medium",
    snow_density: str = "medium",
    sun_level: str = "bright",
    box_lock_strictness: float = 0.85,
    strength_override: float = 0.0,
    seed: int | None = SEED,
    relight_prior: bool = ENABLE_RELIGHT_PRIOR,
):
    """One image through the notebook's loop body.

    source_attributes: BDD attributes {"timeofday", "weather", "scene"} of the source image.
    target_time: one of TIME_OPTIONS; target_weather: one of WEATHER_OPTIONS.
    labels: BDD labels with box2d in source-image pixels (used for box-aware Canny and glare masking).
    Returns (PIL image at the source size, meta dict).
    """
    classifier, depth_estimator, pipe = load_models()
    orig_img = img.convert("RGB")
    orig_size = orig_img.size
    labels = labels or []

    road_ctx = classifier.classify(orig_img)
    prompt_info = generate_prompts(
        source_attributes, target_time, target_weather,
        rain_density=rain_density, cloud_density=cloud_density, snow_density=snow_density,
        sun_level=sun_level, scene_context=road_ctx,
    )
    strength, depth_scale, canny_scale, guidance_end = resolve_controlnet_params(
        prompt_info["source_time"], prompt_info["target_time"],
        box_lock_strictness=box_lock_strictness, strength_override=strength_override,
    )

    infer_size = (round_to_multiple_of_8(INFER_WIDTH), round_to_multiple_of_8(INFER_HEIGHT))
    resized_in = orig_img if orig_size == infer_size else orig_img.resize(infer_size, Image.Resampling.LANCZOS)
    depth_map = depth_estimator.estimate(resized_in, target_size=infer_size)
    night_to_day = (prompt_info["source_time"] == "night"
                    and prompt_info["target_time"] in ("daytime", "dawn/dusk"))
    sky_glare_mask = (
        build_sky_glare_mask(np.asarray(resized_in, dtype=np.uint8), depth_map, labels=labels, orig_size=orig_size)
        if night_to_day else None
    )
    canny_map = extract_box_aware_canny_map(
        resized_in, target_size=infer_size, labels=labels, orig_size=orig_size,
        low_threshold=CANNY_LOW, high_threshold=CANNY_HIGH,
        box_lock_strictness=box_lock_strictness, suppress_mask=sky_glare_mask,
    )
    # As in the notebook loop: sun_level/sun_x are not passed to the prior (defaults used).
    init_img = (
        apply_weather_time_prior(
            resized_in, depth_map, prompt_info["source_time"], prompt_info["target_time"],
            prompt_info["target_weather"], rain_density=rain_density, cloud_density=cloud_density,
            snow_density=snow_density, seed=seed,
        )
        if relight_prior else resized_in
    )
    generator = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
    out_img = pipe(
        prompt=prompt_info["positive_prompt"],
        negative_prompt=prompt_info["negative_prompt"],
        image=init_img,
        control_image=[depth_map, canny_map],
        width=infer_size[0],
        height=infer_size[1],
        strength=strength,
        guidance_scale=GUIDANCE_SCALE,
        num_inference_steps=NUM_INFERENCE_STEPS,
        controlnet_conditioning_scale=[depth_scale, canny_scale],
        control_guidance_end=guidance_end,
        generator=generator,
    ).images[0].convert("RGB")
    if out_img.size != orig_size:
        out_img = out_img.resize(orig_size, Image.Resampling.LANCZOS)

    meta = {
        "implementation": "B",
        "classified_scene": prompt_info["scene"],
        "source_time": prompt_info["source_time"],
        "source_weather": prompt_info["source_weather"],
        "target_time": prompt_info["target_time"],
        "target_weather": prompt_info["target_weather"],
        "prompt": prompt_info["positive_prompt"],
        "negative_prompt": prompt_info["negative_prompt"],
        "strength": strength,
        "depth_scale": depth_scale,
        "canny_scale": canny_scale,
        "control_guidance_end": guidance_end,
        "work_resolution": f"{infer_size[0]}x{infer_size[1]}",
        "seed": seed,
    }
    return out_img, meta
