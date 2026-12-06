"""ComfyUI API transport and the D+ img2img graph."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from io import BytesIO
from typing import Any
from uuid import uuid4

import requests
from PIL import Image

WORKFLOW_VERSION = "d-plus-2"
OUTPUT_NODE = "19"


class ComfyError(RuntimeError):
    pass


@dataclass(frozen=True)
class ComfyModels:
    checkpoint: str = "v1-5-pruned-emaonly.safetensors"
    canny: str = "control_v11p_sd15_canny.pth"
    depth: str = "control_v11f1p_sd15_depth.pth"
    tile: str | None = "control_v11f1e_sd15_tile.pth"

    @classmethod
    def from_env(cls) -> ComfyModels:
        defaults = cls()
        return cls(
            checkpoint=os.getenv("COMFY_CHECKPOINT", defaults.checkpoint),
            canny=os.getenv("COMFY_CANNY", defaults.canny),
            depth=os.getenv("COMFY_DEPTH", defaults.depth),
            tile=os.getenv("COMFY_TILE", defaults.tile or "") or None,
        )


def build_workflow(
    models: ComfyModels,
    inputs: dict[str, str],
    positive: str,
    negative: str,
    *,
    seed: int,
    denoise: float,
    steps: int,
    prefix: str,
    lock_boxes: bool,
) -> dict[str, Any]:
    """Build an API prompt using only ComfyUI's built-in nodes."""
    graph: dict[str, Any] = {}

    def add(node_id: str, kind: str, **kwargs: Any) -> None:
        graph[node_id] = {"class_type": kind, "inputs": kwargs}

    add("1", "CheckpointLoaderSimple", ckpt_name=models.checkpoint)
    add("2", "LoadImage", image=inputs["prior"])
    add("3", "VAEEncode", pixels=["2", 0], vae=["1", 2])
    add("4", "CLIPTextEncode", text=positive, clip=["1", 1])
    add("5", "CLIPTextEncode", text=negative, clip=["1", 1])
    conditioning = (["4", 0], ["5", 0])
    controls = [(6, "depth", models.depth, 0.7, 0.95), (9, "canny", models.canny, 0.55, 0.85)]
    if models.tile:
        controls.append((12, "tile", models.tile, 0.25, 1.0))
    for first, key, model, strength, end in controls:
        image_id, model_id, apply_id = (str(first + offset) for offset in range(3))
        add(image_id, "LoadImage", image=inputs[key])
        add(model_id, "ControlNetLoader", control_net_name=model)
        add(
            apply_id,
            "ControlNetApplyAdvanced",
            positive=conditioning[0],
            negative=conditioning[1],
            image=[image_id, 0],
            control_net=[model_id, 0],
            vae=["1", 2],
            strength=strength,
            start_percent=0.0,
            end_percent=end,
        )
        conditioning = ([apply_id, 0], [apply_id, 1])

    model_id, latent_id = "1", "3"
    if lock_boxes:
        add("15", "LoadImageMask", image=inputs["mask"], channel="red")
        add("16", "SetLatentNoiseMask", samples=["3", 0], mask=["15", 0])
        add("17", "DifferentialDiffusion", model=["1", 0])
        model_id, latent_id = "17", "16"
    add(
        "18",
        "KSampler",
        model=[model_id, 0],
        latent_image=[latent_id, 0],
        positive=conditioning[0],
        negative=conditioning[1],
        seed=seed,
        denoise=denoise,
        steps=steps,
        cfg=6.5,
        sampler_name="dpmpp_2m",
        scheduler="karras",
    )
    add("20", "VAEDecode", samples=["18", 0], vae=["1", 2])
    add(OUTPUT_NODE, "SaveImage", images=["20", 0], filename_prefix=prefix)
    return graph


class ComfyClient:
    def __init__(self, url: str, timeout: float = 900) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def _request(self, method: str, path: str, *, wait: float = 30, **kwargs: Any) -> Any:
        try:
            with self.session.request(method, self.url + path, timeout=wait, **kwargs) as result:
                result.raise_for_status()
                return result.content if path == "/view" else result.json()
        except requests.HTTPError as exc:
            response = exc.response
            detail = response.text[:1400] if response is not None else str(exc)
            raise ComfyError(f"ComfyUI {path}: {detail}") from exc
        except (requests.RequestException, ValueError) as exc:
            raise ComfyError(f"Không kết nối được ComfyUI tại {self.url}{path}: {exc}") from exc

    def check(self, models: ComfyModels, lock_boxes: bool = True) -> None:
        names = {name: "input.png" for name in ("prior", "canny", "depth", "tile", "mask")}
        graph = build_workflow(
            models,
            names,
            "",
            "",
            seed=0,
            denoise=0.5,
            steps=24,
            prefix="bdd",
            lock_boxes=lock_boxes,
        )
        info = self._request("GET", "/object_info", wait=10)
        missing = sorted({node["class_type"] for node in graph.values()} - info.keys())
        if missing:
            raise ComfyError(f"ComfyUI thiếu node: {', '.join(missing)}")
        for kind, field, selected in (
            ("CheckpointLoaderSimple", "ckpt_name", [models.checkpoint]),
            ("ControlNetLoader", "control_net_name", [models.depth, models.canny, models.tile]),
        ):
            choices = info[kind]["input"]["required"][field]
            available = choices[1].get("options", []) if choices[0] == "COMBO" else choices[0]
            absent = [name for name in selected if name and name not in available]
            if absent:
                raise ComfyError(f"ComfyUI chưa có model: {', '.join(absent)}")

    def upload(self, image: Image.Image, kind: str, job_id: str) -> str:
        image_data = BytesIO()
        image.save(image_data, format="PNG")
        payload = self._request(
            "POST",
            "/upload/image",
            files={"image": (f"{kind}.png", image_data.getvalue(), "image/png")},
            data={"subfolder": f"bdd-weather/{job_id}", "type": "input"},
        )
        return "/".join(part for part in (payload.get("subfolder"), payload["name"]) if part)

    def run(self, graph: dict[str, Any]) -> tuple[Image.Image, str]:
        payload = self._request("POST", "/prompt", json={"prompt": graph, "client_id": uuid4().hex})
        prompt_id = payload.get("prompt_id")
        if not prompt_id:
            raise ComfyError(f"ComfyUI không nhận workflow: {json.dumps(payload)[:1400]}")
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            history = self._request("GET", f"/history/{prompt_id}", wait=10).get(prompt_id)
            if history is not None:
                status = history.get("status", {})
                if status.get("status_str") == "error":
                    message = next(
                        (
                            entry[1].get("exception_message", entry[0])
                            for entry in reversed(status.get("messages", []))
                            if entry[0] in {"execution_error", "execution_interrupted"}
                        ),
                        "lỗi suy luận",
                    )
                    raise ComfyError(f"ComfyUI job {prompt_id}: {message}")
                images = history.get("outputs", {}).get(OUTPUT_NODE, {}).get("images", [])
                if images:
                    content = self._request("GET", "/view", params=images[0])
                    with Image.open(BytesIO(content)) as image:
                        return image.convert("RGB"), prompt_id
                raise ComfyError(f"ComfyUI job {prompt_id} đã kết thúc nhưng thiếu ảnh đầu ra.")
            time.sleep(0.8)
        raise ComfyError(
            f"Hết thời gian chờ ComfyUI job {prompt_id}. Kiểm tra queue trong ComfyUI."
        )
