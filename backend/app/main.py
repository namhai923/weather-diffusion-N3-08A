"""HTTP API around weather_gen.

Endpoints
    GET  /api/health    -> {"status": "ok", "gpu": bool}
    POST /api/generate  -> multipart form: image file + Weather fields + use_diffusion
                           returns {"image": base64 JPEG, "meta": {...}}

Run locally:
    uvicorn app.main:app --reload --port 8000      (from the backend/ folder)
"""

import base64
import io
import os

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, ValidationError

import weather_gen as wg

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",") if o.strip()
]

app = FastAPI(title="Weather Diffusion API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class WeatherParams(BaseModel):
    """Same names and ranges as CARLA WeatherParameters (see weather_gen.py)."""

    cloudiness: float = Field(0, ge=0, le=100)
    precipitation: float = Field(0, ge=0, le=100)
    fog_density: float = Field(0, ge=0, le=100)
    wetness: float = Field(0, ge=0, le=100)
    sun_altitude_angle: float = Field(45, ge=-90, le=90)
    sun_azimuth_angle: float = Field(0, ge=0, le=360)
    seed: int = Field(42, ge=0)


def gpu_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


@app.get("/api/health")
def health():
    return {"status": "ok", "gpu": gpu_available()}


@app.post("/api/generate")
async def generate(
    image: UploadFile = File(...),
    cloudiness: float = Form(0),
    precipitation: float = Form(0),
    fog_density: float = Form(0),
    wetness: float = Form(0),
    sun_altitude_angle: float = Form(45),
    sun_azimuth_angle: float = Form(0),
    seed: int = Form(42),
    use_diffusion: bool = Form(False),
):
    try:
        params = WeatherParams(
            cloudiness=cloudiness,
            precipitation=precipitation,
            fog_density=fog_density,
            wetness=wetness,
            sun_altitude_angle=sun_altitude_angle,
            sun_azimuth_angle=sun_azimuth_angle,
            seed=seed,
        )
    except ValidationError as e:
        raise HTTPException(422, e.errors(include_url=False)) from e

    data = await image.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"image larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(400, "file is not a readable image") from e

    if use_diffusion and not gpu_available():
        raise HTTPException(
            503,
            "diffusion needs a GPU; retry with use_diffusion=false for the physics-only preview",
        )

    out, meta = wg.generate(img, wg.Weather(**params.model_dump()), use_diffusion=use_diffusion)
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=92)
    return {"image": base64.b64encode(buf.getvalue()).decode("ascii"), "meta": meta}
