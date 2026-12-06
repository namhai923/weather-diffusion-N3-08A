"""HTTP API around weather_gen (the weather generator).

Endpoints
    GET  /api/health    -> {"status": "ok", "gpu": bool}
    POST /api/generate  -> multipart form: image file + Weather fields + source_timeofday
                           + use_diffusion + boxes (optional JSON [[x1, y1, x2, y2], ...]
                           in source pixels; pinned during diffusion so labels stay valid)
                           returns {"image": base64 JPEG, "meta": {...}}

Run locally:
    uvicorn app.main:app --reload --port 8000      (from the backend/ folder)
"""

import base64
import io
import os
import threading
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, PrivateAttr, TypeAdapter, ValidationError, model_validator

import weather_gen as wg

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",") if o.strip()
]

app = FastAPI(title="Weather Diffusion API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class WeatherParams(BaseModel):
    """Same names and ranges as CARLA WeatherParameters (see weather_gen.weather), plus snow."""

    cloudiness: float = Field(0, ge=0, le=100)
    precipitation: float = Field(0, ge=0, le=100)
    fog_density: float = Field(0, ge=0, le=100)
    wetness: float = Field(0, ge=0, le=100)
    snow: float = Field(0, ge=0, le=100)
    sun_altitude_angle: float = Field(45, ge=-90, le=90)
    sun_azimuth_angle: float = Field(0, ge=0, le=360)
    seed: int = Field(42, ge=0)
    # Time of day of the uploaded photo. "auto" guesses it from brightness (less reliable).
    source_timeofday: wg.TimeOfDay | Literal["auto"] = "daytime"


Box = Annotated[list[float], Field(min_length=4, max_length=4)]  # x1, y1, x2, y2 in source pixels
_BOXES = TypeAdapter(list[Box])


class GenerateForm(WeatherParams):
    use_diffusion: bool = False
    # Ground-truth boxes to protect, as a JSON string (a multipart form field is text):
    # "[[x1, y1, x2, y2], ...]". Pinned during diffusion; lamp removal, the sky mask, the
    # rain prior and the winter snow cover skip them. Dusk and night relighting still change them.
    boxes: str | None = None
    _protected_boxes: list[tuple[float, ...]] = PrivateAttr(default_factory=list)

    @model_validator(mode="after")
    def _parse_boxes(self) -> "GenerateForm":
        # parsed once here; a bad value becomes a 422
        if self.boxes:
            try:
                parsed = _BOXES.validate_json(self.boxes)
            except ValidationError as e:
                msg = e.errors(include_url=False)[0]["msg"]
                raise ValueError(f"boxes must be JSON [[x1, y1, x2, y2], ...]: {msg}") from e
            # same check and wording as parseBoxes in frontend/src/api.ts (fast UI feedback);
            # this one is the authority
            bad = [b for b in parsed if b[2] <= b[0] or b[3] <= b[1]]
            if bad:
                raise ValueError(f"box {list(bad[0])} needs x2 > x1 and y2 > y1")
            self._protected_boxes = [tuple(b) for b in parsed]
        return self

    @property
    def protected_boxes(self) -> list[tuple[float, ...]]:
        return self._protected_boxes

    def weather(self) -> wg.Weather:
        fields = self.model_dump(exclude={"use_diffusion", "boxes"})
        if fields["source_timeofday"] == "auto":
            fields["source_timeofday"] = None
        return wg.Weather(**fields)


# One generation at a time. All requests share one Models bundle: two runs at once would share
# its diffusion scheduler state (wrong images) and could load the models twice (OOM).
_generate_lock = threading.Lock()


def get_models() -> wg.Models:
    """The model bundle generations run on (tests override it with wg.Models.offline())."""
    return wg.shared_models()


@app.get("/api/health")
def health():
    # CUDA or Apple MPS: both run diffusion in weather_gen
    return {"status": "ok", "gpu": wg.detect_device() != "cpu"}


@app.post("/api/generate")
def generate(
    form: Annotated[GenerateForm, Form()],
    models: Annotated[wg.Models, Depends(get_models)],
    image: UploadFile = File(...),
):
    # A plain def: FastAPI runs it in a worker thread, so a slow generation does not block
    # the event loop (health checks keep answering). _generate_lock queues the generations.
    data = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"image larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(400, "file is not a readable image") from e

    outside = [
        b
        for b in form.protected_boxes
        if b[2] <= 0 or b[3] <= 0 or b[0] >= img.width or b[1] >= img.height
    ]
    if outside:
        raise HTTPException(
            422, f"box {list(outside[0])} is outside the {img.width}x{img.height} image"
        )

    if form.use_diffusion and wg.detect_device() == "cpu":
        raise HTTPException(
            503,
            "diffusion needs a GPU; retry with use_diffusion=false for the physics-only preview",
        )

    with _generate_lock:
        out, meta = wg.generate(
            img,
            form.weather(),
            use_diffusion=form.use_diffusion,
            protected_boxes=form.protected_boxes,
            models=models,
        )
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=92)
    return {"image": base64.b64encode(buf.getvalue()).decode("ascii"), "meta": meta}
