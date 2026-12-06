"""Local HTML application for generating and reviewing one weather edit at a time."""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated, Literal
from uuid import UUID, uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

from .comfy import ComfyClient, ComfyError, ComfyModels
from .comfy_mvp import (
    ComfyWeather,
    WeatherEdit,
    match_labels,
    read_image,
    source_attributes,
    write_json,
)
from .config import VALID_TIMEOFDAYS, VALID_WEATHERS

app = FastAPI(title="BDD100K Weather Studio")
ROOT = Path(os.getenv("BDD_WEB_OUTPUT", "output/comfy_web")).resolve()
STATIC = Path(__file__).parent / "web_ui"
engine_lock = Lock()
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def engine() -> ComfyWeather:
    return ComfyWeather.from_env()


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/studio.js", include_in_schema=False)
def javascript() -> FileResponse:
    return FileResponse(STATIC / "studio.js", media_type="text/javascript")


@app.get("/api/health")
def health() -> dict[str, str | bool]:
    client = ComfyClient(os.getenv("COMFY_URL", "http://127.0.0.1:8188"))
    try:
        client.check(ComfyModels.from_env())
    except ComfyError as exc:
        return {"ready": False, "message": str(exc)}
    finally:
        client.session.close()
    return {"ready": True, "message": "ComfyUI và model đã sẵn sàng"}


def job_folder(job_id: UUID) -> Path:
    folder = ROOT / job_id.hex
    if not (folder / "manifest.json").is_file():
        raise HTTPException(404, "Không tìm thấy kết quả chuyển ảnh.")
    return folder


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/jobs/{job_id}")
def get_job(job_id: UUID) -> dict:
    folder = job_folder(job_id)
    manifest = read_json(folder / "manifest.json")
    annotations = folder / "labels_candidate.json"
    review = folder / "review.json"
    return {
        "id": job_id.hex,
        "manifest": manifest,
        "annotation": read_json(annotations)[0] if annotations.exists() else None,
        "review": read_json(review)["status"] if review.exists() else "pending",
    }


@app.post("/api/jobs", status_code=201)
def convert(
    image: Annotated[UploadFile, File()],
    labels: Annotated[UploadFile | None, File()] = None,
    weather: Annotated[str, Form()] = "rainy",
    timeofday: Annotated[str, Form()] = "",
    source_time: Annotated[str, Form()] = "",
    source_weather: Annotated[str, Form()] = "",
    density: Annotated[str, Form()] = "medium",
    seed: Annotated[int, Form()] = 42,
    strength: Annotated[float | None, Form()] = None,
    max_side: Annotated[int, Form()] = 1024,
) -> dict:
    if not engine_lock.acquire(blocking=False):
        raise HTTPException(409, "Đang xử lý một ảnh. Hãy chờ tác vụ đó hoàn tất.")
    try:
        image_limit = 20 * 1024 * 1024
        label_limit = 128 * 1024 * 1024
        content = image.file.read(image_limit + 1)
        if len(content) > image_limit:
            raise HTTPException(413, "Ảnh vượt quá 20 MB.")
        filename = PurePosixPath((image.filename or "").replace("\\", "/")).name
        if not filename:
            raise ValueError("Thiếu tên tệp ảnh.")
        source = read_image(content)
        record = None
        if labels is not None:
            json_content = labels.file.read(label_limit + 1)
            if len(json_content) > label_limit:
                raise HTTPException(413, "JSON vượt 128 MB. Dùng notebook để xử lý tệp nhãn lớn.")
            record = match_labels(json_content, filename)
        attrs = source_attributes(record or {})
        for key, override, choices in (
            ("timeofday", source_time, VALID_TIMEOFDAYS),
            ("weather", source_weather, VALID_WEATHERS),
        ):
            if override and attrs[key] == "undefined":
                if override not in choices:
                    raise ValueError(f"Điều kiện nguồn {key} không hợp lệ.")
                attrs[key] = override
        edit = WeatherEdit(weather or None, timeofday or None, density, seed, strength, max_side)
        candidate = engine().convert(source, filename, edit, record, attrs)

        job_id = uuid4()
        ROOT.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="stage-", dir=ROOT) as temporary:
            staged = Path(temporary) / "result"
            candidate.write(staged)
            source.save(staged / "source.png")
            staged.rename(ROOT / job_id.hex)
        return get_job(job_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ComfyError as exc:
        raise HTTPException(502, str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Weather conversion failed")
        raise HTTPException(500, f"Lỗi chuyển ảnh: {exc}") from exc
    finally:
        engine_lock.release()


@app.post("/api/jobs/{job_id}/review")
def review(
    job_id: UUID, status: Annotated[Literal["approved", "rejected", "pending"], Form()]
) -> dict:
    folder = job_folder(job_id)
    if not (folder / "labels_candidate.json").is_file():
        raise HTTPException(409, "Ảnh này chưa có nhãn BDD100K.")
    write_json(folder / "review.json", {"status": status})
    return {"status": status}


@app.get("/api/jobs/{job_id}/files/{kind}")
def file(
    job_id: UUID, kind: Literal["original", "image", "manifest", "workflow", "dataset"]
) -> Response:
    folder = job_folder(job_id)
    manifest = read_json(folder / "manifest.json")
    name = manifest["output_name"]
    if kind == "original":
        return FileResponse(folder / "source.png")
    if kind == "image":
        return FileResponse(folder / name)
    if kind in ("manifest", "workflow"):
        filename = "workflow_api.json" if kind == "workflow" else "manifest.json"
        return FileResponse(folder / filename, filename=filename)

    if get_job(job_id)["review"] != "approved":
        raise HTTPException(409, "Duyệt ảnh và nhãn trước khi tải bộ dữ liệu.")
    stream = BytesIO()
    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(folder / name, f"images/{name}")
        archive.write(folder / "labels_candidate.json", "labels_augmented.json")
        archive.write(folder / "manifest.json", "manifest.json")
        archive.write(folder / "workflow_api.json", "workflow_api.json")
    return Response(
        stream.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{Path(name).stem}.zip"',
        },
    )
