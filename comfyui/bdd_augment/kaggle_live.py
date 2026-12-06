"""Browser controls for running the BDD100K weather pipeline on the Kaggle GPU."""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import gradio as gr

from .comfy_batch import run_batch
from .comfy_mvp import ComfyWeather, WeatherEdit, read_image, write_json
from .config import VALID_DENSITIES, VALID_TIMEOFDAYS, VALID_WEATHERS
from .data_loader import load_bdd_samples
from .kaggle_demo import demo_from_runs
from .notebook_b_rain import NotebookBRain

WEATHER_NAMES = {
    "clear": "Trời quang",
    "rainy": "Mưa",
    "snowy": "Tuyết",
    "foggy": "Sương mù",
    "overcast": "U ám",
    "partly cloudy": "Mây rải rác",
}
TIME_NAMES = {"daytime": "Ban ngày", "night": "Ban đêm", "dawn/dusk": "Chạng vạng"}
DEMO_FRAME_NAMES = ("b1c66a42-6f7d68ca.jpg", "b1cebfb7-284f5117.jpg", "b1c81faa-3df17267.jpg")


def build_live_demo(
    input_dir: Path,
    labels_path: Path,
    output_root: Path,
    *,
    make_rain: Callable[[], NotebookBRain],
    make_comfy: Callable[[], ComfyWeather],
    seed: int = 42,
    notebook_url: str = "",
) -> gr.Blocks:
    """Build the interactive app. GPU models load when a conversion needs them."""
    named, _ = load_bdd_samples(
        input_dir, labels_path, names=set(DEMO_FRAME_NAMES), require_labels=True
    )
    preview, _ = load_bdd_samples(input_dir, labels_path, limit=24, require_labels=True)
    root = input_dir.resolve()
    available = {
        sample.name: sample
        for sample in [*named, *preview]
        if sample.image_path.resolve().is_relative_to(root)
        and sample.source_attributes["weather"] in VALID_WEATHERS
        and sample.source_attributes["timeofday"] in VALID_TIMEOFDAYS
    }
    names = list(
        dict.fromkeys(name for name in (*DEMO_FRAME_NAMES, *available) if name in available)
    )
    if not names:
        raise ValueError("Không tìm thấy ảnh BDD100K có nhãn ở đường dẫn Kaggle Input.")
    output_root.mkdir(parents=True, exist_ok=True)
    get_rain = lru_cache(maxsize=1)(make_rain)
    get_comfy = lru_cache(maxsize=1)(make_comfy)

    def pick_source(name: str):
        if name not in available:
            raise gr.Error("Hãy chọn một ảnh nguồn trong danh sách.")
        sample = available[name]
        source = sample.source_attributes
        description = (
            f"{name} · {WEATHER_NAMES[source['weather']]} · "
            f"{TIME_NAMES[source['timeofday']]} · {len(sample.labels)} nhãn"
        )
        return read_image(sample.image_path.read_bytes()), None, description, None

    def convert(name: str, weather: str, timeofday: str, density: str, rain_mode: str):
        if name not in available:
            raise gr.Error("Hãy chọn một ảnh nguồn trong danh sách.")
        if weather not in VALID_WEATHERS or timeofday not in ("", *VALID_TIMEOFDAYS):
            raise gr.Error("Thời tiết hoặc thời điểm đích không hợp lệ.")
        if density not in VALID_DENSITIES or rain_mode not in {"notebook_b", "comfy"}:
            raise gr.Error("Mức độ hoặc pipeline mưa không hợp lệ.")
        sample = available[name]
        source = sample.source_attributes
        target_time = timeofday or source["timeofday"]
        if (weather, target_time) == (source["weather"], source["timeofday"]):
            raise gr.Error("Ảnh nguồn đã có điều kiện này. Hãy chọn thời tiết hoặc thời điểm khác.")
        use_b = weather == "rainy" and rain_mode == "notebook_b"
        edit = WeatherEdit(weather, target_time, density, seed, steps=30 if use_b else 24)
        engine = get_rain() if use_b else get_comfy()
        folder = output_root / f"live_{uuid4().hex}"
        folder.mkdir()
        selected_labels = folder / "source_labels.json"
        write_json(selected_labels, [sample.raw_record])
        run_folder = folder / "conversion"
        report = run_batch(input_dir, selected_labels, run_folder, edit, engine=engine)
        if report["failures"]:
            raise gr.Error(report["failures"][0]["error"])
        [item] = json.loads((run_folder / "batch_index.json").read_text(encoding="utf-8"))["items"]
        candidate = run_folder / item["folder"]
        demo = demo_from_runs(
            (run_folder,), folder / "weather_demo.html", notebook_url=notebook_url
        )
        if demo is None:
            raise gr.Error("Kaggle chưa tạo được ảnh kết quả.")
        image_path = candidate / item["output_name"]
        labels_path = candidate / "labels_candidate.json"
        [annotation] = json.loads(labels_path.read_text(encoding="utf-8"))
        status = (
            f"{sample.name} → {WEATHER_NAMES[weather]} · {TIME_NAMES[target_time]} · "
            f"{item['elapsed_seconds']:.2f} giây · "
            f"{len(annotation['labels'])} nhãn JSON · Chờ duyệt"
        )
        return (
            read_image(sample.image_path.read_bytes()),
            read_image(image_path.read_bytes()),
            status,
            [str(image_path), str(labels_path), str(demo)],
        )

    choices = [
        (f"{name} · {TIME_NAMES[available[name].source_attributes['timeofday']]}", name)
        for name in names
    ]
    original, _, initial_status, _ = pick_source(names[0])
    with gr.Blocks(title="Sinh ảnh thời tiết BDD100K", analytics_enabled=False) as app:
        gr.Markdown("# Sinh ảnh thời tiết BDD100K\nChọn ảnh và điều kiện đích để chạy GPU Kaggle.")
        with gr.Row():
            source_picker = gr.Dropdown(choices, value=names[0], label="Ảnh nguồn BDD100K")
            weather = gr.Dropdown(
                [(label, key) for key, label in WEATHER_NAMES.items()],
                value="rainy",
                label="Thời tiết đích",
            )
            timeofday = gr.Dropdown(
                [("Giữ thời điểm nguồn", ""), *[(label, key) for key, label in TIME_NAMES.items()]],
                value="",
                label="Thời điểm đích",
            )
        with gr.Row():
            density = gr.Dropdown(
                [("Nhẹ", "light"), ("Vừa", "medium"), ("Nặng", "heavy")],
                value="medium",
                label="Mức mưa hoặc độ phủ tuyết",
            )
            rain = gr.Dropdown(
                [("Notebook B · Diffusers", "notebook_b"), ("ComfyUI D+", "comfy")],
                value="notebook_b",
                label="Pipeline mưa",
            )
        go = gr.Button("Chuyển ảnh trên Kaggle", variant="primary")
        with gr.Row():
            before = gr.Image(value=original, label="Ảnh nguồn", interactive=False)
            result = gr.Image(label="Ảnh Kaggle vừa tạo", interactive=False)
        status = gr.Textbox(label="Kết quả", value=initial_status, interactive=False)
        files = gr.File(
            label="Tải ảnh, nhãn JSON và HTML so sánh", file_count="multiple", interactive=False
        )
        outputs = [before, result, status, files]
        source_picker.input(pick_source, source_picker, outputs, concurrency_id="weather")
        go.click(
            convert,
            [source_picker, weather, timeofday, density, rain],
            outputs,
            api_name="convert",
            concurrency_id="weather",
        )
    return app.queue(default_concurrency_limit=1, max_size=3, api_open=False)
