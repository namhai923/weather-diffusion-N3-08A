"""Serve the FastAPI app (app/main.py) on a Modal GPU container.

One container serves every request: generations run one at a time inside it (app.main's
lock and job queue; all of them share one weather_gen Models bundle), while other requests
(job polls, health) are answered at the same time (MAX_INPUTS). Jobs live in the container's
memory, so a poll must reach the container that runs the job: hence one container. Modal
stops it after SCALEDOWN_S idle seconds.

Model weights (Hugging Face cache, the SegFormer ONNX file and the YOLO weights of the
verification) live on a Modal Volume, so only the first container ever downloads them (~6 GB).

Setup and deploy (from the backend/ folder), see docs/DEVELOPMENT.md:
    pip install modal && modal setup
    modal secret create weather-diffusion ALLOWED_ORIGINS=https://<frontend>.vercel.app
    modal serve modal_app.py      # temporary URL, reloads on file changes
    modal deploy modal_app.py     # permanent URL
"""

from pathlib import Path

import modal

GPU = "T4"  # 16 GB: runs the 1024x576 work size. "L4" / "A10G" are faster and cost more.
MAX_CONTAINERS = 1  # jobs are kept in memory: polls must reach the container running them
MAX_INPUTS = 16  # requests one container takes at once (polls); generations still queue
SCALEDOWN_S = 300  # idle seconds before a container stops (the next request cold-starts)
CACHE = "/cache"

HERE = Path(__file__).parent


def _requirements(name: str) -> list[str]:
    """Package lines of a requirements file, following -r includes.

    Only read on the machine that runs `modal serve/deploy`: the container imports this file
    again, but its image is already built and the requirements files are not copied into it."""
    if not modal.is_local():
        return []
    packages = []
    for line in (HERE / name).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line.startswith("-r "):
            packages += _requirements(line[3:].strip())
        elif line:
            packages.append(line)
    return packages


image = (
    modal.Image.debian_slim(python_version="3.11")
    # ultralytics pulls opencv-python (not headless), which needs these libraries
    .apt_install("libgl1", "libglib2.0-0")
    # generator + verification (YOLO, OpenCLIP); Linux torch wheels include CUDA
    .pip_install(*_requirements("requirements-verify.txt"))
    .env(
        {
            "HF_HOME": f"{CACHE}/huggingface",  # also holds the OpenCLIP weights
            "WEATHER_DIFFUSION_CACHE": f"{CACHE}/weather_diffusion",
            "VERIFY_DETECTOR": f"{CACHE}/yolo/yolo11s.pt",  # downloaded there on first use
            "YOLO_CONFIG_DIR": "/tmp/ultralytics",
        }
    )
    .add_local_python_source("weather_gen", "verify", "app")
)

cache = modal.Volume.from_name("weather-diffusion-cache", create_if_missing=True)
app = modal.App("weather-diffusion")


@app.cls(
    image=image,
    gpu=GPU,
    volumes={CACHE: cache},
    secrets=[modal.Secret.from_name("weather-diffusion")],  # ALLOWED_ORIGINS
    max_containers=MAX_CONTAINERS,
    scaledown_window=SCALEDOWN_S,
    timeout=600,
)
@modal.concurrent(max_inputs=MAX_INPUTS)
class WeatherAPI:
    @modal.enter()
    def load_models(self):
        """Load every model once per container, before the first request."""
        import os

        # yes/no only, never the value: without a token Hugging Face downloads are rate-limited
        print(f"[modal_app] HF_TOKEN set: {bool(os.environ.get('HF_TOKEN', '').strip())}")
        # not secret: the browser origins CORS accepts (must match the site exactly, no "/")
        print(f"[modal_app] ALLOWED_ORIGINS: {os.environ.get('ALLOWED_ORIGINS')!r}")

        import weather_gen as wg

        # the bundle app.main uses; a missing SegFormer is printed, not raised (meta reports it)
        wg.shared_models().preload(device="cuda")

        from verify import VerifierUnavailable, shared_verifier

        try:  # the label and weather check; without it responses say why (verification_error)
            shared_verifier().preload()
        except VerifierUnavailable as e:
            print(f"[modal_app] verification unavailable: {e}")
        cache.commit()  # keep downloaded weights for the next container

    @modal.asgi_app()
    def web(self):
        from app.main import app as fastapi_app

        return fastapi_app
