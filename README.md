# Weather Diffusion (N3-08A)

Controllable weather generator for labeled driving images (BDD100K). It turns clear-day
images into night, dusk, rain and fog **while keeping the original bounding boxes valid**,
so existing labels are reused without editing.

Method: ControlNet img2img (Canny + Depth) on a photoreal SD 1.5 model, plus a 2.5D
physics layer (fog, rain streaks, sun shading) driven by a depth map. Parameters use the
CARLA `WeatherParameters` names.

## Repository layout

| Path | What |
|---|---|
| `backend/weather_gen.py` | The generator module (`generate(img, Weather(...))`) |
| `backend/app/main.py` | FastAPI service: `GET /api/health`, `POST /api/generate` |
| `backend/tests/` | API and physics tests (CPU only, depth model stubbed) |
| `frontend/` | React + Vite + TypeScript web app (sliders, upload, before/after) |
| `notebooks/quickstart.ipynb` | Kaggle walkthrough (GPU T4) |
| notebooks/bdd100k_weather_augmentation.ipynb | CLIP scene-locked BDD100K augmentation notebook |
| examples/weather_augmentation_ui_test.html | Standalone upload and preview UI demo |
| `.github/workflows/ci.yml` | CI: frontend lint/typecheck/test/build, backend ruff/pytest |

## Run locally

Backend (physics-only mode works on CPU but still downloads the depth model, so it
needs `torch` and `transformers`; diffusion mode needs a CUDA GPU):

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-gpu.txt                  # or requirements-dev.txt for tests only
uvicorn app.main:app --reload --port 8000
```

Frontend:

```bash
cd frontend
cp .env.example .env.local      # set VITE_API_URL if the API is not on localhost:8000
npm install
npm run dev                     # http://localhost:5173
```

Set `ALLOWED_ORIGINS` on the backend (comma separated) to the frontend URL(s), e.g. the
Vercel domain.


## ComfyUI D+ weather augmentation

The ComfyUI workflow combines Canny, Depth, Tile, and a latent mask from BDD100K
boxes. It adds weather controls, grounded snow cover, and a review step for
exporting frames with their original annotations. The local HTML studio also
loads batch reports for inspection.

- [ComfyUI setup and benchmark protocol](comfyui/README.md)
- [Standalone Kaggle notebook](notebooks/bdd100k_comfyui_kaggle.ipynb)
- [Notebook for an existing ComfyUI server](notebooks/bdd100k_comfyui_dplus.ipynb)
- [ComfyUI design slides](docs/slides/comfyui-bdd100k.html)

## BDD100K notebook and UI test

The full BDD100K workflow is in notebooks/bdd100k_weather_augmentation.ipynb. Run the
notebook top to bottom in a GPU-enabled Kaggle or Colab runtime, and set INPUT_DIR,
JSON_PATH, and OUTPUT_DIR in its configuration cell.

The notebook uses CLIP to classify each source image as city street, highway, residential,
or tunnel. Scene-aware positive and negative prompts preserve the selected road context
during weather and day/night changes. In single-image mode, the dashboard previews the
selected BDD100K image or an uploaded image, then shows the source and generated result
side by side. For uploads, set the source time and weather when known. Uploaded images do
not include BDD100K bounding-box labels, so their label output is empty. Prompt constraints
reduce unwanted scene changes but cannot guarantee diffusion will obey every prompt.

Generated images, control maps, labels, and the pilot report are written under OUTPUT_DIR.
Uploaded source files are stored under OUTPUT_DIR/uploads for the current runtime.

To test the layout without running models, open examples/weather_augmentation_ui_test.html
in a browser. It supports image upload, preview, scene and weather settings, and a
side-by-side result panel. Its preview button applies browser CSS filters only; it does
not call CLIP, ControlNet, or the notebook backend.

## Workflow

- Do not push directly to main. Push a feature branch and open a pull request; CI runs on
  pull requests and on pushes to main.
- The protected-main ruleset requires the Detect changes, Frontend_Weather_Gen, and
  Backend_Weather_Gen status checks, plus at least one approving review from another
  member (the PR author cannot approve their own PR, and a new push dismisses earlier
  approvals).
- Frontend and backend jobs are path-filtered. For README, notebook, and examples-only
  changes, those two jobs are skipped; the workflow documents that skipped jobs count as
  passing required checks.
- Do not commit model weights, generated datasets, private images, credentials, or local
  environment files.

## Status

See `CLAUDE.md` for decisions, parameters, known issues and the verification-pipeline spec.
