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

## Workflow

- `main` is protected: changes go through a pull request, CI (`frontend` and `backend`
  checks) must pass, and one approval is required.
- The frontend deploys on Vercel (project root directory `frontend`); every PR gets a
  preview deployment.
- The GPU backend is hosted separately (Vercel cannot run it). Options: a Kaggle/Colab
  session behind a tunnel for demos, or a GPU host such as Modal, RunPod or a Hugging Face
  Space.

## Status

See `CLAUDE.md` for decisions, parameters, known issues and the verification-pipeline spec.
