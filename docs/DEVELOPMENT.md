# Development guide

How the repository is organised, how to run it and how changes reach `main`. For what the
project does and how it was developed, see the [README](../README.md).

## Repository layout

| Path | What |
|---|---|
| `backend/weather_gen/` | The generator package: `generate(img, Weather(...), protected_boxes=boxes)`. One module per step (`weather`, `plan`, `prompt`, `depth`, `segmentation`, `sky`, `scene`, `diffusion`, `restore`, `physics`, `pipeline`); `models` bundles the depth, segmentation and diffusion models (`Models.offline()` runs without any model) |
| `backend/app/main.py` | FastAPI service: `GET /api/health`, `POST /api/generate` |
| `backend/verify/` | Verification pipeline: checks that generated images keep their labels (YOLO detector, OpenCLIP weather check), batch CLI `python -m verify run` |
| `backend/modal_app.py` | Modal deployment: serves the FastAPI app on a GPU container |
| `backend/tests/` | API and physics tests (CPU only, depth model stubbed) |
| `backend/requirements*.txt` | `requirements.txt` (CPU preview), `requirements-gpu.txt` (diffusion), `requirements-verify.txt` (verification: YOLO, OpenCLIP), `requirements-dev.txt` (tests and lint) |
| `frontend/` | React + Vite + TypeScript web app (sliders, upload, label boxes, before/after) |
| `.github/workflows/ci.yml` | CI: frontend lint/typecheck/test/build, backend ruff/pytest |
| `.github/workflows/deploy-backend.yml` | CD: deploys the backend to Modal on pushes to `main` |

## Run locally

Backend. Physics-only mode (`use_diffusion=false`) runs on CPU; without `torch` installed it
uses a simple depth ramp instead of the depth model. Diffusion mode needs a CUDA GPU (or
Apple MPS) and `requirements-gpu.txt`:

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-gpu.txt                  # or requirements-dev.txt for tests only
uvicorn app.main:app --reload --port 8000
```

Set `ALLOWED_ORIGINS` on the backend (comma separated) to the frontend URL(s), for example
the Vercel domain.

Frontend:

```bash
cd frontend
cp .env.example .env.local      # set VITE_API_URL if the API is not on localhost:8000
npm install
npm run dev                     # http://localhost:3000
```

The frontend is deployed on Vercel with `frontend` as the root directory.

## Deploy the backend on Modal

`backend/modal_app.py` serves the same FastAPI app on a Modal GPU container (T4 by default).
Each container runs one request at a time, loads all models when it starts, and stops after
5 idle minutes. Model weights are kept on the Modal Volume `weather-diffusion-cache`, so
only the first start downloads them (~6 GB).

```bash
cd backend
pip install modal
modal setup                                   # log in once
modal secret create weather-diffusion ALLOWED_ORIGINS=https://<frontend>.vercel.app
modal serve modal_app.py                      # temporary URL for testing, reloads on edits
modal deploy modal_app.py                     # permanent URL
```

Set `VITE_API_URL` in Vercel to the URL that `modal deploy` prints (ending in
`-weatherapi-web.modal.run`), then redeploy the frontend. To change the allowed origins
later, recreate the secret with `--force` and redeploy.

Costs and timing:

- Every request, the physics-only preview included, runs on the GPU container.
- After an idle period the first request waits for a cold start: the container loads
  the models from the Volume (tens of seconds; the very first start also downloads them).
- `GPU`, `MAX_CONTAINERS` and `SCALEDOWN_S` at the top of `modal_app.py` control speed
  and cost.

## Verify generated images

`python -m verify run` generates each target condition for clear-day labeled images and
checks that their ground-truth boxes survive. For every image it detects objects on the
original and the generated image (Ultralytics YOLO), keeps only the ground-truth boxes the
detector also finds on the original (fair baseline), matches them to the generated
detections (Hungarian, IoU >= 0.5, same class) and adds a layout check (SSIM of Canny edges)
and a weather check (OpenCLIP: target text vs "a clear sunny day"). Decision per image:
pass (kept rate >= 0.9, no large object lost, weather agrees), reject (kept rate < 0.7) or
review. These thresholds are starting values, to be calibrated against human review.

```bash
cd backend
pip install -r requirements-verify.txt          # GPU host; installs the diffusion stack too
python -m verify run --images /path/to/bdd/images/100k/val     --labels /path/to/bdd100k_labels_images_val.json --limit 50 --out verify_out
# options: --conditions night,dusk,rain,fog,snow  --preview (physics only, CPU)
#          --device cuda:0 --detector-device cuda:1  --clip none  --all-times
```

Output in `--out`: `{stem}_{condition}.jpg` and `.json` (generator meta, source and the
verification with per-object results), `results.csv` (one row per image), `objects.csv`
(one row per baseline box, for kept rate by object size) and `summary.json` / `summary.md`
(per condition: pass / review / reject, kept rate overall and by size, weather pass rate,
layout SSIM, seconds per image, images per hour). Models are loaded before timing starts,
so seconds per image is generation time only. Label files: BDD100K 2018 or 2020 det JSON
(clear daytime images only unless `--all-times`), or a simple list
`[{"file", "boxes": [[x1, y1, x2, y2], ...], "labels": [...]}]`. BDD traffic signs are not
a COCO class and are left out of the kept rate.

## Checks

The same commands CI runs:

```bash
# backend
cd backend
pip install -r requirements-dev.txt
ruff check .
ruff format --check app tests verify
pytest -q

# frontend
cd frontend
npm ci
npm run lint
npm run typecheck
npm test
npm run build
```

## CI/CD workflow

- Do not push directly to `main`. Push a feature branch and open a pull request. CI runs on
  pull requests and on pushes to `main`.
- The protected-main ruleset requires the `Detect changes`, `Frontend_Weather_Gen` and
  `Backend_Weather_Gen` status checks, plus at least one approving review from another
  member. The PR author cannot approve their own PR, and a new push dismisses earlier
  approvals.
- The frontend and backend jobs are path-filtered. For README and docs-only changes both
  jobs are skipped, and skipped jobs count as passing required checks.
- Do not commit model weights, generated datasets, private images, credentials or local
  environment files.

### Deployment (CD)

- **Frontend:** Vercel deploys every push to `main` through its Git integration, and builds
  a preview for each pull request.
- **Backend:** `.github/workflows/deploy-backend.yml` runs when `backend/` (outside
  `backend/tests/`) or the workflow itself changes:
  - on pull requests, `Validate Modal app` imports `modal_app.py` (no Modal account used);
  - on pushes to `main` (and by hand from the Actions tab), `Deploy to Modal` runs
    `modal deploy modal_app.py`.
- The deploy job is skipped with a notice until the repository secrets exist. One-time setup:
  1. In Modal, create the app secret (see "Deploy the backend on Modal" above).
  2. In Modal, create an API token (`modal token new`, or Settings > API Tokens).
  3. In GitHub (Settings > Secrets and variables > Actions), add `MODAL_TOKEN_ID` and
     `MODAL_TOKEN_SECRET`.
- Deploying does not start a GPU: containers start only when a request arrives. The
  workflow never calls the deployed URL for the same reason. The image is rebuilt only
  when its definition changes (requirements, Python version).
