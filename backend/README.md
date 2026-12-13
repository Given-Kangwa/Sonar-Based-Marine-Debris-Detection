# MarineVision AI inference backend

FastAPI service for the selected 50-epoch Chain-aware sampling YOLOv8n checkpoint. It loads `runs/chain_aware_sampling/completion_to_50_epochs/weights/best.pt` once during application startup, automatically selects CUDA when available, and otherwise uses CPU. It does not retrain or modify the checkpoint.

## Architecture

- `app/config.py` reads environment configuration and resolves the default checkpoint from the repository root, independent of the current directory.
- `app/model.py` initializes the Ultralytics model once and exposes class/device metadata.
- `app/inference.py` validates decoded images, runs actual YOLO inference, and returns model-rendered PNG annotations.
- `app/security.py` protects inference with an environment API key and constant-time Bearer token comparison.
- `app/main.py` defines the health and prediction endpoints. Upload limit defaults to 10 MiB; inference has a configurable 60 second request timeout.

The `/predict` multipart request uses fields `file` (PNG/JPG/JPEG), optional `confidence` (0..1, default 0.25), and optional `image_size` (32..2048, default 640). JSON includes `detections` (`detection_id`, `class_id`, `class_name`, `confidence`, `bbox` with original pixel `x1/y1/x2/y2`), `total_detections`, `unique_classes`, original dimensions, `inference_time_ms`, and `annotated_image_base64` with MIME type `image/png`. Empty detections are returned as an empty list with the real annotated image.

No Base44 request/response implementation was present in the repository. This contract uses the secret names expected by MarineVision AI (`INFERENCE_API_URL` and `INFERENCE_API_KEY`) and standard Authorization Bearer auth. The Base44 backend should send the key server-side and pass the response JSON through to Detection Studio; never put the key in browser JavaScript.

## Setup

From the repository root, activate the existing environment, then install only the API dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
```

PyTorch and Ultralytics already exist in this environment and are intentionally omitted from requirements to avoid replacing the CPU build or changing YOLO versions. Copy `backend/.env.example` to repository-root `.env` and set a long random `INFERENCE_API_KEY`. The root `.env` is ignored by Git. Optional settings are documented in the example file.

The local environment is Python 3.14.8 with PyTorch 2.15.0+cpu and Ultralytics 8.4.215. The API dependencies must resolve to builds supporting Python 3.14; no Python environment or ML package upgrade is required by this backend.

## Run

Run Uvicorn from `backend/` as requested:

```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive docs: <http://127.0.0.1:8000/docs>. Health: <http://127.0.0.1:8000/health>. Root: <http://127.0.0.1:8000/>. Health is public and reports status, loaded model, class count, and device without exposing secrets.

## Test

From `backend/`:

```powershell
..\.venv\Scripts\python.exe -m pytest -q
```

Tests exercise the real local checkpoint on a processed sonar image and a blank image for the empty-detection response.

## Example requests

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict \
  -H "Authorization: Bearer YOUR_INFERENCE_API_KEY" \
  -F "file=@sonar.png" -F "confidence=0.25" -F "image_size=640"
```

For Base44, configure the server-side secrets `INFERENCE_API_URL=https://your-host/predict` and `INFERENCE_API_KEY=...`. The Base44 backend function should POST multipart form data with the image and Bearer token. A frontend must call that backend function, not the inference service with the secret. Keep `/health` as the monitoring URL (`INFERENCE_API_URL` can instead be the service base URL if the Base44 integration constructs `/predict`).

## Deployment

Deploy the `backend/` application to a private service that supports Python 3.14 or a compatible supported Python version. Include this repository's checkpoint in the deployment artifact or mount it read-only, set `MODEL_PATH` if its location differs, and configure `INFERENCE_API_KEY` through the hosting provider's secret store. Start with `uvicorn app.main:app --host 0.0.0.0 --port $PORT` from `backend/`. Require HTTPS, restrict ingress where practical, monitor `/health`, and size CPU/RAM for the model. Public deployment is intentionally not performed here.
