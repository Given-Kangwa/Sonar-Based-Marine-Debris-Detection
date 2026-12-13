# Render Deployment Guide

MarineVision AI FastAPI inference service. This guide describes the prepared deployment configuration; no Render service has been created or deployed.

## Deployment status

The repository now contains a Docker deployment path and a Render Blueprint. It includes the selected checkpoint at build time, binds to Render's port, has production inference dependencies, and uses `/health` as a readiness check. The service still requires the selected checkpoint and configuration to be committed and pushed to the GitHub repository and secrets to be entered in Render. Docker is not installed in the local environment, so the image has not been built here. Treat deployment as **prepared but not yet deploy-ready** until the manual steps below are completed and Render successfully builds and reports healthy.

## Entry point and deployment configuration

- ASGI entry point: `backend/app/main.py`, object `app` (`app.main:app`).
- Dockerfile: `backend/Dockerfile`.
- Render Blueprint: repository-root `render.yaml`.
- Python base: Python 3.11 slim Linux image.
- Compute: `1c-2g` (1 CPU, 2 GB RAM). This is the minimum recommended starting point for CPU inference, not a measured production capacity guarantee.
- Health check: `/health`.
- Auto deploy: disabled in the Blueprint so syncing configuration or pushing changes does not silently trigger a deployment.

Create the service using the root `render.yaml` Blueprint, or select Docker runtime with Dockerfile path `backend/Dockerfile` and Docker context `.`. The root context is required because the Dockerfile copies the checkpoint from `runs/`. If using the dashboard manually, set the health check path to `/health`, use a paid 2 GB RAM compute plan, and configure the environment variables listed below.

The Docker start command expands Render's `PORT` at runtime and runs:

```sh
uvicorn app.main:app --app-dir /opt/marinevision/backend --host 0.0.0.0 --port ${PORT:-10000}
```

The application does not currently bind a server itself. The Docker command binds on all interfaces and uses `PORT` (Render defaults to 10000). Render requires web services to listen on `0.0.0.0` and recommends using `PORT` ([Render web service port requirements](https://render.com/docs/web-services)).

## Build configuration and Docker choice

Docker is selected because the deployment needs a specific CPU-only PyTorch build, Ultralytics, OpenCV system libraries, and a known Python/Linux combination. A standard Render Python build can install these dependencies too, but Docker makes the native libraries and CPU wheel selection explicit and prevents an accidental CUDA dependency or mismatch. Render supports a Dockerfile at a non-root path with an explicit root build context ([Docker on Render](https://render.com/docs/docker)).

The Dockerfile build steps are:

1. Install required OpenCV shared libraries.
2. Install CPU-only `torch==2.15.0` and `torchvision==0.29.0` from the official PyTorch CPU wheel index.
3. Install the pinned Ultralytics and API dependencies from `backend/requirements.txt`.
4. Copy `backend/app` and the exact selected checkpoint into the image.

The start command is in the Dockerfile `CMD`; there is no Render-specific build command because Docker builds the image. Do not set a separate dashboard Docker Command unless intentionally overriding that CMD.

## Checkpoint handling

The inference checkpoint is `runs/chain_aware_sampling/completion_to_50_epochs/weights/best.pt` (6,493,482 bytes locally). The Dockerfile copies that file to `/opt/marinevision/runs/chain_aware_sampling/completion_to_50_epochs/weights/best.pt`; the default model path is repository-root relative, and the Blueprint sets an explicit Linux path to the same image location. No Windows absolute path is used.

The repository `.gitignore` now permits this one `.pt` file while continuing to ignore other model weights and training run artifacts. Before Render can build it, the checkpoint must actually be present in the connected GitHub commit. Verify this before pushing:

```powershell
git check-ignore -v runs/chain_aware_sampling/completion_to_50_epochs/weights/best.pt
git status --short -- runs/chain_aware_sampling/completion_to_50_epochs/weights/best.pt
```

The first command should report the negation rule and the second should show the checkpoint as eligible/untracked or staged. Stage the selected checkpoint explicitly along with the deployment files. Do not force-add data, unrelated experiment runs, `.env`, virtual environments, or cloudflared executables. GitHub's 100 MB per-file limit is comfortably above this checkpoint's current 6.5 MB size. If the checkpoint becomes larger or repository policy forbids model binaries, replace the Docker `COPY` with a controlled versioned object-store download and checksum verification; do not use a mutable unauthenticated download URL.

## Environment variables

Set these in Render's service environment. Never put the API key in `render.yaml`, the Docker image, Git, or browser code.

| Variable | Required | Value |
|---|---|---|
| `INFERENCE_API_KEY` | Yes | Long random secret generated for the service; enter via Render's secret field (`sync: false` in Blueprint). |
| `MODEL_PATH` | Set by Blueprint | `/opt/marinevision/runs/chain_aware_sampling/completion_to_50_epochs/weights/best.pt` |
| `INFERENCE_DEVICE` | Set by Blueprint | `cpu` |
| `CORS_ORIGINS` | Optional | Comma-separated exact browser origins only. Leave empty for the intended Base44 server-side function flow. |
| `MAX_UPLOAD_BYTES` | Optional | Defaults to `10485760` (10 MiB). |
| `INFERENCE_TIMEOUT_SECONDS` | Optional | Defaults to `60`. |
| `DEFAULT_CONFIDENCE` | Optional | Defaults to `0.25`. |
| `DEFAULT_IMAGE_SIZE` | Optional | Defaults to `640`. |

`INFERENCE_API_KEY` is read from the environment and compared as a Bearer token. If unset, inference requests are rejected. Do not log or include its value in diagnostics. Root `.env` files are excluded from Git and Docker build context.

## Memory, CPU, and storage

- The checkpoint itself is only about 6.5 MB; PyTorch dominates resource use. The PyTorch 2.15.0 Linux x86-64 wheel is about 539 MB compressed ([PyPI release files](https://pypi.org/project/torch/2.15.0/)). Installed libraries, OpenCV, base image, and model make a multi-gigabyte container image plausible; budget roughly 2–3 GB for the built image and confirm the actual size in the first Render build. The build uses no cache in pip, which reduces leftover package cache.
- At runtime, 512 MB is not a realistic target for loading PyTorch + Ultralytics and running inference. Render's Free plan has 512 MB RAM, while its `1c-2g` plan provides 1 CPU and 2 GB RAM; begin with `1c-2g` and monitor actual memory. Increase to 4 GB if cold start, concurrent uploads, or peak usage approaches the plan limit. Current Render plan details are documented at [Compute Plans](https://render.com/docs/compute-plans) and [Pricing](https://render.com/pricing).
- Keep one Uvicorn worker initially. Each additional worker loads a separate model copy and increases memory use. The app serializes inference with a model lock.
- A persistent disk is not needed because the checkpoint is baked into each Docker image and uploads are request-scoped. Render's filesystem is otherwise ephemeral; baked image files are restored with each deploy. Persistent disks are paid-plan features and have scaling/deploy tradeoffs ([Render disks](https://render.com/docs/disks)).

These are capacity estimates, not a Render benchmark. The first deployment should be observed for startup time, RAM, image size, inference latency, and request concurrency before production traffic is enabled.

## Security and CORS

The intended architecture is `Base44 browser → Base44 server-side function → Render API`. In that design, the browser talks to Base44 and the server-side function makes the HTTP request to Render, so browser CORS does not apply to the Render request. Keep `INFERENCE_API_KEY` as a Base44 backend secret and attach it as `Authorization: Bearer <key>` only from that server-side function.

The backend now supports an optional exact-origin CORS allowlist via `CORS_ORIGINS`, with credentials disabled and only GET/POST/OPTIONS and Authorization/Content-Type allowed. It does not allow all origins by default. If the architecture later makes browsers call Render directly, set this variable to the exact deployed Base44 origin(s), for example `https://your-app.base44.com` (use the actual origin shown by Base44; do not copy the placeholder). Avoid wildcard origins and wildcard subdomains.

The API contract is suitable for the server-side integration: `GET /health` is public; `POST /predict` requires multipart form field `file` (PNG/JPEG), optional `confidence` and `image_size`, and the Bearer key. It returns JSON detections (`class_id`, `class_name`, `confidence`, pixel `bbox`), counts, image dimensions, timing, and `annotated_image_base64` with MIME type `image/png`. Base44 should pass this JSON to the frontend or transform the Base64 image into a data URL there. Do not call `/predict` from browser JavaScript with the secret.

`/health` returns 200 only when the model is loaded and 503 with `status=degraded` if model initialization failed, so Render's HTTP health check will not mark a model-less instance healthy. Uploads are read with a 10 MiB cap and explicitly closed, including rejected content types; Starlette's `UploadFile` spooling is request-scoped. The API does not persist submitted images.

## GitHub preparation steps

1. Review the staged diff and ensure `.env`, `.venv`, `data/`, other checkpoints, training runs, datasets, and helper executables are excluded.
2. Confirm the exact `best.pt` checkpoint is eligible and stage that file explicitly. It must be included in the commit because the Dockerfile copies it.
3. Stage `backend/Dockerfile`, `backend/.dockerignore`, `backend/requirements.txt`, relevant backend changes, `.gitignore`, and root `render.yaml`.
4. Push the commit to the GitHub branch connected to Render. Do not push any secret or dataset content.
5. Create/sync the Render Blueprint but keep auto deploy disabled until you are ready to deploy.

The project already contains tracked historical result images and charts. Ignore rules do not untrack existing files, so check the commit diff and avoid staging unrelated existing experiment outputs. New untracked run outputs remain excluded by the updated rules except for the selected checkpoint.

## Remaining manual actions

- Install/use Docker locally or let Render perform the first image build; inspect the build logs because this image has not been built in this environment (`docker` CLI is unavailable here).
- Ensure the checkpoint and deployment files are committed and pushed to GitHub.
- Create/sync the Render service, set `INFERENCE_API_KEY` in Render's secret UI, and retain the `1c-2g` plan or larger.
- Confirm `/health` is healthy after the service starts, then make an authenticated `/predict` request from a trusted client before wiring Base44.
- In Base44, add server-side secrets for the Render base URL and the same API key. Implement the server-side multipart proxy separately; this guide does not create that function.
- If direct browser-to-Render calls are ever chosen, set `CORS_ORIGINS` to the actual Base44 origin first. The recommended server-side proxy does not need it.
- Monitor first-deploy memory, container storage, cold start, inference latency, and request behavior. Do not treat the 2 GB recommendation as load-tested capacity.
