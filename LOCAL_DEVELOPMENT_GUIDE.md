# MarineVision AI Local Development Guide

This guide runs the existing FastAPI inference backend on the Windows project computer. It uses the final Chain-aware checkpoint and binds the service to loopback (`127.0.0.1`); it does not use Render or expose the service to your network.

## Backend startup

From the project root in PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\start_local.ps1
```

The script checks for the project `.venv` Python and the selected checkpoint, then runs one Uvicorn process on loopback. On this Windows/Python 3.14 setup, Uvicorn's reload subprocess failed to spawn, so the launcher intentionally omits `--reload`. Restart the server after backend code changes. The equivalent command is:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Keep that terminal open while using the API. Press **Ctrl+C** there to stop it. The FastAPI lifespan loads:

```text
runs/chain_aware_sampling/completion_to_50_epochs/weights/best.pt
```

The API key is read from `INFERENCE_API_KEY` in the repository root `.env` (or the process environment). Do not paste it into frontend code or print it in logs. A root `.env` already exists in this checkout. If setting up another clone, create the root `.env` from `backend/.env.example` and replace its placeholder with a local secret before launching; `.env` is ignored by Git.

## Check the local API

While the server is running, open:

- Health: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- Interactive API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Root endpoint: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)

Healthy output from `/health` has `status: "ok"`, `model_loaded: true`, and `supported_class_count: 10`. If model startup fails, it reports `status: "degraded"` with HTTP 503. Resolve the checkpoint or dependency issue and restart.

## Prediction request

`POST http://127.0.0.1:8000/predict` accepts multipart form data:

- Required file field `file`: PNG or JPEG image.
- Optional `confidence` from 0 to 1; default 0.25.
- Optional `image_size` from 32 to 2048; default 640.
- Required header `Authorization: Bearer <INFERENCE_API_KEY>`.

It returns JSON containing detections (`class_id`, `class_name`, `confidence`, and pixel `bbox` coordinates), detection totals and unique classes, source image dimensions, inference time, and `annotated_image_base64` with MIME type `image/png`.

I rechecked the current backend in-process with FastAPI TestClient and a real sonar test image: `/health` returned 200 with the model loaded, and authenticated `/predict` returned two detections plus a valid PNG annotation. Uvicorn also started through the PowerShell launcher and loaded the selected checkpoint. This environment could not connect to the launched server from a separate process via loopback, so that socket-level request was not confirmed here; open the health URL in your browser after running the script locally.

## Run the Base44 frontend locally

There is no Base44 frontend source in this repository, so the UI cannot be started from this checkout yet. The existing hosted Base44 page also cannot call `127.0.0.1` on your computer: localhost in a browser refers to the computer running that browser, and a hosted page should not be given access to a developer machine's local service.

The practical path is to get a local copy of the Base44 app (export its code or use the Base44 CLI on the existing app), install its Node dependencies, then run its local development workflow. Current Base44 documentation describes `npx base44 dev` for a local backend and frontend; it needs a local project copy. Some Base44 features can still be forwarded to Base44's hosted service, so this does not by itself make every Base44 feature fully offline. See [Base44 local development setup](https://docs.base44.com/developers/backend/overview/local-dev/get-started) and [local development overview](https://docs.base44.com/developers/backend/overview/local-dev/local-development-overview). The CLI's `eject` operation downloads a project copy and may create a separate Base44 copy; review its prompts and do not choose any deploy/publish action if you only want local development.

For inference, keep the key out of browser JavaScript. Use one of these local server-side paths:

1. **Recommended when using Base44's local dev backend:** add a local Base44 backend function that accepts the image from the UI and forwards it to `http://127.0.0.1:8000/predict`, attaching the API key server-side. Run `npx base44 dev` from the exported project. Backend functions require Deno according to Base44's local setup docs. The UI calls that function, not FastAPI directly.
2. **For a plain Vite frontend:** configure a development-only Vite server proxy from a local route such as `/api/marinevision/predict` to `http://127.0.0.1:8000/predict`. Have the Vite Node process attach `Authorization` from a local server environment variable; never name it `VITE_*` or expose it to the browser. The browser sends only the image and optional inference fields to its own Vite origin. This avoids browser CORS and keeps the key server-side.

If a local browser client calls FastAPI directly, add the exact frontend origin to `CORS_ORIGINS` in the root `.env` (for example, `http://localhost:5173`), but do not send the API key from JavaScript. A backend proxy is the safer setup. The current `CORS_ORIGINS` setting supports exact comma-separated origins; it allows no origins by default.

The Base44 frontend itself has not been exported, configured, or tested locally. Its SDK-backed data, login, or integrations may need Base44's local dev backend or further changes for a fully offline application.

## Simple local desktop frontend

This repository now includes a small native Windows interface at `local_frontend.py`. It is a local Detection Studio for selecting PNG/JPEG sonar images, choosing confidence and image size, viewing the complete fitted annotated image without cropping, and inspecting the source dimensions and class/confidence/bounding-box results. It sends requests from Python to FastAPI, so the API key stays in the local Python process and is not placed in browser JavaScript. It uses the existing `.venv`, Tkinter, Pillow, Requests, and the same root `.env`; no Node or additional Python package is required.

With the backend running in the first PowerShell window, open a second PowerShell window in the project root and run:

```powershell
.\start_local_frontend.ps1
```

This opens the local desktop window. Click **Choose image**, select an FLS image, then click **Run detection**. Results appear in the preview and detections table. The frontend uses `http://127.0.0.1:8000`; it does not start the backend for you. Close the desktop window when finished, then press **Ctrl+C** in the backend terminal.

This desktop UI is a new local companion, not the existing Base44 design. The existing Base44 source is still absent from this repository; export it separately if you want that particular UI running locally.

## Stop and restart

Stop Uvicorn with **Ctrl+C** in its terminal. To start again, rerun `.\start_local.ps1` from the repository root. No Docker or Render command is required.
