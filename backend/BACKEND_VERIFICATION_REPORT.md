# Backend Verification Report

Date: 2026-12-13
Project: MarineVision AI

## 1. Backend architecture

The existing FastAPI implementation is under `backend/app/` and was reused. `config.py` loads root or backend `.env` settings; `model.py` loads Ultralytics YOLO once in FastAPI lifespan and exposes model metadata; `inference.py` validates uploaded bytes with Pillow, runs prediction under a model lock, and returns detections plus a PNG rendered by Ultralytics; `security.py` validates the Bearer API key using constant-time comparison; `schemas.py` defines the JSON response. `main.py` provides public `/` and `/health` routes and authenticated `POST /predict`. Dependencies are listed in `backend/requirements.txt`; PyTorch and Ultralytics are supplied by the project virtual environment.

Uploads are limited by default to 10 MiB. The API accepts PNG/JPEG, defaults to confidence 0.25 and image size 640, and allows those prediction parameters as form fields. The prediction JSON contains class ID/name, confidence, pixel `x1/y1/x2/y2` coordinates, totals, unique classes, source dimensions, inference duration, and a Base64 PNG annotation.

## 2. Model checkpoint

Checkpoint: `runs/chain_aware_sampling/completion_to_50_epochs/weights/best.pt` (exists; 6,493,482 bytes). Direct model initialization succeeded on CPU. The model exposes exactly these classes:

| ID | Class |
|---:|---|
| 0 | can |
| 1 | bottle |
| 2 | drink-carton |
| 3 | chain |
| 4 | propeller |
| 5 | tire |
| 6 | hook |
| 7 | valve |
| 8 | shampoo-bottle |
| 9 | standing-bottle |

## 3. Endpoints tested

Uvicorn started successfully at `127.0.0.1:8765`; startup logged the loaded checkpoint and 10 classes. The endpoint requests below were then run through FastAPI TestClient with the application lifespan enabled, exercising the same HTTP routes and middleware. `/health` returned HTTP 200 and `status=ok`, `model_loaded=true`, `supported_class_count=10`, `device=cpu`. The root `/` route exists, but its response was not separately recorded.

`POST /predict` succeeded on six real images from `data/processed/yolo_watertank/images/test/`. Every successful result had a decodable PNG annotation matching the source dimensions. Observed examples:

| Image | Detection count | Predicted objects |
|---|---:|---|
| `marine-debris-aris3k-1007.png` | 2 | tire (ID 5, 0.9366), bottle (ID 1, 0.8904) |
| `marine-debris-aris3k-1009.png` | 1 | propeller (ID 4, 0.8687) |
| `marine-debris-aris3k-1013.png` | 1 | propeller (ID 4, 0.9118) |
| `marine-debris-aris3k-1016.png` | 1 | can (ID 0, 0.8688) |
| `marine-debris-aris3k-1035.png` | 1 | standing-bottle (ID 9, 0.8952) |
| `marine-debris-aris3k-1064.png` | 2 | can (ID 0, 0.8207), propeller (ID 4, 0.2607) |

Bounding boxes were numeric pixel coordinates and confidence scores were in the 0..1 interval. These were functionality checks only; no model or data tuning was performed.

## 4. Authentication results

- Valid configured key: HTTP 200 on real image prediction.
- Missing key: HTTP 401.
- Invalid key: HTTP 401.
- Test credentials were not written to this report or printed.

## 5. Error handling results

- Missing `file`: HTTP 422 (FastAPI request validation).
- Unsupported GIF content type: HTTP 415.
- Empty upload: HTTP 400.
- Corrupt image bytes with PNG content type: HTTP 400.
- Missing model checkpoint: startup was contained; `/health` returned HTTP 200 with `status=degraded` and `model_loaded=false`; prediction returned HTTP 503.
- Deployment readiness update (2026-12-13): `/health` now returns HTTP 503 when the model is unavailable so Render's health check treats that instance as unhealthy. This status-code refinement was made after the original endpoint verification and has not been re-exercised locally.
- Upload size and inference timeout handling are implemented but were not exercised in this verification.

## 6. Example prediction response structure

```json
{
  "detections": [
    {
      "detection_id": 0,
      "class_id": 5,
      "class_name": "tire",
      "confidence": 0.9366,
      "bbox": {"x1": 136.82, "y1": 318.02, "x2": 224.21, "y2": 401.37}
    }
  ],
  "total_detections": 1,
  "unique_classes": ["tire"],
  "image_width": 438,
  "image_height": 658,
  "inference_time_ms": 12.34,
  "annotated_image_base64": "<Base64-encoded PNG omitted>",
  "annotated_image_mime_type": "image/png"
}
```

The numeric timing is illustrative only; actual inference times depend on the host. The API returns the measured `inference_time_ms` and full Base64 image.

## 7. Fixes applied

The backend default `MODEL_PATH` pointed at the baseline model. Changed the default to the selected 50-epoch Chain-aware sampling checkpoint. Updated the backend README and `.env.example` to identify that same checkpoint. No changes were made to model weights, training configuration, dataset, or annotations.

## 8. Remaining issues

CPU inference is relatively slow in this environment; the first external HTTP probe was interrupted while inference was running. Route behavior and predictions were successfully exercised in-process with TestClient instead. Base44 is not connected. The current `.env` has an API key configured; keep it server-side when integrating. For deployment, configure `MODEL_PATH` only if the checkpoint is mounted elsewhere, set the key through the hosting secret store, and use HTTPS.

## 9. Base44 readiness

Ready for a local Base44 integration against this API contract, subject to Base44 calling `/predict` from a server-side function and keeping the Bearer key secret. The selected checkpoint, class mapping, health state, authenticated inference, multi-image handling, response schema, annotation encoding, and tested error paths are verified. No deployment or publication was performed.
