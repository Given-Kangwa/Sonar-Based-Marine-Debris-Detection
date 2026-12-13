"""MarineVision AI YOLO inference API."""
import asyncio
import logging
from contextlib import asynccontextmanager
from functools import partial

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .config import get_settings
from .inference import run_prediction
from .model import ModelService
from .schemas import PredictionResponse
from .security import require_api_key

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("marinevision")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    try:
        app.state.model_service = ModelService(settings.model_path, settings.device)
        logger.info("Loaded %s (%d classes) on %s", settings.model_path.name, app.state.model_service.class_count, app.state.model_service.device)
    except Exception:
        logger.exception("Model initialization failed")
        app.state.model_service = None
    yield


app = FastAPI(title="MarineVision AI Inference API", version="1.0.0", lifespan=lifespan)
cors_origins = get_settings().cors_origins
if cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )


@app.get("/")
async def root():
    return {"application": "MarineVision AI Inference API", "api_version": app.version, "status": "ok"}


@app.get("/health")
async def health(request: Request):
    service = getattr(request.app.state, "model_service", None)
    body = {
        "status": "ok" if service else "degraded",
        "model_loaded": service is not None,
        "model_name": service.model_name if service else get_settings().model_path.name,
        "supported_class_count": service.class_count if service else 10,
        "device": service.device if service else get_settings().device,
    }
    return body if service else JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=body)


@app.post("/predict", response_model=PredictionResponse, dependencies=[Depends(require_api_key)])
async def predict(
    request: Request,
    file: UploadFile = File(..., description="PNG, JPG, or JPEG sonar image"),
    confidence: float = Form(default=None, ge=0.0, le=1.0),
    image_size: int = Form(default=None, ge=32, le=2048),
):
    settings = get_settings()
    if file.content_type not in {"image/png", "image/jpeg", "image/jpg"}:
        await file.close()
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail="Only PNG and JPEG images are supported")
    try:
        payload = await file.read(settings.max_upload_bytes + 1)
    finally:
        await file.close()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")
    if len(payload) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds the size limit")
    service = getattr(request.app.state, "model_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Inference model is unavailable")
    try:
        task = run_in_threadpool(partial(run_prediction, service, payload if payload else b"", confidence if confidence is not None else settings.default_confidence, image_size if image_size is not None else settings.default_image_size))
        return await asyncio.wait_for(task, timeout=settings.inference_timeout_seconds)
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Inference timed out") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail="Inference failed") from exc
