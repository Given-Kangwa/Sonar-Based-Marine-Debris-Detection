"""Image validation, YOLO inference, and Base64 rendering."""
import base64
from io import BytesIO
import time
import warnings

from PIL import Image, UnidentifiedImageError

Image.MAX_IMAGE_PIXELS = 40_000_000
# Preserve Pillow's strict decoder before Ultralytics wraps Image.open with an
# optional HEIF fallback that otherwise imports pi-heif even for invalid PNGs.
_pil_image_open = Image.open

from .schemas import Detection, PredictionResponse


def run_prediction(service, image_bytes: bytes, confidence: float, image_size: int) -> PredictionResponse:
    try:
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with _pil_image_open(BytesIO(image_bytes)) as source:
            source.load()
            image = source.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("Upload does not contain a valid supported image") from exc

    width, height = image.size
    started = time.perf_counter()
    with service.inference_lock:
        result = service.model.predict(source=image, conf=confidence, imgsz=image_size, device=service.device, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - started) * 1000

    detections = []
    if result.boxes is not None:
        xyxy = result.boxes.xyxy.cpu().tolist()
        classes = result.boxes.cls.cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()
        for index, (coords, class_value, score) in enumerate(zip(xyxy, classes, scores)):
            class_id = int(class_value)
            detections.append(Detection(
                detection_id=index,
                class_id=class_id,
                class_name=str(service.names[class_id]),
                confidence=float(score),
                bbox={key: float(value) for key, value in zip(("x1", "y1", "x2", "y2"), coords)},
            ))

    # Ultralytics plots actual model output with boxes, labels, and confidence values.
    rendered = result.plot()
    annotated = Image.fromarray(rendered[:, :, ::-1])
    buffer = BytesIO()
    annotated.save(buffer, format="PNG")
    unique = list(dict.fromkeys(item.class_name for item in detections))
    return PredictionResponse(
        detections=detections,
        total_detections=len(detections),
        unique_classes=unique,
        image_width=width,
        image_height=height,
        inference_time_ms=round(elapsed_ms, 3),
        annotated_image_base64=base64.b64encode(buffer.getvalue()).decode("ascii"),
    )
