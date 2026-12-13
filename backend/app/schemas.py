"""Stable JSON response schemas."""
from pydantic import BaseModel, Field


class Detection(BaseModel):
    detection_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: dict[str, float] = Field(description="Original-image pixel coordinates x1, y1, x2, y2")


class PredictionResponse(BaseModel):
    detections: list[Detection]
    total_detections: int
    unique_classes: list[str]
    image_width: int
    image_height: int
    inference_time_ms: float
    annotated_image_base64: str
    annotated_image_mime_type: str = "image/png"
