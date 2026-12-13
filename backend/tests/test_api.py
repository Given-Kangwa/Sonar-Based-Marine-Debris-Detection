"""API tests; inference cases use the real trained checkpoint."""
import base64
from io import BytesIO
import os
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pytest

os.environ["INFERENCE_API_KEY"] = "test-only-secret"
from app.main import app

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "data" / "processed" / "yolo_watertank" / "images" / "test" / "marine-debris-aris3k-1007.png"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as value:
        yield value


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["api_version"] == "1.0.0"


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True
    assert response.json()["supported_class_count"] == 10


def test_missing_api_key(client):
    assert client.post("/predict", files={"file": ("x.png", b"data", "image/png")}).status_code == 401


def test_invalid_api_key(client):
    response = client.post("/predict", headers={"Authorization": "Bearer wrong"}, files={"file": ("x.png", b"data", "image/png")})
    assert response.status_code == 401


def test_invalid_image_upload(client):
    response = client.post("/predict", headers={"Authorization": "Bearer test-only-secret"}, files={"file": ("x.png", b"not an image", "image/png")})
    assert response.status_code == 400


def test_empty_image_upload(client):
    response = client.post("/predict", headers={"Authorization": "Bearer test-only-secret"}, files={"file": ("x.png", b"", "image/png")})
    assert response.status_code == 400


def test_successful_prediction_from_checkpoint(client):
    assert SAMPLE.is_file(), f"Integration image missing: {SAMPLE}"
    response = client.post("/predict", headers={"Authorization": "Bearer test-only-secret"}, files={"file": (SAMPLE.name, SAMPLE.read_bytes(), "image/png")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["image_width"] > 0 and body["image_height"] > 0
    assert body["total_detections"] > 0
    assert body["total_detections"] == len(body["detections"])
    assert body["inference_time_ms"] >= 0
    annotated = base64.b64decode(body["annotated_image_base64"], validate=True)
    assert Image.open(BytesIO(annotated)).format == "PNG"
    for detection in body["detections"]:
        assert detection["class_name"] in {"can", "bottle", "drink-carton", "chain", "propeller", "tire", "hook", "valve", "shampoo-bottle", "standing-bottle"}
        assert 0 <= detection["confidence"] <= 1
        assert set(detection["bbox"]) == {"x1", "y1", "x2", "y2"}


def test_image_with_no_detections(client):
    image = Image.new("RGB", (640, 480), color=(0, 0, 0))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    response = client.post("/predict", headers={"Authorization": "Bearer test-only-secret"}, files={"file": ("blank.png", buffer.getvalue(), "image/png")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["detections"] == []
    assert body["total_detections"] == 0
    assert body["unique_classes"] == []
    assert Image.open(BytesIO(base64.b64decode(body["annotated_image_base64"]))).size == (640, 480)
