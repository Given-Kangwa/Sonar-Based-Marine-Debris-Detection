"""One-time YOLO model initialization and metadata."""
from pathlib import Path
from threading import Lock
from ultralytics import YOLO
import torch


class ModelService:
    def __init__(self, checkpoint: Path, requested_device: str = "auto"):
        if not checkpoint.is_file():
            raise FileNotFoundError(f"YOLO checkpoint not found: {checkpoint}")
        self.device = "cuda:0" if requested_device == "auto" and torch.cuda.is_available() else ("cpu" if requested_device == "auto" else requested_device)
        self.model = YOLO(str(checkpoint))
        self.inference_lock = Lock()
        self.names = self.model.names
        self.model_name = checkpoint.name

    @property
    def class_count(self) -> int:
        return len(self.names)
