"""Environment-backed application settings."""
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(Path(__file__).resolve().parents[1] / ".env")


@dataclass(frozen=True)
class Settings:
    api_key: str
    model_path: Path
    max_upload_bytes: int
    inference_timeout_seconds: float
    default_confidence: float
    default_image_size: int
    device: str
    cors_origins: tuple[str, ...]


@lru_cache
def get_settings() -> Settings:
    """Read settings once; checkpoint path is rooted at the repository."""
    return Settings(
        api_key=os.getenv("INFERENCE_API_KEY", ""),
        model_path=Path(os.getenv("MODEL_PATH", str(PROJECT_ROOT / "runs" / "chain_aware_sampling" / "completion_to_50_epochs" / "weights" / "best.pt"))).resolve(),
        max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))),
        inference_timeout_seconds=float(os.getenv("INFERENCE_TIMEOUT_SECONDS", "60")),
        default_confidence=float(os.getenv("DEFAULT_CONFIDENCE", "0.25")),
        default_image_size=int(os.getenv("DEFAULT_IMAGE_SIZE", "640")),
        device=os.getenv("INFERENCE_DEVICE", "auto"),
        cors_origins=tuple(origin.strip().rstrip("/") for origin in os.getenv("CORS_ORIGINS", "").split(",") if origin.strip()),
    )
