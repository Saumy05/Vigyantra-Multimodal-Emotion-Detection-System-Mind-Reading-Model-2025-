"""Runtime configuration (overridable with environment variables)."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.getenv("VIGYANTRA_MODELS_DIR", BASE_DIR / "models"))

FACE_DETECTOR_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
EMOTION_MODEL_PATH = MODELS_DIR / "emotion-ferplus-8.onnx"

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_AUDIO_BYTES = 5 * 1024 * 1024
MAX_TEXT_CHARS = 5000
MAX_AUDIO_SECONDS = 30.0
MIN_AUDIO_SECONDS = 0.5

# Browser origins allowed to call the API (comma separated).
CORS_ORIGINS = [
    o.strip()
    for o in os.getenv("VIGYANTRA_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if o.strip()
]
