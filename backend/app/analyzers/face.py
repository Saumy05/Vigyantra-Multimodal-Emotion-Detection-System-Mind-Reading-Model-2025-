"""Facial emotion analysis: YuNet face detection + FER+ emotion classification (both ONNX, via OpenCV).

Images are processed in memory and never written to disk.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from .. import config
from ..emotions import ModalityResult, normalize

# Output order of the FER+ model, mapped onto the shared label set.
# "contempt" has no shared label; it is closest to disgust.
FERPLUS_ORDER = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]
_TO_SHARED = {"neutral": "neutral", "happiness": "happy", "surprise": "surprise", "sadness": "sad",
              "anger": "angry", "disgust": "disgust", "fear": "fear", "contempt": "disgust"}

MAX_SIDE = 960  # downscale large frames for speed


class ModelUnavailable(RuntimeError):
    """The ONNX model files have not been downloaded."""


class ImageError(ValueError):
    """The bytes are not a decodable image."""


@dataclass
class FaceReading:
    box: Dict[str, float]  # x, y, w, h as fractions of the image (0..1)
    detection_score: float
    probs: Dict[str, float]

    @property
    def area(self) -> float:
        return self.box["w"] * self.box["h"]


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def ferplus_to_shared(logits: np.ndarray) -> Dict[str, float]:
    p = softmax(np.asarray(logits, dtype=np.float64).ravel())
    out: Dict[str, float] = {}
    for name, prob in zip(FERPLUS_ORDER, p):
        label = _TO_SHARED[name]
        out[label] = out.get(label, 0.0) + float(prob)
    return normalize(out)


class FaceAnalyzer:
    """Loads the models lazily. ``detector`` and ``classifier`` can be injected for tests."""

    def __init__(self, detector_path: Path = config.FACE_DETECTOR_PATH,
                 emotion_path: Path = config.EMOTION_MODEL_PATH,
                 detector: Optional[Callable] = None, classifier: Optional[Callable] = None):
        self.detector_path, self.emotion_path = Path(detector_path), Path(emotion_path)
        self._detector, self._classifier = detector, classifier

    @property
    def available(self) -> bool:
        if self._detector and self._classifier:
            return True
        return self.detector_path.is_file() and self.emotion_path.is_file()

    def _load(self) -> None:
        if self._detector and self._classifier:
            return
        if not self.available:
            raise ModelUnavailable(
                "Face models not found. Run: python scripts/download_models.py"
            )
        net = cv2.dnn.readNetFromONNX(str(self.emotion_path))

        def classify(gray64: np.ndarray) -> np.ndarray:
            net.setInput(gray64.astype(np.float32)[None, None])
            return net.forward()[0]

        self._classifier = classify
        self._detector = cv2.FaceDetectorYN.create(str(self.detector_path), "", (320, 320), 0.7)

    def analyze_image(self, image: np.ndarray) -> List[FaceReading]:
        """Detect faces in a BGR image and classify each one."""
        self._load()
        h, w = image.shape[:2]
        scale = min(1.0, MAX_SIDE / max(h, w))
        if scale < 1.0:
            image = cv2.resize(image, (int(w * scale), int(h * scale)))
            h, w = image.shape[:2]
        faces = self._detect(image)
        readings: List[FaceReading] = []
        for x, y, fw, fh, score in faces:
            x0, y0 = max(int(x), 0), max(int(y), 0)
            x1, y1 = min(int(x + fw), w), min(int(y + fh), h)
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
            probs = ferplus_to_shared(self._classifier(gray))
            readings.append(FaceReading(
                box={"x": x0 / w, "y": y0 / h, "w": (x1 - x0) / w, "h": (y1 - y0) / h},
                detection_score=float(score), probs=probs))
        return sorted(readings, key=lambda r: r.area, reverse=True)

    def _detect(self, image: np.ndarray):
        if callable(self._detector) and not hasattr(self._detector, "detect"):
            return self._detector(image)  # injected test double
        h, w = image.shape[:2]
        self._detector.setInputSize((w, h))
        _, found = self._detector.detect(image)
        if found is None:
            return []
        return [(f[0], f[1], f[2], f[3], f[-1]) for f in found]

    def analyze_bytes(self, data: bytes) -> tuple[ModalityResult, List[FaceReading]]:
        arr = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
        if image is None:
            raise ImageError("Could not decode the image (use JPEG or PNG).")
        readings = self.analyze_image(image)
        if not readings:
            return ModalityResult("face", normalize({}), 0.0, {"faces": 0}), readings
        main = readings[0]
        conf = main.detection_score * max(main.probs.values())
        return ModalityResult("face", main.probs, conf, {"faces": len(readings)}), readings
