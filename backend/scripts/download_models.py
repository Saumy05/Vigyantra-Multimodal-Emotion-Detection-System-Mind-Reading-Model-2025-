"""Download the two pretrained ONNX models and verify their SHA-256 checksums.

    python scripts/download_models.py

Models (not stored in git because of their size):
  * YuNet face detector  - OpenCV Zoo (github.com/opencv/opencv_zoo)
  * FER+ emotion network - ONNX Model Zoo (github.com/onnx/models)
See those repositories for each model's licence terms.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config  # noqa: E402

MODELS = [
    (
        "YuNet face detector",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        config.FACE_DETECTOR_PATH,
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    (
        "FER+ emotion classifier",
        "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
        config.EMOTION_MODEL_PATH,
        "a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c",
    ),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, url, dest, digest in MODELS:
        if dest.is_file() and sha256(dest) == digest:
            print(f"[ok]   {name}: already present")
            continue
        print(f"[get]  {name} ...")
        tmp = dest.with_suffix(".part")
        try:
            urllib.request.urlretrieve(url, tmp)
        except OSError as exc:
            print(f"[fail] {name}: {exc}")
            ok = False
            continue
        if sha256(tmp) != digest:
            tmp.unlink(missing_ok=True)
            print(f"[fail] {name}: checksum mismatch, file discarded")
            ok = False
            continue
        tmp.replace(dest)
        print(f"[ok]   {name}: saved to {dest}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
