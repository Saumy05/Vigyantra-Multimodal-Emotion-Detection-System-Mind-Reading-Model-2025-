"""HTTP routes."""
from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from . import config
from .analyzers.audio import AudioError, analyze_audio
from .analyzers.face import FaceAnalyzer, FaceReading, ImageError, ModelUnavailable
from .analyzers.text import analyze_text
from .emotions import LABELS, ModalityResult, fuse, top
from .schemas import (AnalyzeResponse, FaceOut, FaceResponse, FusionOut, HealthResponse,
                      ModalityOut, TextRequest)

router = APIRouter(prefix="/api")

_face_analyzer: Optional[FaceAnalyzer] = None


def get_face_analyzer() -> FaceAnalyzer:
    """One shared analyzer (models load once). Overridden in tests."""
    global _face_analyzer
    if _face_analyzer is None:
        _face_analyzer = FaceAnalyzer()
    return _face_analyzer


def _modality_out(r: ModalityResult) -> ModalityOut:
    label, _ = top(r.probs)
    return ModalityOut(modality=r.modality, label=label, confidence=round(r.confidence, 4),
                       probs={k: round(v, 4) for k, v in r.probs.items()}, details=r.details)


def _face_out(f: FaceReading) -> FaceOut:
    return FaceOut(box={k: round(v, 4) for k, v in f.box.items()},
                   detection_score=round(f.detection_score, 4), label=top(f.probs)[0],
                   probs={k: round(v, 4) for k, v in f.probs.items()})


async def _read_limited(file: UploadFile, limit: int, what: str) -> bytes:
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"{what} is larger than {limit // (1024 * 1024)} MB.")
    if not data:
        raise HTTPException(400, f"{what} is empty.")
    return data


def _run_face(analyzer: FaceAnalyzer, data: bytes):
    try:
        return analyzer.analyze_bytes(data)
    except ModelUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except ImageError as exc:
        raise HTTPException(400, str(exc)) from exc


def _run_audio(data: bytes) -> ModalityResult:
    try:
        return analyze_audio(data)
    except AudioError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/health", response_model=HealthResponse)
def health(face: FaceAnalyzer = Depends(get_face_analyzer)):
    return HealthResponse(status="ok", face_models_loaded=face.available, labels=list(LABELS))


@router.post("/analyze/text", response_model=ModalityOut)
def analyze_text_route(body: TextRequest):
    return _modality_out(analyze_text(body.text))


@router.post("/analyze/audio", response_model=ModalityOut)
async def analyze_audio_route(file: UploadFile = File(...)):
    return _modality_out(_run_audio(await _read_limited(file, config.MAX_AUDIO_BYTES, "Audio")))


@router.post("/analyze/face", response_model=FaceResponse)
async def analyze_face_route(file: UploadFile = File(...), face: FaceAnalyzer = Depends(get_face_analyzer)):
    data = await _read_limited(file, config.MAX_IMAGE_BYTES, "Image")
    result, readings = _run_face(face, data)
    return FaceResponse(**_modality_out(result).model_dump(), faces=[_face_out(f) for f in readings])


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_all(
    image: Optional[UploadFile] = File(None),
    audio: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None),
    face: FaceAnalyzer = Depends(get_face_analyzer),
):
    """Analyze any combination of face image, voice recording and text, then fuse them."""
    results: List[ModalityResult] = []
    warnings: List[str] = []
    readings: List[FaceReading] = []

    if text and text.strip():
        if len(text) > config.MAX_TEXT_CHARS:
            raise HTTPException(413, f"Text is longer than {config.MAX_TEXT_CHARS} characters.")
        results.append(analyze_text(text))
    if image is not None:
        r, readings = _run_face(face, await _read_limited(image, config.MAX_IMAGE_BYTES, "Image"))
        if r.confidence == 0:
            warnings.append("No face was detected in the image.")
        results.append(r)
    if audio is not None:
        try:
            results.append(analyze_audio(await _read_limited(audio, config.MAX_AUDIO_BYTES, "Audio")))
        except AudioError as exc:
            warnings.append(f"Voice skipped: {exc}")

    if not results:
        raise HTTPException(400, "Provide at least one of: image, audio, text.")
    fusion = fuse(results)
    return AnalyzeResponse(
        fusion=FusionOut(
            dominant=fusion.dominant, confidence=round(fusion.confidence, 4),
            agreement=None if fusion.agreement is None else round(fusion.agreement, 4),
            probs={k: round(v, 4) for k, v in fusion.probs.items()},
            modalities_used=fusion.modalities_used,
            contributions={k: round(v, 4) for k, v in fusion.contributions.items()}),
        modalities=[_modality_out(r) for r in results],
        faces=[_face_out(f) for f in readings],
        warnings=warnings,
    )
