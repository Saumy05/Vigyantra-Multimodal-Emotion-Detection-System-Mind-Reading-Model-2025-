"""Pydantic response models (the public API contract)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class ModalityOut(BaseModel):
    modality: str
    label: str
    confidence: float
    probs: Dict[str, float]
    details: Dict[str, Any] = {}


class FaceOut(BaseModel):
    box: Dict[str, float]  # fractions of the image: x, y, w, h
    detection_score: float
    label: str
    probs: Dict[str, float]


class FaceResponse(ModalityOut):
    faces: List[FaceOut] = []


class FusionOut(BaseModel):
    dominant: str
    confidence: float
    agreement: Optional[float]
    probs: Dict[str, float]
    modalities_used: List[str]
    contributions: Dict[str, float]


class AnalyzeResponse(BaseModel):
    fusion: FusionOut
    modalities: List[ModalityOut]
    faces: List[FaceOut] = []
    warnings: List[str] = []


class HealthResponse(BaseModel):
    status: str
    face_models_loaded: bool
    labels: List[str]
