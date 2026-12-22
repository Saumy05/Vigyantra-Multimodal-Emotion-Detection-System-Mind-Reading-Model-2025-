"""Shared emotion label set and late fusion across modalities."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# One common label set: every analyzer maps its own output onto these.
LABELS: Tuple[str, ...] = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")

# Face is the most reliable signal here, then text, then voice (heuristic).
DEFAULT_WEIGHTS: Dict[str, float] = {"face": 0.45, "text": 0.35, "audio": 0.20}

Probs = Dict[str, float]


def normalize(scores: Dict[str, float]) -> Probs:
    """Clamp negatives, fill missing labels and scale to sum to 1."""
    vals = {k: max(0.0, float(scores.get(k, 0.0))) for k in LABELS}
    total = sum(vals.values())
    if total <= 0:
        return {k: (1.0 if k == "neutral" else 0.0) for k in LABELS}
    return {k: v / total for k, v in vals.items()}


def top(probs: Probs) -> Tuple[str, float]:
    label = max(LABELS, key=lambda k: probs.get(k, 0.0))
    return label, probs.get(label, 0.0)


@dataclass
class ModalityResult:
    modality: str  # "face" | "audio" | "text"
    probs: Probs
    confidence: float  # 0..1: how much to trust this reading
    details: Dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return top(self.probs)[0]


@dataclass
class FusionResult:
    probs: Probs
    dominant: str
    confidence: float
    agreement: Optional[float]  # share of modalities whose top label matches; None if only one
    modalities_used: List[str]
    contributions: Dict[str, float]  # modality -> share of the final decision


def fuse(results: Sequence[ModalityResult], weights: Optional[Dict[str, float]] = None) -> FusionResult:
    """Confidence-weighted late fusion.

    Each modality's distribution is scaled by (its base weight x its confidence), summed and
    renormalised, so an unsure or weak signal counts for less than a clear one.
    """
    weights = weights or DEFAULT_WEIGHTS
    usable = [r for r in results if r.confidence > 0]
    if not usable:
        neutral = normalize({})
        return FusionResult(neutral, "neutral", 0.0, None, [], {})

    raw = {r.modality: weights.get(r.modality, 0.0) * r.confidence for r in usable}
    total_w = sum(raw.values()) or 1.0
    fused = {k: 0.0 for k in LABELS}
    for r in usable:
        share = raw[r.modality] / total_w
        for k in LABELS:
            fused[k] += share * r.probs.get(k, 0.0)
    fused = normalize(fused)
    dominant, conf = top(fused)
    agreement = None
    if len(usable) > 1:
        agreement = sum(1 for r in usable if r.label == dominant) / len(usable)
    return FusionResult(
        probs=fused, dominant=dominant, confidence=conf, agreement=agreement,
        modalities_used=[r.modality for r in usable],
        contributions={m: raw[m] / total_w for m in raw},
    )
