"""Voice emotion analysis from prosody (pitch, loudness, variability, rate).

This is a **heuristic**, not a trained model: it extracts real acoustic features from a
16-bit PCM WAV and maps them to emotions with simple arousal/variability rules. Because
voice cues are ambiguous, confidence is capped low so it never dominates the fusion.
"""
from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .. import config
from ..emotions import ModalityResult, normalize

CONFIDENCE_CAP = 0.45


class AudioError(ValueError):
    """The audio could not be decoded or is unsuitable (too short, wrong format)."""


@dataclass
class Features:
    duration_s: float
    rms_db: float
    pitch_hz: Optional[float]
    pitch_cv: Optional[float]  # coefficient of variation of pitch (variability)
    voiced_ratio: float
    syllable_rate: float  # energy peaks per second, a rough speaking-rate proxy

    def to_dict(self) -> Dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    """16-bit PCM WAV bytes -> (mono float32 samples in -1..1, sample rate)."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            channels, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            if width != 2:
                raise AudioError("Only 16-bit PCM WAV is supported.")
            if n / max(rate, 1) > config.MAX_AUDIO_SECONDS:
                raise AudioError(f"Audio is longer than {config.MAX_AUDIO_SECONDS:.0f} seconds.")
            raw = w.readframes(n)
    except (wave.Error, EOFError) as exc:
        raise AudioError(f"Not a valid WAV file: {exc}") from exc
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples[: len(samples) - len(samples) % channels].reshape(-1, channels).mean(axis=1)
    if rate < 8000:
        raise AudioError("Sample rate must be at least 8 kHz.")
    return samples, rate


def _frame_pitch(frame: np.ndarray, rate: int) -> Optional[float]:
    """Fundamental frequency of one frame by normalised autocorrelation (75-400 Hz)."""
    frame = frame - frame.mean()
    n = len(frame)
    spec = np.fft.rfft(frame * np.hanning(n), 2 * n)
    ac = np.fft.irfft(np.abs(spec) ** 2)[:n]
    if ac[0] <= 1e-9:
        return None
    ac = ac / ac[0]
    lo, hi = int(rate / 400), min(int(rate / 75), n - 1)
    if hi <= lo:
        return None
    lag = lo + int(np.argmax(ac[lo:hi]))
    return rate / lag if ac[lag] > 0.35 else None


def extract_features(samples: np.ndarray, rate: int) -> Optional[Features]:
    duration = len(samples) / rate
    if duration < config.MIN_AUDIO_SECONDS:
        raise AudioError(f"Audio is too short (need at least {config.MIN_AUDIO_SECONDS:.1f} s).")
    win, hop = int(0.04 * rate), int(0.01 * rate)
    starts = range(0, len(samples) - win, hop)
    frames = np.array([samples[s:s + win] for s in starts])
    if len(frames) == 0:
        return None
    rms = np.sqrt((frames ** 2).mean(axis=1))
    loud = np.percentile(rms, 95)
    if loud < 0.004:  # effectively silence
        return None
    voiced = rms > max(0.003, 0.2 * loud)
    pitches = [p for f, v in zip(frames, voiced) if v and (p := _frame_pitch(f, rate)) is not None]
    pitch = float(np.median(pitches)) if len(pitches) >= 5 else None
    pitch_cv = float(np.std(pitches) / np.mean(pitches)) if len(pitches) >= 5 else None
    rms_db = float(20 * np.log10(max(rms[voiced].mean(), 1e-6)))

    # Syllable-like rate: peaks in the smoothed energy envelope.
    env = np.convolve(rms, np.ones(8) / 8, mode="same")
    thr = 0.5 * np.percentile(env, 90)
    peaks = int(((env[1:-1] > env[:-2]) & (env[1:-1] >= env[2:]) & (env[1:-1] > thr)).sum())
    return Features(duration, rms_db, pitch, pitch_cv, float(voiced.mean()), peaks / duration)


def _norm(x: float, lo: float, hi: float) -> float:
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def classify(f: Features) -> Dict[str, float]:
    """Map prosody features to emotion scores with transparent rules."""
    loudness = _norm(f.rms_db, -38.0, -12.0)
    high_pitch = _norm(f.pitch_hz, 110.0, 300.0) if f.pitch_hz else 0.4
    variability = _norm(f.pitch_cv, 0.03, 0.25) if f.pitch_cv is not None else 0.3
    rate = _norm(f.syllable_rate, 1.0, 6.0)
    arousal = 0.45 * loudness + 0.25 * high_pitch + 0.30 * rate

    scores = {
        "sad": 1.2 * (1 - arousal) + 0.5 * (1 - variability),
        "neutral": 0.9 * (1 - min(1.0, abs(arousal - 0.4) * 2.2)) + 0.3 * (1 - variability),
        "angry": 1.1 * arousal + 0.3 * variability + 0.3 * (1 - high_pitch),
        "happy": 0.8 * arousal + 0.9 * variability + 0.2 * high_pitch,
        "fear": 0.6 * arousal + 0.7 * variability + 0.6 * high_pitch,
        "surprise": 0.9 * variability + 0.6 * high_pitch + 0.3 * arousal,
        "disgust": 0.25,
    }
    # Softmax-style sharpening so the strongest cue stands out.
    exp = {k: float(np.exp(2.0 * v)) for k, v in scores.items()}
    return normalize(exp)


def analyze_audio(data: bytes) -> ModalityResult:
    samples, rate = decode_wav(data)
    feats = extract_features(samples, rate)
    if feats is None:
        raise AudioError("No speech detected (the recording is silent).")
    probs = classify(feats)
    confidence = CONFIDENCE_CAP * min(1.0, feats.voiced_ratio * 2.5) * min(1.0, feats.duration_s / 2.0)
    return ModalityResult(
        modality="audio", probs=probs, confidence=confidence,
        details={"features": feats.to_dict(), "method": "prosody heuristic (not a trained model)"},
    )
