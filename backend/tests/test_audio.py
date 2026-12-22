import io
import wave

import numpy as np
import pytest

from app.analyzers.audio import AudioError, analyze_audio, decode_wav, extract_features

SR = 16000


def wav_bytes(samples: np.ndarray, rate: int = SR, channels: int = 1) -> bytes:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def tone(freq, seconds=2.0, amp=0.3, vib_hz=0.0, vib_depth=0.0, am_hz=0.0):
    """A pitched signal with optional pitch vibrato and syllable-like amplitude modulation."""
    t = np.arange(int(SR * seconds)) / SR
    inst = freq * (1 + vib_depth * np.sin(2 * np.pi * vib_hz * t))
    phase = 2 * np.pi * np.cumsum(inst) / SR
    sig = np.sin(phase) + 0.4 * np.sin(2 * phase)
    if am_hz:
        sig *= 0.55 + 0.45 * np.sin(2 * np.pi * am_hz * t)
    return amp * sig / 1.4


def test_pitch_estimation_is_accurate():
    feats = extract_features(*decode_wav(wav_bytes(tone(220))))
    assert feats.pitch_hz == pytest.approx(220, rel=0.03)


def test_loudness_orders_correctly():
    quiet = extract_features(*decode_wav(wav_bytes(tone(150, amp=0.02))))
    loud = extract_features(*decode_wav(wav_bytes(tone(150, amp=0.5))))
    assert loud.rms_db > quiet.rms_db + 10


def test_vibrato_increases_pitch_variability():
    steady = extract_features(*decode_wav(wav_bytes(tone(180))))
    varied = extract_features(*decode_wav(wav_bytes(tone(180, vib_hz=4, vib_depth=0.15))))
    assert varied.pitch_cv > steady.pitch_cv * 3


def test_speaking_rate_proxy_tracks_modulation():
    slow = extract_features(*decode_wav(wav_bytes(tone(150, am_hz=1.5, seconds=4))))
    fast = extract_features(*decode_wav(wav_bytes(tone(150, am_hz=5, seconds=4))))
    assert fast.syllable_rate > slow.syllable_rate * 1.8


def test_quiet_low_steady_voice_reads_as_sad_not_excited():
    r = analyze_audio(wav_bytes(tone(110, amp=0.03, am_hz=1.2, seconds=3)))
    assert r.probs["sad"] > r.probs["happy"] and r.probs["sad"] > r.probs["angry"]


def test_loud_fast_varied_voice_is_high_arousal():
    calm = analyze_audio(wav_bytes(tone(110, amp=0.03, am_hz=1.2, seconds=3)))
    excited = analyze_audio(wav_bytes(tone(280, amp=0.5, am_hz=5, vib_hz=5, vib_depth=0.18, seconds=3)))
    assert excited.probs["sad"] < calm.probs["sad"]
    assert excited.probs["angry"] + excited.probs["happy"] + excited.probs["fear"] + excited.probs["surprise"] \
        > calm.probs["angry"] + calm.probs["happy"] + calm.probs["fear"] + calm.probs["surprise"]


def test_confidence_is_capped_low_for_heuristic():
    r = analyze_audio(wav_bytes(tone(200, amp=0.4, seconds=3)))
    assert 0 < r.confidence <= 0.45
    assert "heuristic" in r.details["method"]


def test_silence_is_rejected():
    with pytest.raises(AudioError, match="silent"):
        analyze_audio(wav_bytes(np.zeros(SR * 2)))


def test_too_short_rejected():
    with pytest.raises(AudioError, match="too short"):
        analyze_audio(wav_bytes(tone(200, seconds=0.2)))


def test_invalid_and_unsupported_audio_rejected():
    with pytest.raises(AudioError, match="valid WAV"):
        analyze_audio(b"definitely not a wav file")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:  # 8-bit is unsupported
        w.setnchannels(1); w.setsampwidth(1); w.setframerate(SR); w.writeframes(b"\x80" * SR)
    with pytest.raises(AudioError, match="16-bit"):
        analyze_audio(buf.getvalue())


def test_stereo_is_downmixed():
    mono = tone(200, seconds=1.0)
    stereo = np.column_stack([mono, mono]).ravel()
    samples, rate = decode_wav(wav_bytes(stereo, channels=2))
    assert len(samples) == len(mono) and rate == SR
