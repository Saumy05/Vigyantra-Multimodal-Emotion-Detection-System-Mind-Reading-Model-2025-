import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from app import config
from app.analyzers.face import (FERPLUS_ORDER, FaceAnalyzer, ImageError, ferplus_to_shared)
from app.emotions import DEFAULT_WEIGHTS, LABELS, ModalityResult, fuse, normalize, top


def mr(modality, label, conf, strength=0.8):
    probs = {k: (1 - strength) / (len(LABELS) - 1) for k in LABELS}
    probs[label] = strength
    return ModalityResult(modality, normalize(probs), conf)


# ---------- fusion ----------

def test_single_modality_passes_through():
    f = fuse([mr("text", "happy", 0.9)])
    assert f.dominant == "happy" and f.agreement is None and f.modalities_used == ["text"]


def test_agreement_boosts_confidence():
    solo = fuse([mr("face", "happy", 0.9)])
    agree = fuse([mr("face", "happy", 0.9), mr("text", "happy", 0.9)])
    assert agree.agreement == 1.0
    assert agree.confidence == pytest.approx(solo.confidence, abs=0.01)


def test_confident_modality_outweighs_unsure_one():
    f = fuse([mr("face", "sad", 0.9), mr("text", "happy", 0.05)])
    assert f.dominant == "sad"


def test_conflict_reports_partial_agreement():
    f = fuse([mr("face", "sad", 0.9), mr("text", "happy", 0.9), mr("audio", "sad", 0.4)])
    assert f.dominant == "sad"
    assert f.agreement == pytest.approx(2 / 3)


def test_zero_confidence_modalities_are_ignored_and_empty_is_neutral():
    f = fuse([mr("face", "angry", 0.0), mr("text", "happy", 0.8)])
    assert f.modalities_used == ["text"]
    empty = fuse([])
    assert empty.dominant == "neutral" and empty.confidence == 0.0


def test_contributions_sum_to_one_and_follow_weights():
    f = fuse([mr("face", "happy", 0.8), mr("text", "happy", 0.8), mr("audio", "happy", 0.8)])
    assert sum(f.contributions.values()) == pytest.approx(1.0)
    assert f.contributions["face"] > f.contributions["text"] > f.contributions["audio"]
    assert set(DEFAULT_WEIGHTS) == {"face", "text", "audio"}


def test_normalize_handles_degenerate_input():
    assert normalize({})["neutral"] == 1.0
    assert sum(normalize({"happy": 3, "sad": -5}).values()) == pytest.approx(1.0)


# ---------- FER+ output mapping ----------

def test_ferplus_mapping_and_contempt_folding():
    logits = np.full(8, -10.0)
    logits[FERPLUS_ORDER.index("happiness")] = 10.0
    probs = ferplus_to_shared(logits)
    assert top(probs)[0] == "happy" and set(probs) == set(LABELS)
    logits = np.full(8, -10.0)
    logits[FERPLUS_ORDER.index("contempt")] = 10.0
    assert top(ferplus_to_shared(logits))[0] == "disgust"


# ---------- face analyzer with injected doubles (no model files needed) ----------

def fake_analyzer(boxes, logits):
    return FaceAnalyzer(detector=lambda img: boxes, classifier=lambda g: logits)


def png(shape=(240, 320, 3)):
    return cv2.imencode(".png", np.full(shape, 128, np.uint8))[1].tobytes()


def test_pipeline_with_injected_models_picks_largest_face():
    logits = np.full(8, -5.0); logits[FERPLUS_ORDER.index("surprise")] = 8.0
    an = fake_analyzer([(10, 10, 40, 40, 0.9), (100, 50, 120, 140, 0.95)], logits)
    result, faces = an.analyze_bytes(png())
    assert len(faces) == 2 and faces[0].area > faces[1].area
    assert result.label == "surprise" and result.details["faces"] == 2
    assert 0 < result.confidence <= 1
    assert all(0 <= v <= 1 for v in faces[0].box.values())


def test_no_face_gives_zero_confidence():
    result, faces = fake_analyzer([], np.zeros(8)).analyze_bytes(png())
    assert faces == [] and result.confidence == 0


def test_undecodable_image_rejected():
    with pytest.raises(ImageError):
        fake_analyzer([], np.zeros(8)).analyze_bytes(b"not an image")


def test_tiny_detections_are_dropped():
    _, faces = fake_analyzer([(5, 5, 8, 8, 0.99)], np.zeros(8)).analyze_bytes(png())
    assert faces == []


# ---------- real models (skipped when not downloaded) ----------

needs_models = pytest.mark.skipif(
    not (config.FACE_DETECTOR_PATH.is_file() and config.EMOTION_MODEL_PATH.is_file()),
    reason="run scripts/download_models.py to enable")


@needs_models
def test_real_models_load_and_find_no_face_in_blank_image():
    result, faces = FaceAnalyzer().analyze_bytes(png())
    assert faces == [] and result.confidence == 0


@needs_models
@pytest.mark.skipif(not os.getenv("VIGYANTRA_TEST_FACE"), reason="set VIGYANTRA_TEST_FACE=/path/to/face.jpg")
def test_real_models_on_a_real_photo():
    data = Path(os.environ["VIGYANTRA_TEST_FACE"]).read_bytes()
    result, faces = FaceAnalyzer().analyze_bytes(data)
    assert len(faces) >= 1 and result.confidence > 0
    assert sum(result.probs.values()) == pytest.approx(1.0)
