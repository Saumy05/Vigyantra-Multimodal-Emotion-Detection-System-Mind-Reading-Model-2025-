import io
import wave

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import api, config
from app.analyzers.face import FERPLUS_ORDER, FaceAnalyzer
from app.main import app

SR = 16000


def wav(seconds=2.0, freq=200, amp=0.3):
    t = np.arange(int(SR * seconds)) / SR
    pcm = (amp * np.sin(2 * np.pi * freq * t) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
    return buf.getvalue()


def jpeg():
    return cv2.imencode(".jpg", np.full((240, 320, 3), 128, np.uint8))[1].tobytes()


@pytest.fixture
def client():
    logits = np.full(8, -5.0); logits[FERPLUS_ORDER.index("sadness")] = 9.0
    fake = FaceAnalyzer(detector=lambda img: [(60, 40, 120, 150, 0.95)], classifier=lambda g: logits)
    app.dependency_overrides[api.get_face_analyzer] = lambda: fake
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["face_models_loaded"] is True and "happy" in body["labels"]


def test_text_endpoint(client):
    r = client.post("/api/analyze/text", json={"text": "I am so happy today!"})
    assert r.status_code == 200 and r.json()["label"] == "happy"


@pytest.mark.parametrize("payload", [{"text": ""}, {}, {"text": "x" * 5001}])
def test_text_validation(client, payload):
    assert client.post("/api/analyze/text", json=payload).status_code == 422


def test_audio_endpoint_and_errors(client):
    ok = client.post("/api/analyze/audio", files={"file": ("a.wav", wav(), "audio/wav")})
    assert ok.status_code == 200 and ok.json()["details"]["features"]["pitch_hz"] == pytest.approx(200, rel=0.05)
    bad = client.post("/api/analyze/audio", files={"file": ("a.wav", b"junk", "audio/wav")})
    assert bad.status_code == 400
    empty = client.post("/api/analyze/audio", files={"file": ("a.wav", b"", "audio/wav")})
    assert empty.status_code == 400


def test_face_endpoint(client):
    r = client.post("/api/analyze/face", files={"file": ("f.jpg", jpeg(), "image/jpeg")})
    body = r.json()
    assert r.status_code == 200 and body["label"] == "sad" and len(body["faces"]) == 1
    assert set(body["faces"][0]["box"]) == {"x", "y", "w", "h"}
    assert client.post("/api/analyze/face", files={"file": ("f.jpg", b"nope", "image/jpeg")}).status_code == 400


def test_oversized_uploads_rejected(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_IMAGE_BYTES", 100)
    r = client.post("/api/analyze/face", files={"file": ("f.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 413


def test_fused_analysis_of_all_three(client):
    r = client.post("/api/analyze", data={"text": "I feel so sad and lonely"},
                    files={"image": ("f.jpg", jpeg(), "image/jpeg"), "audio": ("a.wav", wav(), "audio/wav")})
    body = r.json()
    assert r.status_code == 200
    assert body["fusion"]["dominant"] == "sad"
    assert sorted(body["fusion"]["modalities_used"]) == ["audio", "face", "text"]
    assert body["fusion"]["agreement"] is not None and len(body["faces"]) == 1


def test_fused_requires_some_input(client):
    assert client.post("/api/analyze").status_code == 400


def test_bad_audio_in_fused_request_is_a_warning_not_a_failure(client):
    r = client.post("/api/analyze", data={"text": "I am happy"},
                    files={"audio": ("a.wav", b"junk", "audio/wav")})
    assert r.status_code == 200 and r.json()["warnings"] and r.json()["fusion"]["dominant"] == "happy"


def test_missing_models_give_503_with_instructions(client):
    app.dependency_overrides[api.get_face_analyzer] = lambda: FaceAnalyzer(
        detector_path="/nonexistent/a.onnx", emotion_path="/nonexistent/b.onnx")
    r = client.post("/api/analyze/face", files={"file": ("f.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 503 and "download_models" in r.json()["detail"]


def test_cors_allows_only_configured_origins(client):
    ok = client.options("/api/health", headers={"Origin": "http://localhost:5173",
                                                "Access-Control-Request-Method": "GET"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = client.options("/api/health", headers={"Origin": "https://evil.example",
                                                 "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in bad.headers
