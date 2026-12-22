# Vigyantra: Multimodal Emotion Detection

Estimate a person's emotional state from three signals at once: their **face** (webcam), their **voice** (microphone) and their **words** (text). Each signal is analyzed on its own, then combined by a confidence-weighted fusion step that also reports whether the signals agree.

- **Frontend:** React + Vite, with a live webcam preview and face boxes
- **Backend:** Python + FastAPI, with OpenCV for the face pipeline
- **Privacy by design:** uploads are processed in memory and never written to disk

> **Read this first.** Software cannot read minds. These are probabilistic guesses from facial expression, vocal tone and word choice. They can be wrong, differ across people and cultures, and should never be used to make decisions about anyone (hiring, grading, policing, insurance). Get consent before analyzing someone's face or voice. See [Responsible use](#responsible-use).

## How it works

```
 Browser (React)                         Backend (FastAPI)
┌──────────────────┐   JPEG frame   ┌─────────────────────────────────────────────┐
│ Webcam           ├───────────────►│ Face:  YuNet detector ─► FER+ classifier     │
│ Microphone ─► WAV├───────────────►│ Voice: pitch / loudness / rate heuristics    │──┐
│ Text box         ├───────────────►│ Text:  lexicon with negation & intensifiers  │  │
└────────▲─────────┘                └─────────────────────────────────────────────┘  │
         │            fused result: dominant emotion, confidence, agreement           │
         └───────────────────────────────  Confidence-weighted late fusion ◄──────────┘
```

| Signal | Method | Strength |
|---|---|---|
| **Face** | **YuNet** (OpenCV face detector) finds faces; **FER+** (a pretrained CNN, run through OpenCV's DNN module as ONNX) classifies each cropped face into 8 expressions | Real trained models; the most reliable signal here |
| **Text** | Transparent lexicon classifier: handles negation (“not happy”), intensifiers (“extremely”), emoji, shouting. Returns the cue words it matched so you can see *why* | Explainable, but a simple method: it will miss sarcasm and context |
| **Voice** | Real acoustic features (pitch by autocorrelation, loudness, pitch variability, speaking-rate proxy) mapped to emotions by rules | **A heuristic, not a trained model.** Confidence is capped low so it never dominates |

**Fusion.** All signals are mapped onto one label set (`angry, disgust, fear, happy, neutral, sad, surprise`). Each distribution is weighted by a base weight (face 0.45, text 0.35, voice 0.20) multiplied by that reading's own confidence, so a clear signal outweighs an unsure one. The response includes an **agreement score**: when face and text disagree you are told so, not handed a falsely confident answer.

## Quick start

You need Python 3.10+ and Node 20+.

```bash
# 1. Backend (terminal 1)
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_models.py        # ~35 MB, checksum-verified
uvicorn app.main:app --port 8000

# 2. Frontend (terminal 2)
cd frontend
npm install
npm run dev                               # open http://localhost:5173
```

The text and voice analyzers work without any model download. Only the face analyzer needs the two ONNX files, and the UI tells you if they are missing.

## API

Interactive docs are at `http://localhost:8000/docs` while the backend runs.

| Method | Path | Body | Returns |
|---|---|---|---|
| `GET` | `/api/health` | | Status and whether the face models are loaded |
| `POST` | `/api/analyze/text` | JSON `{"text": "..."}` | Emotion distribution and the matched cue words |
| `POST` | `/api/analyze/audio` | multipart `file` (16-bit PCM WAV, 0.5–30 s) | Distribution plus the measured acoustic features |
| `POST` | `/api/analyze/face` | multipart `file` (JPEG/PNG) | Per-face boxes (as fractions of the image) and distributions |
| `POST` | `/api/analyze` | multipart: any of `image`, `audio`, `text` | **Fused** result: dominant emotion, confidence, agreement, per-signal breakdown, warnings |

```bash
curl -F "image=@photo.jpg" -F "text=I can't believe how great today was!" http://localhost:8000/api/analyze
```

Limits: images and audio ≤ 5 MB, text ≤ 5000 characters (413 on excess). Bad input returns 400, missing models return 503 with instructions. In the fused endpoint, an unusable voice recording becomes a warning rather than failing the whole request. CORS only allows the dev origin; set `VIGYANTRA_CORS_ORIGINS` for deployment.

## Project structure

```
backend/
  app/
    main.py            FastAPI app, CORS
    api.py             Routes, upload limits, error mapping
    schemas.py         Response models
    emotions.py        Shared labels + confidence-weighted fusion
    config.py          Paths, limits, CORS (env-overridable)
    analyzers/
      face.py          YuNet + FER+ pipeline (models injectable for tests)
      audio.py         WAV decoding, pitch/energy features, prosody rules
      text.py          Lexicon classifier
  scripts/download_models.py   Fetches the ONNX models and verifies SHA-256
  tests/                       pytest suite
  requirements.txt · requirements-dev.txt
frontend/
  src/
    App.jsx            State and layout
    components/        WebcamPanel, AudioPanel, TextPanel, ResultPanel
    lib/               api client, WAV encoder, emotion display metadata
  tests/               vitest suite
```

## Tests

```bash
cd backend && pip install -r requirements-dev.txt && pytest      # 54 tests (1 needs a real photo)
cd frontend && npm test                                           # 14 tests
```

**Backend** tests cover the fusion maths (agreement, confidence weighting, degenerate input), the FER+ label mapping, the face pipeline with injected detector/classifier doubles (largest face chosen, no-face, tiny detections dropped, bad image), pitch estimation accuracy on synthetic tones, loudness / variability / rate features, silence and malformed-audio rejection, text negation / intensifiers / emoji, and every API route including size limits, the 503 for missing models, warnings in fused requests and the CORS policy. Tests that need the real model files run automatically when they are downloaded; a further test runs on a real photo when you set `VIGYANTRA_TEST_FACE=/path/to/face.jpg`.

**Frontend** tests cover the WAV encoder (header fields, clipping), the API client (success, backend error detail, unreachable backend) and the result panel (including that error text is escaped).

## Limitations

- **Face:** FER+ was trained on posed and in-the-wild web images. Accuracy drops with poor light, strong angles, glasses or masks, and it distinguishes *expressions*, not inner feelings. Contempt is folded into disgust.
- **Voice:** rule-based; the same pitch and loudness can mean different things for different speakers. It runs on a single speaker's recording and expects clean 16-bit WAV (the browser converts the recording for you).
- **Text:** English only, no sarcasm or context understanding.
- **Fusion weights** are hand-set, not learned from data.
- Not evaluated on a benchmark dataset, so no accuracy figures are claimed.
- The camera and microphone need a secure context: `localhost` works; a deployed site needs HTTPS.

## Responsible use

- Ask for consent before analyzing anyone's face or voice. Biometric data is regulated in many places.
- Nothing is stored here: images and audio are decoded in memory and discarded. If you add logging or storage, you take on privacy obligations.
- Do not use the output for consequential decisions about people. Emotion recognition is contested scientifically and can be biased.

## Roadmap

- Replace the voice heuristic with a trained speech-emotion model
- Transformer-based text emotion model (e.g. GoEmotions) behind the same interface
- Learn the fusion weights from labelled data and report calibrated confidence
- Evaluation script against public datasets (FER+, RAVDESS, GoEmotions)
- Emotion-over-time chart for a live session

## License

MIT, see [LICENSE](LICENSE). The downloaded models have their own licences; see the [OpenCV Zoo](https://github.com/opencv/opencv_zoo) and [ONNX Model Zoo](https://github.com/onnx/models).
