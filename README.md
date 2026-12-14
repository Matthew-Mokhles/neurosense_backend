# NeuroSense Backend

> One API, five screening models: handwriting, questionnaire, movement, facial expression and audio-visual behaviour, served to a Flutter app.

![Python](https://img.shields.io/badge/python-3.10-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-009688) ![License](https://img.shields.io/badge/license-MIT-green)

📖 **Full API reference:** [docs/API.md](docs/API.md) · Interactive docs at `/docs` on any running server

---

## Problem

Early autism and dysgraphia screening depends on specialists who are scarce and expensive, so many children are assessed late. Each signal a clinician looks at (handwriting, a parent questionnaire, repetitive movements, facial affect, behaviour on video) needs a different kind of model, and those models don't usually run side by side in one product.

NeuroSense puts all five behind one HTTP API so a mobile app can run a full screening session from a phone.

> ⚠️ Research and screening tool. Not a substitute for professional diagnosis.

## Architecture

```mermaid
flowchart LR
    App[Flutter app] -->|HTTPS| API[FastAPI · main.py]
    API --> G["/graphomotor<br/>MobileNetV2 CNN"]
    API --> Q["/qchat<br/>XGBoost + RF"]
    API --> M["/asd-motion<br/>MediaPipe → ST-GCN"]
    API --> F["/ferac<br/>ConvNeXt-Small"]
    API --> A["/avasd<br/>CLIP + Whisper + E5 ensemble"]
    A --> J[(Async job store)]
```

**Design decisions**

| Decision | Why |
|---|---|
| Unified server *and* one standalone server per model | TensorFlow, PyTorch and MediaPipe in one process cause native runtime collisions on some hosts; standalone mode isolates them. |
| Blocking inference runs in the thread pool | One slow video request doesn't stall the other endpoints. |
| Async job API for AV-ASD (`/analyze/start` + polling) | Inference can take minutes on CPU, longer than mobile HTTP timeouts. |
| GPU lock on AV-ASD, `--workers 1` | Fits ~6 GB VRAM; CUDA contexts don't share well across workers. |
| Lazy-load AV-ASD | Heaviest stack (3 foundation models + 12 checkpoints); keeps startup fast. |
| Self-healing supervisor (`run_server.py`) | Restarts uvicorn after native crashes on Windows hosts. |

## Models

| Endpoint | Model | Input | Output |
|---|---|---|---|
| `/graphomotor` | MobileNetV2-based CNN + test-time augmentation | Handwriting image | Dysgraphia likelihood + confidence |
| `/qchat` | XGBoost + Random Forest ensemble | Q-CHAT-10 answers + demographics | ASD-traits risk level |
| `/asd-motion` | ST-GCN on MediaPipe skeletons | Activity video (11 activities) | Per-activity and session report |
| `/ferac` | ConvNeXt-Small + MediaPipe face pipeline | Camera frame | Emotion label, temporally smoothed per session |
| `/avasd` | CLIP + Whisper + E5, v19/v18 cross-ensemble | ~30 s clip | 10 behaviour probabilities (test F1 ≈ 0.524) |

## Key features

- Five models across vision, audio, language and tabular data behind one REST API
- Session-based facial expression endpoint with temporal smoothing for live camera feeds
- Full-session movement report across 11 activities
- Interactive Swagger docs at `/docs`
- CPU fallback when no GPU is present

## Setup

```bash
git clone https://github.com/Matthew-Mokhles/neurosense_backend
cd neurosense_backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements_ferac.txt
```

Model weights are gitignored; the expected paths are listed in [docs/API.md](docs/API.md#4-place-model-artifacts). Requires `ffmpeg` on PATH.

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
# → http://localhost:8000/docs
```

## Example

```bash
curl -X POST http://localhost:8000/avasd/analyze/start -F "file=@clip.mp4"
# {"job_id": "..."}
curl http://localhost:8000/avasd/analyze/status/<job_id>
```

## Roadmap

- [ ] Docker image with weights pulled at build time
- [ ] Restrict CORS for production
- [ ] Unit tests for each router + CI

## Author

**Matthew Mokhles** · [LinkedIn](https://www.linkedin.com/in/matthew-mokhles-b31779269/) · matthewmokhles@gmail.com

## License

[MIT](LICENSE)
