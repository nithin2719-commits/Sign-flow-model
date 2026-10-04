<div align="center">

<img src="assets/banner.png" alt="SignFlow API — real-time ASL recognition" width="100%">

<br>

[![fastapi](https://img.shields.io/badge/FastAPI-service-2a2350?style=flat-square&logo=fastapi&logoColor=white)](app/main.py)
[![pytorch](https://img.shields.io/badge/PyTorch-26.4M%20params-2a2350?style=flat-square&logo=pytorch&logoColor=white)](app/model/architecture.py)
[![signs](https://img.shields.io/badge/vocabulary-58%20signs-2a2350?style=flat-square)](models/class_map.json)
[![accuracy](https://img.shields.io/badge/val%20accuracy-94.9%25-2a2350?style=flat-square)](#the-model)
[![docker](https://img.shields.io/badge/deploy-Docker%20%C2%B7%20Render-2a2350?style=flat-square&logo=docker&logoColor=white)](render.yaml)

**American Sign Language recognition as an API, with a web client that runs in any browser.**

[Screenshots](#screenshots) · [Quick start](#quick-start) · [Web client](#web-client) · [API](#api) · [The model](#the-model) · [Deploy](#deploy)

</div>

---

SignFlow recognises 58 everyday ASL signs (*hello, thank you, help, mom, water, eat…*) from
**body landmarks rather than raw video**. The browser, or the bundled Python client, runs
MediaPipe locally and sends only 92 tracked points per frame to this server. A
multi-stream transformer turns that sequence into a sign in about 30 ms on a CPU.

Because video never leaves the device, the server is small, cheap to host, and private by design.

## Screenshots

<img src="assets/web-client.png" alt="SignFlow web client recognising the sign DRINK at 94% from a replayed clip, with top-5 scores and a sentence being built" width="100%">

<p align="center"><sub><b>Web client.</b> A recorded “drink” clip recognised at 94%. Lips, hands and upper body are drawn live, and confirmed signs build a sentence.</sub></p>

<table>
<tr>
<td width="50%"><img src="assets/replay-hello.png" alt="The sign HELLO recognised at 93%"></td>
<td width="50%"><img src="assets/api.png" alt="curl calls to /health, /model/info and /predict"></td>
</tr>
<tr>
<td align="center"><sub><b>HELLO, 93%.</b> Top-5 scores update every third frame.</sub></td>
<td align="center"><sub><b>The API.</b> Health, model metadata and a real prediction.</sub></td>
</tr>
<tr>
<td width="50%"><img src="assets/sentence.png" alt="A finished sentence: hello mom please drink"></td>
<td width="50%"><img src="assets/camera.png" alt="Live camera mode before the camera starts"></td>
</tr>
<tr>
<td align="center"><sub><b>Sentence mode.</b> “hello mom please drink”, read aloud with <i>Speak</i>.</sub></td>
<td align="center"><sub><b>Live camera.</b> MediaPipe loads in the browser; nothing but landmarks is uploaded.</sub></td>
</tr>
</table>

## Quick start

```bash
git clone https://github.com/nithin2719-commits/Sign-flow-model.git
cd Sign-flow-model
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The trained weights are too large for this repository. They live in
[`signflow-`](https://github.com/nithin2719-commits/signflow-) (Git LFS):

```bash
git lfs install
git clone https://github.com/nithin2719-commits/signflow-.git /tmp/signflow
cp /tmp/signflow/models/best_model.pth models/
```

Then start the server and open the web client:

```bash
uvicorn app.main:app --port 8000
# → http://localhost:8000        web client
# → http://localhost:8000/docs   interactive API docs
```

## Web client

Served at `/` straight from [`app/static/`](app/static). It has no build step and no framework.

| | |
|---|---|
| **Live camera** | MediaPipe Tasks (hands, pose, face) runs in the browser via WebAssembly and the GPU. Each frame becomes the same 92-point layout the model was trained on. |
| **Replay a recorded sign** | Plays real validation clips (hello, please, yes, no, drink, water, mom, dad) through the exact same pipeline, so you can try it without a camera. **Play a sentence** chains several of them. |
| **Sentence builder** | Hold a sign for 8 frames to confirm it, drop your hands to add it. *Undo*, *Clear* and *Speak* (text-to-speech). |
| **Live stats** | API status, model accuracy, FPS, buffer size, model and round-trip latency, and the 58-sign vocabulary with the current sign highlighted. |

Point the page at a remote server with a query parameter:
`http://localhost:8000/?api=https://your-app.onrender.com` (CORS is open by default).

### Python client

[`client.py`](client.py) does the same from a desktop window with OpenCV. It also needs
`opencv-python`, `mediapipe` and `requests`, plus the three `.task` files from the
`signflow-` repository's `mediapipe_models/` folder:

```bash
pip install opencv-python mediapipe requests
cp -r /tmp/signflow/mediapipe_models .
python client.py --server http://localhost:8000
```

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | `status`, `model_loaded`, `device` |
| `GET` | `/model/info` | class names, validation accuracy, architecture, input shape |
| `POST` | `/predict` | body `{"landmarks": [[[x, y, z] × 92] × frames], "top_k": 5}` → `sign`, `confidence`, `top_k`, `num_frames`, `processing_time_ms` |
| `GET` | `/` | the web client |

At least 5 frames with landmarks are required; longer sequences are evenly downsampled to 64.

**Landmark layout (92 × 3 per frame)**

| Rows | Source | Points |
|---|---|---|
| 0 – 39 | Face mesh | 40 lip landmarks |
| 40 – 60 | Hand | left hand, 21 points |
| 61 – 81 | Hand | right hand, 21 points |
| 82 – 91 | Pose | nose, shoulders, elbows, wrists, hips, left knee |

Missing parts are sent as zeros. Coordinates are MediaPipe's normalised image coordinates.

## The model

A multi-stream landmark transformer ([`app/model/architecture.py`](app/model/architecture.py)):
lips, each hand and the pose are embedded separately, fused with learned weights, and passed
through 8 transformer blocks (512 units, 8 heads) over up to 64 frames.

| | |
|---|---|
| Parameters | 26.4 M |
| Vocabulary | 58 signs ([`models/class_map.json`](models/class_map.json)) |
| Validation accuracy | 94.86 % |
| CPU latency | ~25–30 ms per prediction |

## Deploy

```bash
docker build -t signflow-api .
docker run -p 8000:8000 signflow-api
```

[`render.yaml`](render.yaml) deploys the same image to Render. Settings come from environment
variables prefixed `SIGNFLOW_` (see [`.env.example`](.env.example)): model and class-map paths,
`DEVICE`, `CORS_ORIGINS`, `LOG_LEVEL`.

## Project layout

```
app/
  main.py               FastAPI app, routes and the web client mount
  api/routes/           health · model_info · predict
  core/model_manager.py loads the checkpoint, runs inference, formats top-k
  model/                architecture, constants, inference, post-processing
  static/               web client (index.html · app.js · style.css) and sample clips
client.py               desktop client (OpenCV + MediaPipe)
Dockerfile · render.yaml
```

## Credits

The replay clips in `app/static/samples/` are validation recordings from the
[Google Isolated Sign Language Recognition](https://www.kaggle.com/competitions/asl-signs)
dataset on Kaggle.
