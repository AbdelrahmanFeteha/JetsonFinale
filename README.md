# Jetson Crack Inspection Client

Autonomous multi-modal crack detection pipeline running on an **NVIDIA Jetson Orin Nano**. A CSI camera captures surface images for visual crack analysis; a USB microphone records impact-hammer strikes for acoustic crack classification. Results are sent to a Flask ground station over Wi-Fi and saved locally to SQLite as a backup.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Repository Structure](#2-repository-structure)
3. [ML Models](#3-ml-models)
   - 3.1 [Visual Classifier — MobileNetV3-Small](#31-visual-classifier--mobilenetv3-small)
   - 3.2 [Visual Segmenter — MobileNetV3-UNet](#32-visual-segmenter--mobilenetv3-unet)
   - 3.3 [Acoustic Classifier — 1D CNN](#33-acoustic-classifier--1d-cnn)
4. [Inspection Pipeline](#4-inspection-pipeline)
   - 4.1 [Command Flow](#41-command-flow)
   - 4.2 [Visual Pipeline Detail](#42-visual-pipeline-detail)
   - 4.3 [Acoustic Pipeline Detail](#43-acoustic-pipeline-detail)
   - 4.4 [Simulation Mode](#44-simulation-mode)
5. [Ground Station Interface](#5-ground-station-interface)
   - 5.1 [REST API](#51-rest-api)
   - 5.2 [Local SQLite Backup](#52-local-sqlite-backup)
6. [Module Reference](#6-module-reference)
7. [Performance](#7-performance)
8. [Setup and Usage](#8-setup-and-usage)
   - 8.1 [Dependencies](#81-dependencies)
   - 8.2 [Step 1 — Focus Calibration](#82-step-1--focus-calibration)
   - 8.3 [Step 2 — Microphone Setup](#83-step-2--microphone-setup)
   - 8.4 [Step 3 — Run the Agent](#84-step-3--run-the-agent)
   - 8.5 [All CLI Flags](#85-all-cli-flags)
   - 8.6 [Test and Simulation Modes](#86-test-and-simulation-modes)
   - 8.7 [Browsing the Local Database](#87-browsing-the-local-database)

---

## 1. System Overview

When the operator triggers an inspection from the ground station, the Jetson runs the following sequence automatically:

```
1. Capture camera frame
2. Run visual classifier  →  crack detected?
3. If yes: run segmenter  →  pixel mask  →  crack geometry + severity score
4. Record audio (impact-hammer strike)
5. Trim mic startup noise, then run 1D CNN  →  acoustic crack verdict
6. Generate mel spectrogram from audio
7. Assemble JSON payload  →  POST to ground station
8. Save full result to local SQLite (sent=1 if POST succeeded, sent=0 if not)
```

**Two independent verdicts are produced per inspection:**
- **Acoustic** (1D CNN on raw waveform) → top-level `has_crack` + `confidence`
- **Visual** (MobileNetV3classifier + segmenter) → nested under `visual{}`

If audio is unavailable, the visual result is promoted to top-level. Both always run.

---

## 2. Repository Structure

```
JetsonFinale/
│
├── jetson_agent.py                  # Entry point — calls inspection.agent.main()
├── api.py                           # HTTP client: get_command(), post_inspection()
├── Focuser.py                       # Arducam I2C focuser driver (vendor-supplied)
├── inspections_local.db             # Local SQLite backup (auto-created on first run)
│
├── inspection/
│   ├── agent.py                     # Main loop: polling, payload assembly, DB save
│   ├── local_db.py                  # SQLite schema + save_inspection()
│   ├── camera.py                    # GStreamer pipeline + frame capture
│   ├── models.py                    # Model loading + image transforms
│   ├── inference.py                 # Visual pipeline: classify → segment → geometry
│   ├── geometry.py                  # Skeletonization, crack geometry, severity scoring
│   ├── segmentation.py              # MobileNetV3-UNet architecture + training script
│   ├── audio.py                     # Audio recording, WAV trimming, mel spectrogram
│   └── audio_inference.py           # 1D CNN architecture + acoustic inference
│
├── models/
│   ├── best_classification_model.pth   # Visual classifier weights
│   ├── best_segmentation_model.pth     # Visual segmenter weights
│   └── best_audio_model.pt             # Acoustic 1D CNN weights
│
├── tools/
│   ├── AudioTest.py                 # USB mic test (listing + capture + playback)
│   └── CalibrationPreview/
│       ├── FocuserExample.py        # Live focus calibration tool — run this first
│       └── JetsonCamera.py          # GStreamer helper used by FocuserExample
│
├── Samples/                         # Pre-stored files for simulation mode
│   ├── CrackedSamplePicture.png
│   ├── CrackedSampleAudio.wav
│   ├── IntactSampleImage.jpg
│   └── IntactSampleAudio.wav
│
└── assets/
    └── debug.jpg                    # Last captured frame (written when --send-image is on)
```

---

## 3. ML Models

### 3.1 Visual Classifier — MobileNetV3-Small

**What it receives:**
A single camera frame, resized to **224×224 RGB**, normalised with ImageNet mean/std (`[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`). Converted to a `(1, 3, 224, 224)` float32 tensor.

**What it outputs:**
A single logit. Because training convention encodes P(no-crack), crack probability is:
```
P(crack) = 1 − sigmoid(logit)
```

**Decision:**
If `P(crack) ≥ --class-threshold` (default 0.50) → crack detected → segmenter runs.
If below threshold → no crack → segmenter is skipped entirely.

**Confidence sent to GS** = P(winning class):
```
confidence = P(crack)      if crack detected
           = 1 − P(crack)  if no crack
```

| Property | Value |
|---|---|
| Architecture | MobileNetV3-Small (torchvision) + single linear output head |
| Pre-training | ImageNet |
| Input tensor | `(1, 3, 224, 224)` float32, ImageNet normalised |
| Output | Single logit |
| Weights | `models/best_classification_model.pth` |

---

### 3.2 Visual Segmenter — MobileNetV3-UNet

**What it receives:**
The same camera frame, resized to **256×256 RGB**, ImageNet normalised. Shape: `(1, 3, 256, 256)` float32 tensor. Only called when the classifier fires.

**What it outputs:**
A `(1, 1, 256, 256)` probability map. After sigmoid + threshold (default 0.30), this becomes a binary mask. The mask is upsampled back to the original frame resolution via `cv2.resize`.

A minimum area filter (`--min-mask-area`, default 150 px) rejects small noise hits even if the classifier fired.

**What happens with the mask:**
The binary mask is skeletonized (`skimage.morphology.skeletonize`) to extract the crack's medial axis. From the skeleton:
- `length_px` — total skeleton pixel count
- `avg_width_px` / `max_width_px` — Euclidean distance transform at each skeleton point × 2
- `branch_points` — skeleton pixels with ≥ 3 neighbours (crack network complexity)

These feed into a severity score (weighted sum, clamped 0–1). The score is computed locally but **not sent to the ground station**.

| Property | Value |
|---|---|
| Architecture | MobileNetV3-Small encoder + UNet decoder (bilinear upsampling + skip connections) |
| Input tensor | `(1, 3, 256, 256)` float32, ImageNet normalised |
| Output | `(1, 1, 256, 256)` probability map |
| Weights | `models/best_segmentation_model.pth` |
| Training script | `inspection/segmentation.py` |

---

### 3.3 Acoustic Classifier — 1D CNN

**What it receives:**
Raw audio waveform samples — **no hand-crafted features, no spectrogram**. The pipeline:

1. `arecord` records at **48 kHz stereo S16_LE** for `--audio-duration` seconds (default 1s)
2. The first **0.20s is trimmed** from the WAV file to remove the mic startup pop
3. `librosa.load(sr=22050, mono=True)` resamples to **22,050 Hz mono float32** (range −1 to 1)
4. The signal is split into non-overlapping **4,410-sample chunks (0.20s each)** — matching exactly what the model was trained on
5. Each chunk becomes one row: tensor shape **`(N, 1, 4410)`** float32

**What it outputs:**
`(N, 2)` logits per chunk — class 0 = Cracked, class 1 = Intact.

**Decision:**
Softmax is applied to all chunks. **Majority vote** across chunks → final `has_crack`. Confidence = mean softmax P(winning class) across all chunks. This makes the result robust to silent or noisy chunks — only chunks containing the actual impact drive the vote.

**Dominant frequency:**
FFT on the full signal (DC bin skipped) → Hz of the peak magnitude bin.

| Property | Value |
|---|---|
| Architecture | 4× Conv1d blocks (32→64→128→256 channels) + Global Avg Pool + MLP head |
| Input tensor | `(N, 1, 4410)` float32 — raw 22,050 Hz mono waveform chunks |
| Output | `(N, 2)` logits — class 0 = Cracked, class 1 = Intact |
| Parameters | ~478 K |
| Training data | ImpactSounding dataset: 1,800 cracked + 8,236 intact 0.20s hammer-strike WAVs |
| Reported accuracy | 99.75% test accuracy · 99.31% F1 (Cracked class) |
| Weights | `models/best_audio_model.pt` |
| Reference | Alhebrawi et al., 2023 |

**Architecture detail:**
```
Input: (N, 1, 4410)
  Conv1d(1→32,   k=64, s=4, p=32) → BN → ReLU
  Conv1d(32→64,  k=32, s=2, p=16) → BN → ReLU
  Conv1d(64→128, k=16, s=2, p=8)  → BN → ReLU
  Conv1d(128→256, k=8, s=2, p=4)  → BN → ReLU
  AdaptiveAvgPool1d(1)
  Linear(256→64) → ReLU → Dropout(0.3)
  Linear(64→2)
Output: (N, 2) logits
```

---

## 4. Inspection Pipeline

### 4.1 Command Flow

```
GET /command  →  cmd_type = "begin_inspection"
        │
        ├─ Acquire frame
        │   ├── Live:       grab_stable_frame()
        │   ├── --test:     cv2.imread(test_image)
        │   └── Simulation: cv2.imread(Samples/...)
        │
        ├─ Visual inference
        │   ├── CLS_TF(frame) → classifier → P(crack)
        │   └── if P(crack) ≥ threshold:
        │       └── SEG_TF(frame) → segmenter → mask → skeleton → geometry
        │
        ├─ Acquire + process audio
        │   ├── Live:       arecord → trim 0.20s → process_wav()
        │   └── Simulation: load Samples/...Audio.wav → process_wav()
        │       ├── base64-encode raw WAV → "audio"
        │       ├── mel spectrogram → "spectrogram"
        │       └── 1D CNN → has_crack, confidence, dominant_frequency_hz
        │
        ├─ Assemble payload
        │   ├── top-level: has_crack/confidence/dominant_frequency_hz  ← audio CNN
        │   ├── fallback:  visual values if audio unavailable
        │   └── visual{}, audio, spectrogram
        │
        ├─ POST /inspection → ground station
        │   ├── success → save locally with sent=1
        │   └── failure → save locally with sent=0
```

### 4.2 Visual Pipeline Detail

```
BGR frame (camera)
    │
    ▼
CLS_TF: resize 224×224 → ToTensor → ImageNet normalise
    │
    ▼
MobileNetV3-Small classifier
    │
    ▼
P(crack) = 1 − sigmoid(logit)
    │
    ├── P(crack) < threshold  →  has_crack=False, skip segmentation
    │
    └── P(crack) ≥ threshold  →  has_crack=True
            │
            ▼
        SEG_TF: resize 256×256 → ToTensor → ImageNet normalise
            │
            ▼
        MobileNetV3-UNet segmenter
            │
            ▼
        sigmoid → binarize at seg_threshold → resize to original resolution
            │
            ▼
        if mask_area < min_mask_area → discard (treat as no crack)
            │
            ▼
        skeletonize → length_px, avg_width_px, max_width_px, branch_points
            │
            ▼
        severity_score (weighted sum, 0–1) — computed locally, not sent to GS
```

### 4.3 Acoustic Pipeline Detail

```
arecord (48kHz, stereo, S16_LE, duration seconds)
    │
    ▼
trim_wav: remove first 0.20s from WAV file (mic startup pop)
    │
    ├──► base64-encode raw WAV bytes  →  "audio" field
    │
    ├──► librosa.load(sr=None, mono=True)
    │        │
    │        ▼
    │    mel spectrogram (128 bands, fmax=sr/2)
    │        │
    │        ▼
    │    power_to_db → render PNG via matplotlib Agg → base64  →  "spectrogram" field
    │
    └──► librosa.load(sr=22050, mono=True)
             │
             ▼
         segment into 4410-sample chunks  →  tensor (N, 1, 4410)
             │
             ▼
         CNN1D forward pass  →  softmax  →  majority vote
             │
             ▼
         has_crack, confidence, dominant_frequency_hz
```

### 4.4 Simulation Mode

Triggered by the ground station sending `simulate_cracked` or `simulate_intact`. The agent loads from `Samples/` instead of the live camera and mic. The full ML pipeline, payload, POST, and local DB save are identical to a live inspection — the GS cannot tell the difference.

---

## 5. Ground Station Interface

### 5.1 REST API

**`GET /command`** — polled every 250 ms (configurable via `--poll`)

```json
{ "command": { "type": "begin_inspection" } }
```

| `type` | Behaviour |
|---|---|
| `none` | Idle — poll again |
| `begin_inspection` | Full live inspection |
| `simulate_cracked` | Full pipeline using cracked sample files |
| `simulate_intact` | Full pipeline using intact sample files |

---

**`POST /inspection`** — payload shape:

```json
{
  "inspection_id":         "insp_1744484000000",
  "timestamp":             "2026-04-12T14:32:00+00:00",
  "height_cm":             120.0,

  "has_crack":             true,
  "confidence":            0.94,
  "dominant_frequency_hz": 3200.5,

  "audio":       "<base64 WAV>",
  "spectrogram": "<base64 PNG>",

  "visual": {
    "has_crack":         true,
    "confidence":        0.91,
    "severity_score":    0.42,
    "crack_geometry": {
      "mask_area_px":  1840,
      "length_px":     312,
      "avg_width_px":  5.8,
      "max_width_px":  11.2,
      "branch_points": 3
    },
    "inference_seconds": 0.34,
    "image": "<base64 JPEG>"
  }
}
```

**Field rules:**
- Top-level `has_crack` / `confidence` / `dominant_frequency_hz` come from the **audio 1D CNN**. Falls back to visual model values if audio is unavailable (`dominant_frequency_hz` becomes `null`).
- `confidence` always = **P(winning class)** regardless of which class won.
- `visual.severity_score` and all `visual.crack_geometry` fields are `null` when `visual.has_crack` is `false`.
- `audio`, `spectrogram`, and `visual.image` are only present when their respective flags are enabled.
- `visual.severity_level` is computed locally but **not included** in the payload — the GS does not expect it.

---

### 5.2 Local SQLite Backup

Every inspection is saved to `inspections_local.db` (repo root) immediately after the POST attempt. `sent=1` = GS received it. `sent=0` = POST failed, data preserved locally.

**Schema:**

```
inspections
  inspection_id, timestamp, height_cm, has_crack, confidence,
  dominant_frequency_hz, created_at, sent

acoustic_results  (1:1 → inspections)
  inspection_id, has_crack, confidence, dominant_frequency_hz,
  audio (base64), spectrogram (base64)

visual_results  (1:1 → inspections)
  inspection_id, has_crack, confidence, severity_score,
  inference_seconds, image (base64)

crack_geometry  (1:0..1 → visual_results)
  visual_result_id, mask_area_px, length_px, avg_width_px,
  max_width_px, branch_points
```

**Useful queries:**
```sql
SELECT * FROM inspections WHERE sent = 0;        -- failed sends
SELECT COUNT(*) FROM inspections;                -- total inspections
SELECT * FROM inspections ORDER BY created_at DESC LIMIT 10;  -- latest 10
```

---

## 6. Module Reference

#### `api.py`
| Function | Description |
|---|---|
| `get_command(api_base)` | `GET /command` → current pending command |
| `post_inspection(api_base, payload)` | `POST /inspection` → submits full JSON result |

#### `inspection/local_db.py`
| Function | Description |
|---|---|
| `init_db(db_path)` | Creates tables if not exist, returns open connection. Called once at startup |
| `save_inspection(conn, payload, sent)` | Inserts full inspection across all four tables in one transaction |

#### `inspection/camera.py`
| Function | Description |
|---|---|
| `gstreamer_pipeline(...)` | Builds GStreamer string: `nvarguscamerasrc` → NVMM → NV12 → `nvvidconv` → BGR |
| `open_camera(...)` | Opens pipeline via `cv2.VideoCapture(CAP_GSTREAMER)` |
| `grab_stable_frame(cap, warm_frames)` | Discards `warm_frames` frames for exposure settle, returns BGR array |

#### `inspection/models.py`
| Object / Function | Description |
|---|---|
| `CLS_TF` | Classifier transform: resize 224×224, ToTensor, ImageNet normalise |
| `SEG_TF` | Segmenter transform: resize 256×256, ToTensor, ImageNet normalise |
| `load_segmentation_model(path, device)` | Loads `MobileNetV3UNet` weights, sets eval mode |
| `build_classification_model(device)` | MobileNetV3-Small with single-output head |
| `load_classification_weights(model, path, device)` | Loads classifier weights into model |

#### `inspection/inference.py`
| Function | Description |
|---|---|
| `infer_frame(frame_bgr, ...)` | Full visual pipeline. Returns `(prob_crack, has_crack, sev_score, sev_level, features, mask_area, mask)` |
| `bgr_to_base64_jpeg(frame_bgr, quality)` | Encodes BGR frame as JPEG, returns base64 string |

#### `inspection/audio.py`
| Function | Description |
|---|---|
| `record_audio_wav(device, duration, path)` | `arecord` at 48kHz stereo S16_LE → WAV file |
| `trim_wav(wav_path, trim_seconds)` | Rewrites WAV in-place removing first N seconds (used to strip mic startup pop) |
| `wav_to_spectrogram_b64(wav_path)` | 128-band mel spectrogram → dB → PNG → base64 (no disk write) |

#### `inspection/audio_inference.py`
| Function | Description |
|---|---|
| `run_crack_detection(wav_path, weights_path)` | Loads at 22050 Hz mono → chunks → CNN forward pass → majority vote → `{has_crack, confidence, dominant_frequency_hz}` |
| `_load_model(weights_path)` | Loads and caches CNN1D weights — disk read happens once per process |

---

## 7. Performance

### Latency

| Stage | Typical time |
|---|---|
| Frame capture | ~33 ms (1 frame @ 30 fps) |
| Visual classifier | ~25–50 ms CPU · ~8–15 ms CUDA |
| Visual segmenter | ~60–120 ms CPU · ~20–40 ms CUDA |
| Skeletonization + geometry | ~5–15 ms |
| Audio recording (1s default) | ~1,000 ms (real-time, blocking) |
| librosa resample + chunking | ~50–100 ms |
| 1D CNN forward pass | ~20–50 ms CPU |
| FFT + spectrogram | ~100–200 ms |
| Local SQLite write | < 5 ms |

Total per inspection (with audio): ~1.5–2.5 s. Visual inference time is reported as `visual.inference_seconds` in every payload.

### Model Accuracy

| Model | Accuracy | F1 (Cracked) |
|---|---|---|
| MobileNetV3-Small classifier | — | — |
| MobileNetV3-UNet segmenter | — | — |
| 1D CNN (ImpactSounding dataset) | 99.75% | 99.31% |

> Acoustic accuracy figures are from the ImpactSounding benchmark. Real-world performance varies with different concrete, microphone, and environment. Majority-vote inference handles noisy/silent chunks gracefully.

### Confidence Semantics

Both models report `confidence` as **P(winning class)** — not specifically crack probability. A highly confident "no crack" sends `confidence: 0.97`, not `0.03`. The GS displays this as "97% confidence in result."

---

## 8. Setup and Usage

### 8.1 Dependencies

**System packages:**
```bash
sudo apt-get install alsa-utils python3-opencv sqlitebrowser
```

**Python packages:**
```bash
pip3 install torch torchvision pillow scikit-image numpy requests librosa matplotlib
```

`sqlite3` and `wave` are part of Python's standard library — no install needed.
OpenCV must include GStreamer + NVMM support (included in JetPack).

---

### 8.2 Step 1 — Focus Calibration

> **Do this before the first flight.** You are finding the `--focus` value that gives the sharpest image at your target inspection distance, then hardcoding it into the run command.

Run the interactive calibration tool:

```bash
cd tools/CalibrationPreview
python3 FocuserExample.py -i 9
```

A live camera preview opens. Use the keyboard to adjust focus until the concrete surface looks sharp:

| Key | Action |
|---|---|
| `↑` | Increase focus by 50 |
| `↓` | Decrease focus by 50 |
| `c` | Save a snapshot to `image<n>.jpg` |
| `r` | Reset focus to 0 |
| `q` | Quit |

**Note the focus value shown on screen when the image is sharpest.** This is the number you will pass to `--focus` when running the agent. For example, if focus 400 gives the sharpest image, your run command will include `--focus 400`.

Focus range is 0–1000. The saved snapshots in `assets/` let you compare values side by side.

---

### 8.3 Step 2 — Microphone Setup

List ALSA capture devices to confirm the USB mic card number:

```bash
python3 tools/AudioTest.py --list
```

The USB microphone should appear as `hw:0,0` (card 0, device 0). If it shows up on a different card (e.g. card 2), use `--audio-device hw:2,0` when running the agent.

Test that capture and playback work:
```bash
python3 tools/AudioTest.py --duration 3 --playback
```

---

### 8.4 Step 3 — Run the Agent

Replace `--focus` with the value you found in Step 1, and `--api-base` with your ground station IP:

```bash
python3 jetson_agent.py \
  --api-base http://192.168.31.148:5000 \
  --sensor-id 0 \
  --width 960 \
  --height 540 \
  --fr 30 \
  --focus 400 \
  --send-image \
  --send-audio
```

Or set the GS URL as an environment variable to keep the command shorter:

```bash
export GS_API_BASE="http://192.168.31.148:5000"
python3 jetson_agent.py --focus 400 --send-image --send-audio
```

On startup you should see:
```
[INFO] API_BASE  = http://192.168.31.148:5000
[INFO] device    = cuda
[INFO] Local SQLite DB: .../inspections_local.db
[INFO] Visual models loaded.
[INFO] Camera streaming OK.
[INFO] Focus set to 400 on I2C bus 9
```

When an inspection runs:
```
[OK]    id=insp_... audio_crack=False conf=0.97 visual_crack=False conf=0.94 time=0.31s
[LOCAL] Saved id=insp_... sent=True
```

If the ground station is unreachable:
```
[WARN]  POST to GS failed (saved locally): ...
[LOCAL] Saved id=insp_... sent=False
```

---

### 8.5 All CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--api-base` | `$GS_API_BASE` | Ground station base URL (required) |
| `--poll` | `0.25` | Command polling interval in seconds |
| `--sensor-id` | `0` | CSI camera sensor ID |
| `--width` | `960` | Capture width in pixels |
| `--height` | `540` | Capture height in pixels |
| `--fr` | `30` | Camera framerate |
| `--flip` | `0` | GStreamer flip method (0–7) |
| `--warm-frames` | `10` | Frames discarded before capture (exposure settle) |
| `--focus` | `400` | **Focus value from calibration (0–1000)** |
| `--i2c-bus` | `9` | I2C bus for Arducam focuser |
| `--device` | auto | `cpu` or `cuda` (auto-detected) |
| `--seg-model` | `models/best_segmentation_model.pth` | Segmentation weights path |
| `--class-model` | `models/best_classification_model.pth` | Classification weights path |
| `--audio-model` | `models/best_audio_model.pt` | 1D CNN weights path |
| `--seg-threshold` | `0.30` | Segmentation mask binarization threshold |
| `--class-threshold` | `0.50` | Minimum P(crack) to trigger segmentation |
| `--min-mask-area` | `150` | Minimum crack pixels to accept as a detection |
| `--height-cm` | `0.0` | Drone flight height passed to backend |
| `--send-image` | off | Include base64 annotated JPEG in payload |
| `--jpeg-quality` | `85` | JPEG compression quality (1–100) |
| `--send-audio` | off | Record audio, run 1D CNN, include WAV + spectrogram |
| `--audio-device` | `hw:0,0` | ALSA capture device (see Step 2) |
| `--audio-duration` | `1` | Recording length in seconds (first 0.20s is trimmed) |
| `--test` | off | Use a static image instead of the live camera |
| `--test-image` | `assets/SampleImage.png` | Image path for `--test` mode |

---

### 8.6 Test and Simulation Modes

**`--test` flag** — skips camera and focuser init entirely. Uses a static image on every trigger. Useful for testing the visual pipeline or ground station connection without a drone.

```bash
python3 jetson_agent.py --api-base http://192.168.31.148:5000 --test --send-image --send-audio
```

**Simulation commands** (`simulate_cracked` / `simulate_intact`) — sent from the ground station UI. No flags needed on the Jetson. Loads pre-stored files from `Samples/` and runs the full pipeline identically to a live inspection.

---

### 8.7 Browsing the Local Database

The file `inspections_local.db` is created automatically in the repo root on first run.

Open it visually:
```bash
sqlitebrowser inspections_local.db
```

Useful queries:

```sql
-- All inspections that failed to reach the ground station
SELECT * FROM inspections WHERE sent = 0;

-- Latest 10 inspections
SELECT * FROM inspections ORDER BY created_at DESC LIMIT 10;

-- Inspections where a crack was detected
SELECT * FROM inspections WHERE has_crack = 1;

-- Full details for one inspection
SELECT i.*, v.severity_score, g.length_px, g.branch_points
FROM inspections i
JOIN visual_results v ON v.inspection_id = i.inspection_id
LEFT JOIN crack_geometry g ON g.visual_result_id = v.id
WHERE i.inspection_id = 'insp_XXXXX';
```

The `-shm` and `-wal` files that appear alongside the DB are normal SQLite WAL-mode working files and can be ignored.
