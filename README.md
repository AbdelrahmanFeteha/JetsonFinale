# Drone-Based Concrete Crack Inspection System — Jetson Client

An autonomous, multi-modal crack detection pipeline running on an NVIDIA Jetson Orin Nano. The system fuses visual and acoustic signals: a CSI camera captures surface images for visual crack analysis, and a USB microphone records impact-hammer audio for acoustic crack classification. Results are transmitted in real time to a Flask ground station over a local Wi-Fi network.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Repository Structure](#2-repository-structure)
3. [Software Implementation](#3-software-implementation)
   - 3.1 [Entities](#31-entities)
   - 3.2 [Functions and Modules](#32-functions-and-modules)
   - 3.3 [Interfaces](#33-interfaces)
   - 3.4 [Algorithms](#34-algorithms)
4. [ML Models](#4-ml-models)
   - 4.1 [Visual Classification — MobileNetV3-Small](#41-visual-classification--mobilenetv3-small)
   - 4.2 [Visual Segmentation — MobileNetV3-UNet](#42-visual-segmentation--mobilenetv3-unet)
   - 4.3 [Acoustic Classification — 1D CNN](#43-acoustic-classification--1d-cnn)
5. [Integration and Deployment](#5-integration-and-deployment)
   - 5.1 [Networking](#51-networking)
   - 5.2 [Hardware Embedding](#52-hardware-embedding)
   - 5.3 [Command Flow](#53-command-flow)
6. [Performance Analysis](#6-performance-analysis)
7. [Setup and Usage](#7-setup-and-usage)
   - 7.1 [Dependencies](#71-dependencies)
   - 7.2 [Focus Calibration](#72-focus-calibration)
   - 7.3 [Microphone Setup](#73-microphone-setup)
   - 7.4 [Running the Agent](#74-running-the-agent)
   - 7.5 [Test and Simulation Modes](#75-test-and-simulation-modes)

---

## 1. System Overview

The system is designed to assist drone-based structural inspection of concrete surfaces. When the ground station operator triggers an inspection, the Jetson simultaneously:

1. Captures a camera frame and runs two visual deep learning models (classifier + segmenter)
2. Records a short audio clip of an impact-hammer strike and runs an acoustic deep learning model
3. Computes crack geometry and severity from the segmentation mask
4. Generates a mel spectrogram from the recorded audio
5. Assembles a structured JSON payload and POSTs it to the ground station

Both modalities produce an independent `has_crack` verdict and a `confidence` score. The ground station receives and stores all results, and displays them on a real-time dashboard.

The pipeline is fully headless and designed to run autonomously on the embedded device with no operator interaction required after startup.

---

## 2. Repository Structure

```
JetsonFinale/
│
├── jetson_agent.py              # Entry point — thin launcher that calls inspection.agent.main()
├── api.py                       # HTTP client: get_command(), post_inspection(), post_telemetry()
├── Focuser.py                   # Arducam I2C focuser driver (vendor-supplied)
│
├── models/                      # Trained model weight files
│   ├── best_classification_model.pth   # MobileNetV3-Small classifier weights
│   ├── best_segmentation_model.pth     # MobileNetV3-UNet segmenter weights
│   └── best_audio_model.pt             # 1D CNN acoustic classifier weights
│
├── inspection/                  # Core inspection pipeline (Python package)
│   ├── __init__.py
│   ├── agent.py                 # Main polling loop, CLI argument parsing, payload assembly
│   ├── camera.py                # GStreamer pipeline builder and frame capture
│   ├── models.py                # Model loading and image pre-processing transforms
│   ├── segmentation.py          # MobileNetV3-UNet architecture + training script
│   ├── inference.py             # Visual inference: classify → segment → severity
│   ├── geometry.py              # Skeletonization, crack geometry, severity scoring
│   ├── audio.py                 # Audio capture (arecord) and mel spectrogram generation
│   └── audio_inference.py       # 1D CNN architecture and acoustic inference
│
├── tools/                       # Standalone diagnostic and calibration scripts
│   ├── AudioTest.py             # USB microphone capture test with optional playback
│   └── CalibrationPreview/
│       ├── FocuserExample.py    # Interactive focus calibration with live camera preview
│       └── JetsonCamera.py      # GStreamer camera helper used by FocuserExample
│
├── Samples/                     # Pre-stored reference files for simulation mode
│   ├── CrackedSamplePicture.png
│   ├── CrackedSampleAudio.wav
│   ├── IntactSampleImage.jpg
│   └── IntactSampleAudio.wav
│
└── assets/                      # Test images and debug output
    ├── image0.jpg               # Reference capture used during focus calibration
    └── debug.jpg                # Last captured frame written when --send-image is active
```

---

## 3. Software Implementation

### 3.1 Entities

The system is built around three logical entities:

#### Agent
The central controller (`inspection/agent.py`). Owns the polling loop, parses CLI arguments, coordinates all other components, and assembles the final payload. Stateful across inspections: it holds references to the loaded models, the open camera capture object, and the resolved model paths.

#### Ground Station
An external Flask server at `http://<GROUND_STATION_IP>:5000`. The agent treats it as two REST endpoints — a command source and a result sink. The agent never stores results locally; everything is POSTed immediately.

#### Inspection Record
The structured JSON payload produced by one inspection cycle. Contains:
- Top-level acoustic result (`has_crack`, `confidence`, `dominant_frequency_hz`) from the 1D CNN
- A `visual` sub-object with the image model's verdict, severity, crack geometry, and optionally the annotated JPEG
- Optionally the raw base64 WAV and mel spectrogram PNG

---

### 3.2 Functions and Modules

#### `api.py`
| Function | Signature | Description |
|---|---|---|
| `get_command` | `(api_base, timeout=3.0) → dict` | `GET /command` — returns the current pending command from the ground station |
| `post_inspection` | `(api_base, payload, timeout=10.0) → dict` | `POST /inspection` — submits the complete inspection JSON |
| `post_telemetry` | `(api_base, payload, timeout=3.0) → dict` | `POST /telemetry` — reserved for drone health/status data |

#### `inspection/camera.py`
| Function | Description |
|---|---|
| `gstreamer_pipeline(...)` | Builds the GStreamer pipeline string for `nvarguscamerasrc` with NVMM memory, NV12 format, hardware decode, and BGR output via `nvvidconv` |
| `open_camera(...)` | Opens the GStreamer pipeline via `cv2.VideoCapture` with `cv2.CAP_GSTREAMER` |
| `grab_stable_frame(cap, warm_frames)` | Discards `warm_frames` frames to allow auto-exposure and AWB to settle, returns the final frame as a BGR NumPy array |

#### `inspection/models.py`
| Function / Object | Description |
|---|---|
| `CLS_TF` | `torchvision.transforms` pipeline for the classifier: resize to 224×224, ToTensor, ImageNet normalisation |
| `SEG_TF` | Transform pipeline for the segmenter: resize to 256×256, ToTensor, ImageNet normalisation |
| `load_segmentation_model(path, device)` | Instantiates `MobileNetV3UNet`, loads state dict (with fallback for `{"model": ...}` checkpoints), sets eval mode |
| `build_classification_model(device)` | Instantiates `MobileNetV3-Small` with ImageNet weights and replaces the final linear layer with a single-output head |
| `load_classification_weights(model, path, device)` | Loads saved classifier weights into the pre-built model |

#### `inspection/inference.py`
| Function | Description |
|---|---|
| `infer_frame(frame_bgr, seg_model, cls_model, device, ...)` | Full visual pipeline: BGR→RGB→PIL, classifier forward pass, optional segmentation forward pass, severity analysis. Returns `(prob_crack, has_crack, sev_score, sev_level, features, mask_area, mask)` |
| `bgr_to_base64_jpeg(frame_bgr, quality)` | Encodes a BGR frame as JPEG using `cv2.imencode` and returns a base64 UTF-8 string |

#### `inspection/geometry.py`
| Function | Description |
|---|---|
| `extract_skeleton_features(mask_u8_255)` | Skeletonises the binary mask via `skimage.morphology.skeletonize`, computes crack length (skeleton pixel count), per-point width via the distance transform, and branch point count via a 3×3 neighbourhood filter. Returns `(length_px, avg_width_px, max_width_px, n_branches)` |
| `classify_severity(length_px, avg_width_px, max_width_px, n_branches, mask_area_px, W, H)` | Computes a normalised severity score as a weighted linear combination of four geometry metrics (see §3.4). Returns `(score, level)` where level is `"Minor"`, `"Moderate"`, or `"Severe"` |

#### `inspection/audio.py`
| Function | Description |
|---|---|
| `record_audio_wav(device, duration, output_path)` | Calls `arecord` via subprocess: 48 kHz, stereo, 16-bit PCM, WAV format. Returns `True` on success |
| `wav_to_spectrogram_b64(wav_path)` | Loads WAV with librosa, computes 128-band mel spectrogram, converts to dB scale, renders as an axis-free PNG via matplotlib `specshow`, returns base64 string |

#### `inspection/audio_inference.py`
| Function | Description |
|---|---|
| `run_crack_detection(wav_path, weights_path)` | Loads WAV at 22,050 Hz mono, segments into 4,410-sample chunks, runs all chunks through the 1D CNN in one batched forward pass, applies softmax, performs majority vote across chunks, computes FFT peak frequency. Returns `{has_crack, confidence, dominant_frequency_hz}` |
| `_load_model(weights_path)` | Loads and caches the CNN1D model in a module-level dict so weights are only read from disk once per process |

#### `inspection/agent.py` — key functions
| Function | Description |
|---|---|
| `parse_args()` | Defines and parses all CLI arguments via `argparse` |
| `resolve_model_path(arg_path, repo_root)` | Resolves a model path first relative to cwd, then relative to repo root; raises `SystemExit` with a clear message if not found |
| `process_wav(wav_path, audio_model_path)` | Given an existing WAV on disk: base64-encodes it, generates the spectrogram, runs the 1D CNN. Returns `{audio, spectrogram, cnn_result}`. Called directly by simulation branches |
| `collect_audio_payload(args, audio_model_path)` | Records a new WAV via the live mic into a temp file, then delegates to `process_wav`. Cleans up the temp file in a `finally` block |
| `main()` | Startup sequence (model loading, camera init, focuser), then the infinite polling loop |

---

### 3.3 Interfaces

#### Ground Station REST API

**`GET /command`**

Polled every 250 ms (configurable). Returns the current command.

```json
{ "command": { "type": "begin_inspection" } }
```

| `type` value | Behaviour |
|---|---|
| `none` | Idle — skip and poll again |
| `begin_inspection` | Run full inspection with live camera and microphone |
| `simulate_cracked` | Run full pipeline using `Samples/CrackedSamplePicture.png` and `Samples/CrackedSampleAudio.wav` |
| `simulate_intact` | Run full pipeline using `Samples/IntactSampleImage.jpg` and `Samples/IntactSampleAudio.wav` |

**`POST /inspection`** — `Content-Type: application/json`

Complete payload shape:

```json
{
  "inspection_id":         "insp_1744484000000",
  "timestamp":             "2026-04-12T14:32:00+00:00",
  "height_cm":             120.0,

  "has_crack":             true,
  "confidence":            0.94,
  "dominant_frequency_hz": 3200.5,

  "audio":       "<base64-encoded WAV>",
  "spectrogram": "<base64-encoded PNG>",

  "visual": {
    "has_crack":       true,
    "confidence":      0.91,
    "severity_score":  0.42,
    "severity_level":  "Moderate",
    "crack_geometry": {
      "mask_area_px":  1840,
      "length_px":     312,
      "avg_width_px":  5.8,
      "max_width_px":  11.2,
      "branch_points": 3
    },
    "inference_seconds": 0.34,
    "image": "<base64-encoded JPEG>"
  }
}
```

Field rules:
- Top-level `has_crack` / `confidence` / `dominant_frequency_hz` come from the **audio 1D CNN**. If audio is unavailable, these fall back to the visual model result (`dominant_frequency_hz` becomes `null`).
- `confidence` always reflects **P(winning class)** — i.e., how certain the model is in the result it gave, regardless of which class won. This is true for both the audio and visual models.
- `visual.severity_score`, `visual.severity_level`, and all fields inside `visual.crack_geometry` are `null` when `visual.has_crack` is `false`.
- `audio`, `spectrogram`, and `visual.image` are omitted when not enabled.

#### Hardware Interfaces

| Interface | Protocol | Details |
|---|---|---|
| Arducam CSI camera | GStreamer / V4L2 | `nvarguscamerasrc`, NVMM memory path, NV12 → BGRx → BGR via `nvvidconv` |
| Arducam focuser | I2C | Bus 9 on Jetson Orin Nano; controlled via `Focuser.py` (vendor driver). Sets `OPT_FOCUS` register (0–1000) |
| USB microphone | ALSA | Captured via `arecord`; device `hw:0,0` (card 0, device 0); 48 kHz, stereo, S16_LE PCM |
| Ground station | HTTP/1.1 over Wi-Fi | JSON over TCP; `requests` library with explicit timeouts |

---

### 3.4 Algorithms

#### Visual Classification
The classifier uses a pre-trained **MobileNetV3-Small** backbone (ImageNet weights). The final classifier layer is replaced with a single linear output (`in_features → 1`). The output is treated as a single logit:

```
P(crack) = 1 - sigmoid(logit)
```

(Training convention: the output encodes P(no-crack), so crack probability is its complement.) The threshold is configurable via `--class-threshold` (default 0.50). If `prob_crack < threshold`, segmentation is skipped entirely.

Confidence sent to the ground station is the **probability of the winning class**:
```
confidence = prob_crack        if has_crack
           = 1 - prob_crack    otherwise
```

#### Visual Segmentation
The segmentation model is a **MobileNetV3-UNet**: MobileNetV3-Small is used as an encoder (feature extractor), and a decoder with bilinear upsampling and skip connections reconstructs the spatial crack mask. The model outputs a single-channel probability map at 256×256. Binarization uses a configurable threshold (default 0.30). The mask is upsampled back to the original frame resolution via `cv2.resize`.

A minimum mask area filter (`--min-mask-area`, default 150 px) rejects small noise detections even if the classifier fired.

#### Crack Geometry Extraction (Skeletonization)
The binary mask is processed through `skimage.morphology.skeletonize` to extract the medial axis (1-pixel-wide skeleton). From the skeleton:

- **Length** (`length_px`): total number of non-zero skeleton pixels.
- **Width** (`avg_width_px`, `max_width_px`): at each skeleton point, the local half-width is the value of the Euclidean distance transform (`cv2.distanceTransform`) at that point. Full width = distance × 2.
- **Branch points** (`branch_points`): skeleton pixels with 3 or more neighbours in a 3×3 window (connectivity ≥ 3). Indicates crack network complexity.

#### Severity Scoring
A linear weighted combination of four normalised geometry metrics:

```
score = 0.3 × (mask_area / max_area)
      + 0.3 × (length_px / max_length)
      + 0.3 × (max_width_px / max_width)
      + 0.1 × (branch_points / max_branches)
```

Where the normalisers are: `max_area = W×H×0.5`, `max_length = W×1.5`, `max_width = 50px`, `max_branches = 20`. Severity level thresholds: `score < 0.30` → Minor, `score < 0.60` → Moderate, `score ≥ 0.60` → Severe.

#### Acoustic Classification — 1D CNN
Based on the architecture from *"Artificial intelligence enhanced automatic identification for concrete cracks using acoustic impact hammer testing"* (Alhebrawi et al., 2023). The model processes raw waveform samples end-to-end with no hand-crafted features.

**Pre-processing:** The WAV is loaded at 22,050 Hz (mono). The signal is segmented into non-overlapping chunks of exactly **4,410 samples (0.20 s)**. The last partial chunk is discarded. This matches the training data format: each training sample is a single impact-hammer strike trimmed to 0.20 s.

**Architecture:**

```
Input: (B, 1, 4410)
  Conv1d(1→32,  k=64, s=4, p=32) → BN → ReLU   [receptive field: ~3 ms]
  Conv1d(32→64, k=32, s=2, p=16) → BN → ReLU
  Conv1d(64→128, k=16, s=2, p=8) → BN → ReLU
  Conv1d(128→256, k=8, s=2, p=4) → BN → ReLU
  AdaptiveAvgPool1d(1)                            [global average pooling]
  Linear(256→64) → ReLU → Dropout(0.3)
  Linear(64→2)
Output: (B, 2) logits
```

Total parameters: ~478 K.

**Inference:** Softmax is applied to all chunk logits. **Majority vote** across chunks determines the final class. Confidence = mean softmax probability of the winning class across all chunks. This is robust to silent or noisy chunks — only chunks containing the impact contribute strongly.

**Dominant frequency:** FFT is computed on the full signal via `numpy.fft.rfft`. The DC component (bin 0) is ignored. The remaining bin with maximum magnitude is converted to Hz using `numpy.fft.rfftfreq`. This mirrors the Dominant Frequency (Df) feature from the original paper.

#### Mel Spectrogram Generation
The recorded WAV is loaded with `librosa.load(..., sr=None, mono=True)`. A 128-band mel spectrogram is computed (`librosa.feature.melspectrogram`, `n_mels=128`, `fmax=sr//2`) and converted to decibels (`power_to_db`, reference = max). Rendered to a PNG via `librosa.display.specshow` on a tight axis-free matplotlib figure using the `Agg` backend (no display required). The PNG is written to an in-memory `BytesIO` buffer and base64-encoded without any disk write.

---

## 4. ML Models

### 4.1 Visual Classification — MobileNetV3-Small

| Property | Value |
|---|---|
| Architecture | MobileNetV3-Small (torchvision) + single linear head |
| Pre-training | ImageNet |
| Input size | 224 × 224 (RGB, ImageNet normalised) |
| Output | Single logit; `P(crack) = 1 − sigmoid(logit)` |
| Task | Binary: crack present / not present |
| Weights file | `models/best_classification_model.pth` |

MobileNetV3-Small was selected for its favourable accuracy/latency trade-off on embedded hardware. The hard-sigmoid and hard-swish activations it uses are computationally cheap. The single-logit output head replaces the original 1000-class head.

### 4.2 Visual Segmentation — MobileNetV3-UNet

| Property | Value |
|---|---|
| Architecture | MobileNetV3-Small encoder + UNet-style decoder (bilinear upsampling) |
| Input size | 256 × 256 (RGB, ImageNet normalised) |
| Output | 256 × 256 single-channel probability map |
| Task | Pixel-level crack segmentation |
| Weights file | `models/best_segmentation_model.pth` |
| Training script | `inspection/segmentation.py` |

The UNet decoder uses skip connections from intermediate encoder layers and bilinear upsampling. The model is defined in `inspection/segmentation.py` as `MobileNetV3UNet`. Training uses `albumentations` for augmentation and expects dataset structure:

```
seg_dataset/
├── train/images/   train/masks/
└── val/images/     val/masks/
```

### 4.3 Acoustic Classification — 1D CNN

| Property | Value |
|---|---|
| Architecture | 4× Conv1d blocks + GAP + MLP head |
| Input | (B, 1, 4410) — raw 22,050 Hz mono waveform chunk |
| Output | (B, 2) logits — class 0 = Cracked, class 1 = Intact |
| Training data | ImpactSounding dataset (shafie25/ImpactSounding): 1,800 cracked + 8,236 intact WAV files |
| Training accuracy | 99.75% test accuracy, 99.31% F1 (Cracked class) |
| Weights file | `models/best_audio_model.pt` |

The model was trained on isolated 0.20 s impact-hammer strike recordings from controlled laboratory specimens. At inference, audio longer than one chunk is handled via majority vote, making it robust to varying recording durations and background noise.

---

## 5. Integration and Deployment

### 5.1 Networking

The Jetson and the ground station communicate over a **local Wi-Fi network** using HTTP/1.1. The ground station IP is passed at startup via `--api-base` or the `GS_API_BASE` environment variable.

```
Jetson (client)                Ground Station (server)
      │                                │
      │── GET /command ──────────────► │  (every 250 ms)
      │◄─ {command: {type: ...}} ──────│
      │                                │
      │── POST /inspection ──────────► │  (on begin_inspection)
      │◄─ {ok: true, ...} ─────────────│
```

**Timeouts:** `GET /command` uses a 3-second timeout; `POST /inspection` uses a 10-second timeout (to accommodate the base64 payload size). Network failures on `GET /command` are caught and logged as warnings; the loop continues polling. Failures on `POST /inspection` propagate to the outer `try/except` and are logged as errors.

**Payload size:** The `POST /inspection` body can reach several hundred kilobytes when both `image` (base64 JPEG at 960×540, ~80–150 KB encoded) and `audio` (base64 WAV at 48 kHz stereo, ~460 KB for 3 s) are included. The `Content-Type: application/json` header is set by the `requests` library automatically.

### 5.2 Hardware Embedding

#### NVIDIA Jetson Orin Nano
The main compute platform. Runs the full pipeline on-device:
- PyTorch inference for all three models
- GStreamer-accelerated camera decode (NVMM memory path, no CPU copy)
- ALSA audio capture via subprocess call to `arecord`
- Python 3 runtime managing the polling loop

#### Arducam CSI Camera
Connected via MIPI CSI-2. The GStreamer pipeline (`nvarguscamerasrc`) reads frames directly into NVMM (non-cacheable memory) and uses the Jetson ISP for demosaicing and colour correction. Hardware flip is supported via the `flip-method` parameter. The `nvvidconv` element converts from NV12 to BGR in hardware.

The focuser is a separate I2C peripheral (bus 9) controlled via `Focuser.py`. Focus is set once at startup via `focuser.set(Focuser.OPT_FOCUS, value)` with a 1-second settle delay.

#### USB Microphone
Appears as ALSA capture device `hw:0,0` (card 0, device 0). Recorded at 48 kHz stereo S16_LE — the maximum quality supported by the tested USB microphone. The recording is then downmixed to mono at 22,050 Hz by `librosa.load` for the acoustic model (which was trained at that sample rate).

To verify the ALSA card assignment before running:

```bash
python3 tools/AudioTest.py --list
```

If the mic appears on a different card number, pass `--audio-device hw:X,0` to the agent.

### 5.3 Command Flow

A single inspection cycle from command receipt to POST:

```
1. GET /command                         → cmd_type = "begin_inspection"

2. Acquire frame
   - Live:       grab_stable_frame()    → BGR NumPy array
   - --test:     cv2.imread(test_image) → BGR NumPy array
   - Simulation: cv2.imread(sample_img) → BGR NumPy array

3. Visual inference (infer_frame)
   ├── CLS_TF(frame) → classifier → sigmoid → prob_crack
   ├── if prob_crack ≥ threshold:
   │   └── SEG_TF(frame) → segmenter → sigmoid → mask
   │       └── extract_skeleton_features(mask)
   │           └── classify_severity(...)
   └── build visual{} sub-object

4. Acquire audio
   - Live:       record_audio_wav() → temp WAV file
   - Simulation: load from Samples/

5. process_wav(wav_path)
   ├── base64-encode raw bytes → "audio"
   ├── wav_to_spectrogram_b64() → "spectrogram"
   └── run_crack_detection()
       ├── librosa.load (22050 Hz, mono)
       ├── segment into 4410-sample chunks
       ├── CNN1D forward pass (batched)
       ├── softmax → majority vote → has_crack, confidence
       └── FFT peak → dominant_frequency_hz

6. Assemble payload{}
   Top level:  has_crack, confidence, dominant_frequency_hz  ← from audio CNN
   Fallback:   visual model values if audio unavailable
   visual{}:   full visual result with crack_geometry
   audio/spectrogram: base64 strings

7. POST /inspection → ground station
```

### 5.4 Simulation Mode

Two simulation command types (`simulate_cracked`, `simulate_intact`) allow end-to-end pipeline testing without live hardware. The sample files in `Samples/` are substituted for the camera frame and mic recording. The full ML pipeline, payload assembly, and POST are identical — the ground station cannot distinguish a simulation from a live inspection.

This is useful for:
- Testing ground station display without flying the drone
- Verifying the full POST payload shape
- Debugging network or backend issues

---

## 6. Performance Analysis

### Visual Pipeline

| Stage | Typical latency |
|---|---|
| Frame capture (`grab_stable_frame`) | ~33 ms (1 frame @ 30 fps) + warm-up |
| Classifier forward pass | ~25–50 ms (CPU), ~8–15 ms (CUDA) |
| Segmenter forward pass | ~60–120 ms (CPU), ~20–40 ms (CUDA) |
| Skeletonization + geometry | ~5–15 ms (depends on mask complexity) |

Total visual inference is reported as `visual.inference_seconds` in each payload.

### Acoustic Pipeline

| Stage | Typical latency |
|---|---|
| `arecord` (1 s default) | ~1000 ms (real-time, blocking) |
| `librosa.load` + segmentation | ~50–100 ms |
| 1D CNN forward pass (batched) | ~20–50 ms (CPU) |
| FFT + spectrogram generation | ~100–200 ms |

### Model Accuracy (from training benchmarks)

| Model | Task | Accuracy | F1 (Cracked) |
|---|---|---|---|
| MobileNetV3-Small classifier | Crack / No-crack (visual) | — | — |
| MobileNetV3-UNet segmenter | Pixel-level mask | — | — |
| 1D CNN (ImpactSounding dataset) | Crack / Intact (acoustic) | 99.75% | 99.31% |

The 1D CNN figures are from the ImpactSounding dataset benchmark. Real-world performance on different concrete specimens will vary due to domain shift (different materials, microphone, recording environment). The majority-vote inference strategy provides robustness against noisy or off-target chunks.

### Confidence Semantics

Both models report `confidence` as **P(winning class)** — not specifically crack probability. This means:
- A confident "no crack" result sends `confidence: 0.96`, not `0.04`
- The ground station displays this as "Confidence in result: 96%" regardless of the verdict

This convention avoids the UI showing a low confidence number for a high-certainty intact result.

---

## 7. Setup and Usage

### 7.1 Dependencies

**System packages:**
```bash
sudo apt-get install alsa-utils python3-opencv
```
OpenCV must be built with GStreamer + NVMM support (included in JetPack).

**Python packages:**
```bash
pip3 install torch torchvision pillow scikit-image numpy requests librosa matplotlib
```

### 7.2 Focus Calibration

Run the interactive focus calibration tool before the first flight:

```bash
cd tools/CalibrationPreview
python3 FocuserExample.py -i 9
```

| Key | Action |
|---|---|
| `↑` / `↓` | Increase / decrease focus by 50 |
| `c` | Save snapshot to `image<n>.jpg` |
| `r` | Reset focus to 0 |
| `q` | Quit |

Note the focus value that gives the sharpest image at your intended flight height. Pass it to the agent with `--focus`.

### 7.3 Microphone Setup

Check the ALSA card number for the USB microphone:

```bash
python3 tools/AudioTest.py --list
```

The USB microphone should be listed as card 0 (device `hw:0,0`). If it appears on a different card, pass `--audio-device hw:X,0`.

Test capture and playback:

```bash
python3 tools/AudioTest.py --duration 3 --playback
```

### 7.4 Running the Agent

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

Or via environment variable:
```bash
export GS_API_BASE="http://192.168.31.148:5000"
python3 jetson_agent.py --focus 400 --send-image --send-audio
```

**All flags:**

| Flag | Default | Description |
|---|---|---|
| `--api-base` | `$GS_API_BASE` | Ground station base URL (required) |
| `--poll` | `0.25` | Polling interval in seconds |
| `--sensor-id` | `0` | CSI camera sensor ID |
| `--width` | `960` | Capture width in pixels |
| `--height` | `540` | Capture height in pixels |
| `--fr` | `30` | Camera framerate |
| `--flip` | `0` | GStreamer flip method (0–7) |
| `--warm-frames` | `10` | Frames discarded before capture (exposure settle) |
| `--focus` | `400` | Manual focus value (0–1000) |
| `--i2c-bus` | `9` | I2C bus for Arducam focuser |
| `--device` | auto | `cpu` or `cuda` (auto-detected) |
| `--seg-model` | `models/best_segmentation_model.pth` | Segmentation weights path |
| `--class-model` | `models/best_classification_model.pth` | Classification weights path |
| `--audio-model` | `models/best_audio_model.pt` | 1D CNN weights path |
| `--seg-threshold` | `0.30` | Segmentation mask binarization threshold |
| `--class-threshold` | `0.50` | Minimum P(crack) to trigger segmentation |
| `--min-mask-area` | `150` | Minimum crack pixels to accept as a detection |
| `--height-cm` | `0.0` | Drone flight height (passed to backend) |
| `--send-image` | off | Include base64 annotated JPEG in payload |
| `--jpeg-quality` | `85` | JPEG compression quality |
| `--send-audio` | off | Record audio, run 1D CNN, include WAV + spectrogram |
| `--audio-device` | `hw:0,0` | ALSA capture device |
| `--audio-duration` | `1` | Recording duration in seconds |
| `--test` | off | Use static image instead of camera |
| `--test-image` | `assets/SampleImage.png` | Image path for `--test` mode |

### 7.5 Test and Simulation Modes

**`--test` flag** — skips camera and focuser initialisation entirely. Uses a static image file on every inspection trigger. Useful for testing the visual pipeline on a development machine or verifying the ground station connection without a drone.

```bash
python3 jetson_agent.py --api-base http://192.168.31.148:5000 --test --send-image --send-audio
```

**Simulation commands** — triggered by the ground station sending `simulate_cracked` or `simulate_intact` instead of `begin_inspection`. No flags needed on the Jetson side. The agent automatically loads from `Samples/` and runs the full pipeline.
