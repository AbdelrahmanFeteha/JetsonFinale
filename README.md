# Jetson Crack Inspection System

Autonomous surface crack detection running on an NVIDIA Jetson. The system polls a ground station over HTTP, captures frames from an Arducam CSI camera, runs on-device ML inference, and reports results back.

---

## Project Structure

```
Jetson/
├── jetson_agent.py              # Entry point (thin launcher)
├── Focuser.py                   # Arducam I2C focuser driver
├── api.py                       # HTTP client (get_command, post_inspection)
├── segmentation.py              # MobileNetV3-UNet model definition + training script
├── best_segmentation_model.pth  # Trained segmentation weights
├── best_classification_model.pth# Trained classification weights
│
├── CalibrationPreview/
│   ├── FocuserExample.py        # Interactive focus calibration TUI + live preview
│   └── JetsonCamera.py          # GStreamer camera abstraction (used by FocuserExample)
│
└── inspection/                  # Core inspection package
    ├── __init__.py
    ├── camera.py                # GStreamer pipeline, frame capture
    ├── geometry.py              # Crack skeleton features + severity classification
    ├── models.py                # Model loading, image transforms
    ├── inference.py             # Full inference pipeline (classify → segment → severity)
    └── agent.py                 # Main polling loop + CLI args
```

---

## How It Works

1. **Poll** — `jetson_agent.py` polls `GET /command` on the ground station every 250 ms.
2. **Trigger** — When the ground station sends `{"command": {"type": "begin_inspection"}}`, the agent captures a frame.
3. **Classify** — A MobileNetV3-Small binary classifier determines whether a crack is present.
4. **Segment** — If a crack is detected, a MobileNetV3-UNet produces a pixel-level crack mask.
5. **Severity** — Crack geometry (length, width, branch points) is extracted via skeletonization and classified as `Minor`, `Moderate`, or `Severe`.
6. **Report** — Results are posted to `POST /inspection` on the ground station, optionally including a base64-encoded JPEG with the crack overlay.

---

## Hardware Requirements

- NVIDIA Jetson (tested on Xavier NX)
- Arducam CSI camera with programmable zoom/focus lens
- I2C connection to Arducam focuser (bus 9 on Xavier NX)

---

## Software Requirements

### System packages
```bash
sudo apt-get install i2c-tools python3-opencv
```
OpenCV must be built with **GStreamer + NVMM** support (included in JetPack).

### Python packages
```bash
pip3 install torch torchvision pillow scikit-image numpy requests
```

---

## Step 1 — Calibrate Focus

Before running the agent, find the right focus value for your setup using the interactive calibration tool.

```bash
cd CalibrationPreview
python3 FocuserExample.py -i 9
```

| Key | Action |
|-----|--------|
| `↑` / `↓` | Increase / decrease focus by 50 |
| `c` | Save snapshot to `image<n>.jpg` |
| `r` | Reset focus to 0 |
| `q` | Quit |

Note the focus value that gives the sharpest image — you'll pass it to the agent with `--focus`.

---

## Step 2 — Run the Agent

Run from the **repo root**:

```bash
python3 jetson_agent.py \
  --api-base http://192.168.31.148:5000 \
  --sensor-id 0 \
  --width 960 \
  --height 540 \
  --fr 30 \
  --focus 400 \
  --send-image
```

Or set the API base via environment variable:

```bash
export GS_API_BASE="http://192.168.31.148:5000"
python3 jetson_agent.py --focus 400 --send-image
```

### All flags

| Flag | Default | Description |
|------|---------|-------------|
| `--api-base` | `$GS_API_BASE` | Ground station base URL (required) |
| `--poll` | `0.25` | Polling interval in seconds |
| `--sensor-id` | `0` | CSI camera sensor ID |
| `--width` | `960` | Capture width (px) |
| `--height` | `540` | Capture height (px) |
| `--fr` | `30` | Framerate |
| `--flip` | `0` | GStreamer flip method |
| `--focus` | `400` | Manual focus value (0–1000) |
| `--i2c-bus` | `9` | I2C bus for Arducam focuser |
| `--device` | auto | `cpu` or `cuda` |
| `--seg-model` | `best_segmentation_model.pth` | Segmentation weights path |
| `--class-model` | `best_classification_model.pth` | Classification weights path |
| `--class-threshold` | `0.50` | Minimum crack probability to trigger segmentation |
| `--seg-threshold` | `0.30` | Segmentation mask binarization threshold |
| `--min-mask-area` | `150` | Minimum crack pixels to count as a detection |
| `--height-cm` | `0.0` | Drone height placeholder (passed to backend) |
| `--send-image` | off | Include base64 JPEG overlay in the inspection payload |
| `--jpeg-quality` | `85` | JPEG quality for `--send-image` |
| `--warm-frames` | `10` | Frames to discard before capturing (exposure settle) |

---

## Ground Station API

The agent expects these two endpoints on the ground station:

### `GET /command`
Returns the current pending command.

```json
{
  "command": {
    "type": "begin_inspection"
  }
}
```

Returns `{"command": {"type": "none"}}` when idle.

### `POST /inspection`
Receives inspection results.

```json
{
  "inspection_id":     "insp_1712345678000",
  "timestamp":         "2024-04-05T12:00:00+00:00",
  "height_cm":         0.0,
  "has_crack":         true,
  "confidence":        0.87,
  "inference_seconds": 0.42,
  "severity_score":    0.35,
  "severity_level":    "Moderate",
  "features": {
    "mask_area_px":  1240,
    "length_px":     320,
    "avg_width_px":  3.8,
    "max_width_px":  7.2,
    "branch_points": 2
  },
  "mask_area_px":  1240,
  "focus_manual":  400,
  "camera": {
    "sensor_id": 0,
    "width": 960,
    "height": 540,
    "fr": 30
  },
  "image": "<base64 JPEG — only present with --send-image>"
}
```

---

## ML Models

Both models use a **MobileNetV3-Small** backbone for efficiency on Jetson.

| Model | Architecture | Task | Input |
|-------|-------------|------|-------|
| Classification | MobileNetV3-Small + linear head | Binary: crack / no-crack | 224×224 |
| Segmentation | MobileNetV3-UNet (encoder-decoder) | Pixel-level crack mask | 256×256 |

Severity is computed from the segmentation mask using skeletonization — no additional model is needed.

### Retraining

The `segmentation.py` script doubles as a training script for the segmentation model:

```bash
python3 segmentation.py
```

Training data is expected at:
```
../stuff/seg_dataset/
├── train/
│   ├── images/
│   └── masks/
└── val/
    ├── images/
    └── masks/
```
