#!/usr/bin/env python3
"""
inspection/agent.py  —  Headless command-driven inspection loop.

Polls Ground Station GET /command. When command.type == "begin_inspection":
  - Captures a frame from the CSI camera
  - Runs visual crack classification; if crack detected, runs segmentation + severity
  - Optionally records audio, generates a mel spectrogram, and runs 1D CNN crack detection
  - POSTs all results to /inspection

Run from the repo root:
  python3 -m inspection.agent --api-base http://192.168.1.10:5000
  python3 jetson_agent.py --api-base http://192.168.1.10:5000   (thin launcher)
"""

import os
import sys
import time
import base64
import argparse
import tempfile
from pathlib import Path
from datetime import datetime, timezone

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Focuser import Focuser
from api import get_command, post_inspection

from .camera import open_camera, grab_stable_frame
from .models import load_segmentation_model, build_classification_model, load_classification_weights
from .inference import infer_frame, bgr_to_base64_jpeg
from .audio import record_audio_wav, wav_to_spectrogram_b64, trim_wav, STARTUP_TRIM_S
from .audio_inference import run_crack_detection
from .local_db import init_db, save_inspection


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    ap = argparse.ArgumentParser(description="Jetson headless inspection agent")

    ap.add_argument("--api-base", default=os.getenv("GS_API_BASE", "").strip(),
                    help="Ground Station base URL, e.g. http://192.168.1.10:5000 (or set GS_API_BASE env var)")
    ap.add_argument("--poll", type=float, default=0.25,
                    help="Polling interval in seconds (default: 0.25)")

    # Camera
    ap.add_argument("--sensor-id",  type=int, default=0)
    ap.add_argument("--width",      type=int, default=960)
    ap.add_argument("--height",     type=int, default=540)
    ap.add_argument("--fr",         type=int, default=30)
    ap.add_argument("--flip",       type=int, default=0)
    ap.add_argument("--warm-frames",type=int, default=10)
    ap.add_argument("--focus",      type=int, default=400,
                    help="Manual focus value 0–1000")
    ap.add_argument("--i2c-bus",    type=int, default=9,
                    help="I2C bus for Arducam focuser")

    # Visual models
    ap.add_argument("--device",      default=None,
                    help="cpu or cuda (auto-detected if omitted)")
    ap.add_argument("--seg-model",   default="models/best_segmentation_model.pth")
    ap.add_argument("--class-model", default="models/best_classification_model.pth")
    ap.add_argument("--seg-threshold",   type=float, default=0.30)
    ap.add_argument("--class-threshold", type=float, default=0.50)
    ap.add_argument("--min-mask-area",   type=int,   default=150,
                    help="Minimum crack pixels after resize to count as a detection")

    # Image payload
    ap.add_argument("--send-image",   action="store_true",
                    help="Include base64 JPEG in /inspection payload")
    ap.add_argument("--jpeg-quality", type=int, default=85)
    ap.add_argument("--height-cm",    type=float, default=0.0,
                    help="Drone height placeholder (required by backend)")

    # Test mode
    ap.add_argument("--test", action="store_true",
                    help="Use a static image instead of the camera (skips camera init)")
    ap.add_argument("--test-image", default="assets/SampleImage.png",
                    help="Path to the image used in --test mode (default: SampleImage.png)")

    # Audio payload
    ap.add_argument("--send-audio",     action="store_true",
                    help="Record audio, run 1D CNN crack detection, and include WAV + spectrogram in payload")
    ap.add_argument("--audio-device",   default="hw:0,0",
                    help="ALSA capture device (default: hw:2,0)")
    ap.add_argument("--audio-duration", type=int, default=1,
                    help="Recording duration in seconds (default: 1 — first 0.2s trimmed as mic startup)")
    ap.add_argument("--audio-model",    default="models/best_audio_model.pt",
                    help="Path to 1D CNN weights file (default: best_audio_model.pt)")

    return ap.parse_args()


# ── Startup helpers ───────────────────────────────────────────────────────────

def resolve_model_path(arg_path: str, repo_root: Path) -> Path:
    """Return an absolute path to a model file, searching repo root as fallback."""
    p = Path(arg_path)
    if p.exists():
        return p
    fallback = repo_root / p
    if fallback.exists():
        return fallback
    raise SystemExit(f"ERROR: model file not found: {arg_path}")


# ── Sample file paths (used by simulate_cracked / simulate_intact) ────────────

_SAMPLES = {
    "simulate_cracked": {
        "image": "Samples/CrackedSamplePicture.png",
        "audio": "Samples/CrackedSampleAudio.wav",
    },
    "simulate_intact": {
        "image": "Samples/IntactSampleImage.jpg",
        "audio": "Samples/IntactSampleAudio.wav",
    },
}


# ── Per-inspection helpers ────────────────────────────────────────────────────

def process_wav(wav_path: str, audio_model_path: Path) -> dict:
    """
    Process an existing WAV file into the audio portion of the payload.

    Returns a dict with keys:
        audio       — base64 WAV string
        spectrogram — base64 PNG string (absent on failure)
        cnn_result  — {has_crack, confidence, dominant_frequency_hz} or None
    """
    result = {"cnn_result": None}

    with open(wav_path, "rb") as f:
        result["audio"] = base64.b64encode(f.read()).decode("utf-8")

    try:
        result["spectrogram"] = wav_to_spectrogram_b64(wav_path)
    except Exception as e:
        print(f"[WARN] Spectrogram generation failed: {e}")

    try:
        result["cnn_result"] = run_crack_detection(
            wav_path, weights_path=str(audio_model_path)
        )
    except Exception as e:
        print(f"[WARN] Audio crack detection failed: {e}")

    return result


def collect_audio_payload(args, audio_model_path: Path) -> dict:
    """
    Record a WAV from the live mic, then process it via process_wav.
    Always cleans up the temp file.
    """
    empty = {"cnn_result": None}
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name

    try:
        ok = record_audio_wav(args.audio_device, args.audio_duration, wav_path)
        if not ok or not os.path.exists(wav_path):
            print("[WARN] Audio recording failed — omitting audio from payload.")
            return empty
        trim_wav(wav_path, STARTUP_TRIM_S)
        return process_wav(wav_path, audio_model_path)
    finally:
        if os.path.exists(wav_path):
            os.unlink(wav_path)


# ── Main loop ─────────────────────────────────────────────────────────────────

def main():
    import torch

    args = parse_args()

    if not args.api_base:
        raise SystemExit(
            "ERROR: --api-base is required (or set GS_API_BASE).\n"
            "Example: python3 -m inspection.agent --api-base http://192.168.1.10:5000"
        )

    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    repo_root = Path(__file__).resolve().parent.parent

    print(f"[INFO] API_BASE  = {args.api_base}")
    print(f"[INFO] device    = {device}")
    print(f"[INFO] camera    = sensor_id={args.sensor_id} {args.width}x{args.height}@{args.fr}")

    # Resolve model paths
    seg_path         = resolve_model_path(args.seg_model,   repo_root)
    cls_path         = resolve_model_path(args.class_model, repo_root)
    audio_model_path = resolve_model_path(args.audio_model, repo_root)

    # Test mode — load the static image once, skip camera and focuser
    if args.test:
        test_image_path = Path(args.test_image)
        if not test_image_path.exists():
            test_image_path = repo_root / test_image_path
        if not test_image_path.exists():
            raise SystemExit(f"ERROR: test image not found: {args.test_image}")
        test_frame = cv2.imread(str(test_image_path))
        if test_frame is None:
            raise SystemExit(f"ERROR: could not read test image: {test_image_path}")
        cap = None
        print(f"[INFO] TEST MODE — using static image: {test_image_path}")
    else:
        # Open camera
        cap = open_camera(args.sensor_id, args.width, args.height, args.fr, args.flip)
        if not cap.isOpened():
            raise SystemExit("ERROR: Could not open camera via GStreamer.")
        _ = grab_stable_frame(cap, warm_frames=args.warm_frames)
        print("[INFO] Camera streaming OK.")

        # Set manual focus
        try:
            focuser = Focuser(args.i2c_bus)
            time.sleep(1.0)
            focuser.set(Focuser.OPT_FOCUS, args.focus)
            print(f"[INFO] Focus set to {args.focus} on I2C bus {args.i2c_bus}")
            time.sleep(1.0)
        except Exception as e:
            print(f"[WARN] Failed to set focus: {e}")

    # Load visual models
    print("[INFO] Loading visual models...")
    seg_model = load_segmentation_model(str(seg_path), device)
    cls_model = load_classification_weights(build_classification_model(device), str(cls_path), device)
    print("[INFO] Visual models loaded.")

    # Local SQLite backup
    local_db = init_db()

    # Polling loop
    while True:
        try:
            cmd = get_command(args.api_base)
        except Exception as e:
            print(f"[WARN] Ground station unreachable: {e}")
            time.sleep(1.0)
            continue

        cmd_type = (cmd.get("command") or {}).get("type")
        if cmd_type not in ("begin_inspection", "simulate_cracked", "simulate_intact"):
            time.sleep(args.poll)
            continue

        try:
            # ── Determine frame and audio source ─────────────────────────────
            if cmd_type in _SAMPLES:
                samples      = _SAMPLES[cmd_type]
                frame        = cv2.imread(str(repo_root / samples["image"]))
                sim_wav_path = str(repo_root / samples["audio"])
                if frame is None:
                    raise RuntimeError(f"Could not load sample image: {samples['image']}")
            else:
                frame        = test_frame.copy() if args.test else grab_stable_frame(cap, warm_frames=args.warm_frames)
                sim_wav_path = None

            t0 = time.time()

            prob_crack, has_crack, sev_score, _sev_level, features, mask_area, mask = infer_frame(  # sev_level removed from payload
                frame_bgr=frame,
                seg_model=seg_model,
                cls_model=cls_model,
                device=device,
                seg_threshold=args.seg_threshold,
                class_threshold=args.class_threshold,
                min_mask_area_px=args.min_mask_area,
            )
            dt = time.time() - t0

            inspection_id = f"insp_{int(time.time() * 1000)}"
            timestamp     = datetime.now(timezone.utc).isoformat()

            overlay = frame.copy()
            if mask is not None:
                overlay[mask > 0] = [0, 0, 255]

            # ── Visual sub-object ─────────────────────────────────────────────
            vis_confidence = float(prob_crack) if has_crack else float(1.0 - prob_crack)
            visual = {
                "has_crack":        bool(has_crack),
                "confidence":       vis_confidence,
                "severity_score":   float(sev_score) if sev_score is not None else None,
                # "severity_level": _sev_level,  # removed — ground station no longer expects this field
                "crack_geometry": {
                    "mask_area_px": int(features["mask_area_px"]) if features else None,
                    "length_px":    int(features["length_px"])    if features else None,
                    "avg_width_px": float(features["avg_width_px"]) if features else None,
                    "max_width_px": float(features["max_width_px"]) if features else None,
                    "branch_points":int(features["branch_points"]) if features else None,
                },
                "inference_seconds": float(dt),
                "image":            None,
            }

            if args.send_image:
                visual["image"] = bgr_to_base64_jpeg(overlay, quality=args.jpeg_quality)
                cv2.imwrite("assets/debug.jpg", frame)

            # ── Audio + 1D CNN ────────────────────────────────────────────────
            if sim_wav_path:
                audio_data = process_wav(sim_wav_path, audio_model_path)
            elif args.send_audio:
                audio_data = collect_audio_payload(args, audio_model_path)
            else:
                audio_data = {}

            cnn = audio_data.pop("cnn_result", None)

            # Top-level has_crack / confidence / dominant_frequency_hz
            # come from the audio CNN; fall back to visual model if unavailable
            if cnn:
                top_has_crack     = cnn["has_crack"]
                top_confidence    = cnn["confidence"]
                top_dominant_freq = cnn["dominant_frequency_hz"]
            else:
                top_has_crack     = bool(has_crack)
                top_confidence    = vis_confidence
                top_dominant_freq = None

            # ── Final payload ─────────────────────────────────────────────────
            payload = {
                "inspection_id":         inspection_id,
                "timestamp":             timestamp,
                "height_cm":             float(args.height_cm),
                "has_crack":             top_has_crack,
                "confidence":            top_confidence,
                "dominant_frequency_hz": top_dominant_freq,
                **audio_data,   # adds "audio" and "spectrogram" when present
                "visual":                visual,
            }

            # POST to ground station, then save locally regardless of outcome
            sent = False
            try:
                resp = post_inspection(args.api_base, payload)
                sent = True
                print(
                    f"[OK] id={inspection_id} "
                    f"audio_crack={top_has_crack} audio_conf={top_confidence:.3f} "
                    f"visual_crack={has_crack} visual_conf={vis_confidence:.3f} "
                    f"time={dt:.2f}s resp={resp}"
                )
            except Exception as post_err:
                print(f"[WARN] POST to GS failed (saved locally): {post_err}")
            finally:
                try:
                    save_inspection(local_db, payload, sent=sent)
                    print(f"[LOCAL] Saved id={inspection_id} sent={sent}")
                except Exception as db_err:
                    print(f"[WARN] Local DB write failed: {db_err}")

        except Exception as e:
            print(f"[ERROR] Inspection failed: {e}")

        time.sleep(0.2)


if __name__ == "__main__":
    main()
