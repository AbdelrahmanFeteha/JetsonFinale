#!/usr/bin/env python3
"""
inspection/agent.py  —  Headless command-driven inspection loop.

Polls Ground Station GET /command. When command.type == "begin_inspection":
  - Captures a frame from the CSI camera
  - Runs crack classification; if crack detected, runs segmentation + severity
  - POSTs results to /inspection

Run from the repo root:
  python3 -m inspection.agent --api-base http://192.168.1.10:5000
  python3 jetson_agent.py --api-base http://192.168.1.10:5000   (thin launcher)
"""

import os
import sys
import time
import argparse
from pathlib import Path
from datetime import datetime, timezone

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Focuser import Focuser
from api import get_command, post_inspection

from .camera import open_camera, grab_stable_frame
from .models import load_segmentation_model, build_classification_model, load_classification_weights
from .inference import infer_frame, bgr_to_base64_jpeg


def parse_args():
    ap = argparse.ArgumentParser(description="Jetson headless inspection agent")

    ap.add_argument("--api-base", default=os.getenv("GS_API_BASE", "").strip(),
                    help="Ground Station base URL, e.g. http://192.168.1.10:5000 (or set GS_API_BASE env var)")
    ap.add_argument("--poll", type=float, default=0.25,
                    help="Polling interval in seconds (default: 0.25)")

    ap.add_argument("--sensor-id",  type=int,   default=0)
    ap.add_argument("--width",      type=int,   default=960)
    ap.add_argument("--height",     type=int,   default=540)
    ap.add_argument("--fr",         type=int,   default=30)
    ap.add_argument("--flip",       type=int,   default=0)

    ap.add_argument("--device",     default=None,
                    help="cpu or cuda (auto-detected if omitted)")
    ap.add_argument("--seg-model",  default="best_segmentation_model.pth")
    ap.add_argument("--class-model",default="best_classification_model.pth")

    ap.add_argument("--seg-threshold",   type=float, default=0.30)
    ap.add_argument("--class-threshold", type=float, default=0.50)
    ap.add_argument("--min-mask-area",   type=int,   default=150,
                    help="Minimum crack pixels after resize to count as a detection")

    ap.add_argument("--height-cm",   type=float, default=0.0,
                    help="Drone height placeholder (required by backend)")
    ap.add_argument("--send-image",  action="store_true",
                    help="Include base64 JPEG in /inspection payload")
    ap.add_argument("--jpeg-quality",type=int,   default=85)

    ap.add_argument("--warm-frames", type=int,   default=10)
    ap.add_argument("--focus",       type=int,   default=400,
                    help="Manual focus value 0–1000")
    ap.add_argument("--i2c-bus",     type=int,   default=9,
                    help="I2C bus for Arducam focuser")

    return ap.parse_args()


def main():
    import torch

    args = parse_args()

    if not args.api_base:
        raise SystemExit(
            "ERROR: --api-base is required (or set GS_API_BASE).\n"
            "Example: python3 -m inspection.agent --api-base http://192.168.1.10:5000"
        )

    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[INFO] API_BASE  = {args.api_base}")
    print(f"[INFO] device    = {device}")
    print(f"[INFO] camera    = sensor_id={args.sensor_id} {args.width}x{args.height}@{args.fr}")

    # --- Resolve model paths relative to repo root ---
    script_dir = Path(__file__).resolve().parent.parent
    seg_path   = Path(args.seg_model)
    cls_path   = Path(args.class_model)
    if not seg_path.exists():
        seg_path = script_dir / seg_path
    if not cls_path.exists():
        cls_path = script_dir / cls_path
    if not seg_path.exists() or not cls_path.exists():
        raise SystemExit(f"ERROR: model file(s) not found:\n  {seg_path}\n  {cls_path}")

    # --- Open camera ---
    cap = open_camera(args.sensor_id, args.width, args.height, args.fr, args.flip)
    if not cap.isOpened():
        raise SystemExit("ERROR: Could not open camera via GStreamer.")

    _ = grab_stable_frame(cap, warm_frames=args.warm_frames)
    print("[INFO] Camera streaming OK.")

    # --- Set manual focus ---
    try:
        focuser = Focuser(args.i2c_bus)
        time.sleep(1.0)
        focuser.set(Focuser.OPT_FOCUS, args.focus)
        print(f"[INFO] Focus set to {args.focus} on I2C bus {args.i2c_bus}")
        time.sleep(1.0)
    except Exception as e:
        print(f"[WARN] Failed to set focus: {e}")

    # --- Load models ---
    print("[INFO] Loading models...")
    seg_model = load_segmentation_model(str(seg_path), device)
    cls_model = load_classification_weights(build_classification_model(device), str(cls_path), device)
    print("[INFO] Models loaded.")

    # --- Polling loop ---
    while True:
        try:
            cmd = get_command(args.api_base)
        except Exception as e:
            print(f"[WARN] Ground station unreachable: {e}")
            time.sleep(1.0)
            continue

        cmd_type = (cmd.get("command") or {}).get("type", "none")

        if cmd_type != "begin_inspection":
            time.sleep(args.poll)
            continue

        try:
            frame = grab_stable_frame(cap, warm_frames=args.warm_frames)
            t0 = time.time()

            prob_crack, has_crack, sev_score, sev_level, features, mask_area, mask = infer_frame(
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
            timestamp = datetime.now(timezone.utc).isoformat()

            overlay = frame.copy()
            if mask is not None:
                overlay[mask > 0] = [0, 0, 255]

            payload = {
                "inspection_id":    inspection_id,
                "timestamp":        timestamp,
                "height_cm":        float(args.height_cm),
                "has_crack":        bool(has_crack),
                "confidence":       float(prob_crack),
                "inference_seconds":float(dt),
                "severity_score":   (float(sev_score) if sev_score is not None else None),
                "severity_level":   sev_level,
                "features":         features,
                "mask_area_px":     int(mask_area),
                "camera": {
                    "sensor_id": args.sensor_id,
                    "width":     args.width,
                    "height":    args.height,
                    "fr":        args.fr,
                },
                "focus_manual": int(args.focus),
            }

            if args.send_image:
                payload["image"] = bgr_to_base64_jpeg(overlay, quality=args.jpeg_quality)
                cv2.imwrite("debug.jpg", frame)

            resp = post_inspection(args.api_base, payload)
            print(
                f"[OK] id={inspection_id} crack={has_crack} "
                f"conf={prob_crack:.3f} time={dt:.2f}s resp={resp}"
            )

        except Exception as e:
            print(f"[ERROR] Inspection failed: {e}")

        time.sleep(0.2)


if __name__ == "__main__":
    main()
