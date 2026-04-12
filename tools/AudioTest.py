"""
AudioTest.py
------------
Standalone test for USB microphone capture on Jetson.
Completely independent of the rest of the inspection pipeline.

Usage:
    python3 AudioTest.py                  # record 3s with defaults
    python3 AudioTest.py --duration 5     # record 5 seconds
    python3 AudioTest.py --list           # list capture devices only
    python3 AudioTest.py --playback       # record then play back

Requirements: none beyond standard Linux ALSA tools (arecord / aplay).
"""

import subprocess
import sys
import os
import argparse
import wave
from datetime import datetime

# -------------------------------------------------------------------
# ALSA device for the USB mic — detected as card 0, device 0.
# If you replug the mic and the card number changes, update this or
# use --list to rediscover it.
# -------------------------------------------------------------------
USB_MIC_DEVICE = "hw:0,0"

# Output .wav will be written here (same directory as this script)
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def list_capture_devices():
    """Print all ALSA capture devices and highlight the USB mic."""
    print("\n--- ALSA Capture Devices ---")
    result = subprocess.run(["arecord", "-l"], capture_output=True, text=True)
    for line in result.stdout.splitlines():
        marker = " <-- USB MIC" if "USB" in line or "Microphone" in line else ""
        print(line + marker)
    print()


def record_audio(duration: int, device: str, output_path: str) -> bool:
    """
    Record audio from the given ALSA device for `duration` seconds.
    Saves a 16-bit mono 44100 Hz WAV file to output_path.
    Returns True on success.
    """
    cmd = [
        "arecord",
        "-D", device,          # ALSA device
        "-f", "S16_LE",        # 16-bit signed little-endian PCM
        "-r", "48000",         # 48 kHz — max supported by this USB mic
        "-c", "2",             # stereo (this USB mic only supports 2 channels)
        "-d", str(duration),   # duration in seconds
        "-t", "wav",           # output format
        output_path,
    ]

    print(f"Recording {duration}s from device [{device}] ...")
    print(f"  Command: {' '.join(cmd)}")
    print("  (Speak or tap the mic now)\n")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=duration + 5)
        if result.returncode != 0:
            print(f"[ERROR] arecord failed:\n{result.stderr}")
            return False
        return True
    except subprocess.TimeoutExpired:
        print("[ERROR] Recording timed out.")
        return False
    except FileNotFoundError:
        print("[ERROR] 'arecord' not found. Install with: sudo apt install alsa-utils")
        return False


def inspect_wav(path: str):
    """Print basic properties of the recorded WAV file."""
    try:
        with wave.open(path, "r") as wf:
            channels   = wf.getnchannels()
            sampwidth  = wf.getsampwidth()
            framerate  = wf.getframerate()
            n_frames   = wf.getnframes()
            duration_s = n_frames / framerate
        print(f"--- WAV file info ---")
        print(f"  Path      : {path}")
        print(f"  Duration  : {duration_s:.2f}s")
        print(f"  Sample rate: {framerate} Hz")
        print(f"  Channels  : {channels}")
        print(f"  Bit depth : {sampwidth * 8}-bit")
        size_kb = os.path.getsize(path) / 1024
        print(f"  File size : {size_kb:.1f} KB")
    except Exception as e:
        print(f"[WARN] Could not inspect WAV: {e}")


def playback_audio(path: str):
    """Play back the recorded file via aplay."""
    print("\nPlaying back recording...")
    cmd = ["aplay", path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[ERROR] aplay failed:\n{result.stderr}")
    else:
        print("Playback complete.")


def main():
    parser = argparse.ArgumentParser(description="USB microphone capture test for Jetson")
    parser.add_argument("--list",     action="store_true",  help="List ALSA capture devices and exit")
    parser.add_argument("--duration", type=int, default=3,  help="Recording duration in seconds (default: 3)")
    parser.add_argument("--device",   type=str, default=USB_MIC_DEVICE, help=f"ALSA device (default: {USB_MIC_DEVICE})")
    parser.add_argument("--playback", action="store_true",  help="Play back the recording after capture")
    args = parser.parse_args()

    list_capture_devices()

    if args.list:
        sys.exit(0)

    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(OUTPUT_DIR, f"audio_test_{timestamp}.wav")

    success = record_audio(args.duration, args.device, output_path)

    if success and os.path.exists(output_path):
        print(f"[OK] Saved to: {output_path}\n")
        inspect_wav(output_path)
        if args.playback:
            playback_audio(output_path)
    else:
        print("[FAIL] Recording did not produce a file.")
        sys.exit(1)


if __name__ == "__main__":
    main()
