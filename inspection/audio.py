"""
inspection/audio.py
--------------------
Audio capture and spectrogram utilities used by the inspection pipeline.

Public API:
    record_audio_wav(device, duration, output_path) -> bool
    wav_to_spectrogram_b64(wav_path)                -> str
"""

import base64
import io
import subprocess
import wave

STARTUP_TRIM_S = 0.20  # seconds to chop from the start of every live recording (mic startup pop)


def trim_wav(wav_path: str, trim_seconds: float) -> None:
    """Rewrite wav_path in-place, removing the first trim_seconds of audio."""
    with wave.open(wav_path, "rb") as wf:
        params     = wf.getparams()
        sr         = wf.getframerate()
        n_frames   = wf.getnframes()
        skip       = min(int(sr * trim_seconds), n_frames)
        wf.setpos(skip)
        audio_data = wf.readframes(n_frames - skip)

    with wave.open(wav_path, "wb") as wf:
        wf.setparams(params)
        wf.setnframes(0)
        wf.writeframes(audio_data)


def record_audio_wav(device: str, duration: int, output_path: str) -> bool:
    """
    Record audio from an ALSA device into a WAV file.
    48 kHz, stereo, 16-bit signed little-endian PCM (device: hw:0,0).
    Returns True on success.
    """
    cmd = [
        "arecord",
        "-D", device,
        "-f", "S16_LE",
        "-r", "48000",
        "-c", "2",
        "-d", str(duration),
        "-t", "wav",
        output_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=duration + 5)
        if result.returncode != 0:
            print(f"[WARN] arecord failed: {result.stderr.strip()}")
            return False
        return True
    except subprocess.TimeoutExpired:
        print("[WARN] Audio recording timed out.")
        return False
    except FileNotFoundError:
        print("[WARN] 'arecord' not found — skipping audio.")
        return False


def wav_to_spectrogram_b64(wav_path: str) -> str:
    """
    Generate a mel spectrogram PNG from a WAV file and return it as a
    base64-encoded string.  Axis-free, tight layout — renders cleanly
    as a small panel image in the UI.
    """
    import numpy as np
    import librosa
    import librosa.display
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y, sr = librosa.load(wav_path, sr=None, mono=True)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=sr // 2)
    S_dB = librosa.power_to_db(S, ref=np.max)

    fig, ax = plt.subplots(1, 1)
    librosa.display.specshow(S_dB, sr=sr, x_axis=None, y_axis=None, ax=ax)
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, dpi=100)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")
