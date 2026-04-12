"""
inspection/audio_inference.py
------------------------------
1D CNN inference for binary crack detection from audio (Cracked vs Intact).

Public API:
    run_crack_detection(wav_path, weights_path="best_model.pt") -> dict
"""

import numpy as np
import torch
import torch.nn as nn
import librosa


# ── CNN1D ─────────────────────────────────────────────────────────────────────
# Copied verbatim from Classifier_1DCNN.py (shafie25/ImpactSounding).
# Do NOT modify this class — it must match the architecture that produced the
# saved weights exactly.

DROPOUT = 0.3

class CNN1D(nn.Module):
    """
    Four convolutional blocks with increasing channel depth and
    stride-based spatial downsampling, followed by global average
    pooling and a two-layer MLP classifier head.

    Input:  (B, 1, 4410)
    Output: (B, 2) logits

    Conv block structure:
        Conv1d → BatchNorm1d → ReLU

    Receptive field grows with each layer: the first layer uses
    a large kernel (64) to capture multi-millisecond patterns
    (e.g., attack transient), later layers use smaller kernels
    to refine those representations.
    """
    def __init__(self, dropout=DROPOUT):
        super().__init__()

        self.conv_blocks = nn.Sequential(
            # Block 1: capture broad temporal patterns (64 samples ~ 3ms)
            nn.Conv1d(1,   32,  kernel_size=64, stride=4, padding=32), nn.BatchNorm1d(32),  nn.ReLU(),
            # Block 2: mid-level features
            nn.Conv1d(32,  64,  kernel_size=32, stride=2, padding=16), nn.BatchNorm1d(64),  nn.ReLU(),
            # Block 3: higher-level features
            nn.Conv1d(64,  128, kernel_size=16, stride=2, padding=8),  nn.BatchNorm1d(128), nn.ReLU(),
            # Block 4: abstract representations
            nn.Conv1d(128, 256, kernel_size=8,  stride=2, padding=4),  nn.BatchNorm1d(256), nn.ReLU(),
        )

        # Global average pooling collapses the time dimension to a single
        # vector per sample — robust to slight length variations
        self.gap = nn.AdaptiveAvgPool1d(1)   # (B, 256, T) → (B, 256, 1)

        self.classifier = nn.Sequential(
            nn.Flatten(),           # (B, 256)
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        x = self.conv_blocks(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x


# ── Constants ─────────────────────────────────────────────────────────────────

SAMPLE_RATE = 22050
NUM_SAMPLES = 4410   # 0.20 s per chunk at 22050 Hz; class index 0=Cracked, 1=Intact

# ── Model cache (loaded once per process per weights path) ────────────────────

_model_cache: dict = {}


def _load_model(weights_path: str) -> CNN1D:
    if weights_path not in _model_cache:
        model = CNN1D()
        state = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        _model_cache[weights_path] = model
    return _model_cache[weights_path]


# ── Public API ────────────────────────────────────────────────────────────────

def run_crack_detection(wav_path: str, weights_path: str = "best_model.pt") -> dict:
    """
    Run 1D CNN crack detection on a WAV file.

    Parameters
    ----------
    wav_path     : path to the WAV file to analyse
    weights_path : path to best_model.pt

    Returns
    -------
    {
        "has_crack":             bool,   # True if majority vote → Cracked
        "confidence":            float,  # mean softmax prob of winning class
        "dominant_frequency_hz": float,  # Hz of FFT peak (DC excluded)
    }
    """
    # 1. Load audio at the training sample rate, downmix to mono
    signal, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)

    # 2. Segment into non-overlapping 4410-sample chunks; drop last incomplete chunk
    n_chunks = len(signal) // NUM_SAMPLES
    if n_chunks == 0:
        raise ValueError(
            f"Audio too short: {len(signal)} samples, need at least {NUM_SAMPLES}."
        )
    chunks = signal[: n_chunks * NUM_SAMPLES].reshape(n_chunks, NUM_SAMPLES)

    # 3. Build input tensor: (N, 1, 4410)
    x = torch.tensor(chunks, dtype=torch.float32).unsqueeze(1)

    # 4. Forward pass — no gradients needed at inference
    model = _load_model(weights_path)
    with torch.no_grad():
        logits = model(x)                      # (N, 2)
        probs  = torch.softmax(logits, dim=1)  # (N, 2)
        preds  = probs.argmax(dim=1)           # (N,)  0=Cracked, 1=Intact

    # 5. Majority vote across chunks
    votes         = preds.numpy()
    vote_counts   = np.bincount(votes, minlength=2)  # [n_cracked, n_intact]
    winning_class = int(vote_counts.argmax())
    confidence    = float(probs[:, winning_class].mean().item())

    # 6. Dominant frequency — FFT on the full signal, skip DC bin (index 0)
    fft_mag     = np.abs(np.fft.rfft(signal))
    freqs       = np.fft.rfftfreq(len(signal), d=1.0 / SAMPLE_RATE)
    peak_bin    = int(np.argmax(fft_mag[1:]) + 1)  # +1 offsets the DC skip
    dominant_hz = float(freqs[peak_bin])

    return {
        "has_crack":             winning_class == 0,
        "confidence":            confidence,
        "dominant_frequency_hz": dominant_hz,
    }
