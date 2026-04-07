import base64

import cv2
import numpy as np
import torch
from PIL import Image

from .models import CLS_TF, SEG_TF
from .geometry import extract_skeleton_features, classify_severity


def infer_frame(
    frame_bgr: np.ndarray,
    seg_model,
    cls_model,
    device: str,
    seg_threshold: float,
    class_threshold: float,
    min_mask_area_px: int,
):
    """
    Run classification then (if crack detected) segmentation + severity analysis.

    Returns:
        prob_crack, has_crack, sev_score, sev_level, features, mask_area_px, mask
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)

    # --- Classification ---
    x = CLS_TF(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = cls_model(x).squeeze(1)
        # Training convention: output = P(no-crack), so P(crack) = 1 - sigmoid(logits)
        prob_crack = 1.0 - torch.sigmoid(logits).cpu().item()

    if prob_crack < class_threshold:
        return prob_crack, False, None, None, None, 0, None

    # --- Segmentation ---
    s = SEG_TF(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        out = seg_model(s)
        prob = torch.sigmoid(out)[0, 0].cpu().numpy()

    H, W = frame_bgr.shape[:2]
    mask_small = (prob > seg_threshold).astype(np.uint8) * 255
    mask = cv2.resize(mask_small, (W, H), interpolation=cv2.INTER_LINEAR)
    mask = (mask > 127).astype(np.uint8) * 255

    mask_area = int(np.count_nonzero(mask))
    if mask_area < min_mask_area_px:
        return prob_crack, False, None, None, None, mask_area, mask

    # --- Severity ---
    length_px, avg_w, max_w, n_branches = extract_skeleton_features(mask)
    sev_score, sev_level = classify_severity(length_px, avg_w, max_w, n_branches, mask_area, W, H)

    features = {
        "mask_area_px":  mask_area,
        "length_px":     int(length_px),
        "avg_width_px":  float(avg_w),
        "max_width_px":  float(max_w),
        "branch_points": int(n_branches),
    }

    return prob_crack, True, sev_score, sev_level, features, mask_area, mask


def bgr_to_base64_jpeg(frame_bgr: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode frame.")
    return base64.b64encode(buf.tobytes()).decode("utf-8")
