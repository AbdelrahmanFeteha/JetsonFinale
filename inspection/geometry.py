import numpy as np
import cv2
from skimage.morphology import skeletonize


def extract_skeleton_features(mask_u8_255: np.ndarray):
    """
    Compute crack geometry from a binary mask.

    Args:
        mask_u8_255: HxW uint8 array with values 0 or 255.

    Returns:
        length_px, avg_width_px, max_width_px, n_branches
    """
    binary = (mask_u8_255 > 0).astype(np.uint8)
    if np.count_nonzero(binary) == 0:
        return 0, 0.0, 0.0, 0

    skel = skeletonize(binary > 0).astype(np.uint8)
    length_px = int(np.count_nonzero(skel))
    if length_px == 0:
        return 0, 0.0, 0.0, 0

    dist = cv2.distanceTransform(binary * 255, cv2.DIST_L2, 5)
    ys, xs = np.where(skel > 0)
    widths = dist[ys, xs] * 2.0 if len(xs) else np.array([0.0], dtype=np.float32)
    avg_w = float(np.mean(widths)) if widths.size else 0.0
    max_w = float(np.max(widths)) if widths.size else 0.0

    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    neigh = cv2.filter2D(skel, -1, kernel)
    branch = (neigh >= 3) & (skel > 0)
    n_branches = int(np.count_nonzero(branch))

    return length_px, avg_w, max_w, n_branches


def classify_severity(length_px, avg_width_px, max_width_px, n_branches, mask_area_px, W, H):
    """
    Compute a normalized severity score and label.

    Returns:
        (score: float, level: str)  where level is 'Minor', 'Moderate', or 'Severe'.
    """
    alpha, beta, gamma, delta = 0.3, 0.3, 0.3, 0.1

    max_area = W * H * 0.5
    max_len  = W * 1.5
    max_w    = 50.0
    max_b    = 20.0

    A_n = mask_area_px / max(max_area, 1)
    L_n = length_px    / max(max_len, 1)
    W_n = max_width_px / max(max_w, 1e-6)
    B_n = n_branches   / max(max_b, 1)

    score = alpha * A_n + beta * L_n + gamma * W_n + delta * B_n

    if score < 0.30:
        level = "Minor"
    elif score < 0.60:
        level = "Moderate"
    else:
        level = "Severe"

    return float(score), level
