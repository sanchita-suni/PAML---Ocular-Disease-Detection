"""
Torch-free image preprocessing shared by training, data preparation and inference.
Author: Sanchita Sunil
"""

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Fundus crop
# ---------------------------------------------------------------------------
def fundus_mask_small(rgb: np.ndarray, thresh: int = 15, max_side: int = 512):
    """
    Mask of the illuminated field of view (largest bright component), computed on a
    downscaled copy to keep memory low. Returns (mask, scale) with mask.shape = scaled image.
    """
    scale = min(1.0, max_side / max(rgb.shape[:2]))
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    gray = cv2.GaussianBlur(small.max(axis=2), (5, 5), 0)
    mask = (gray > thresh).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return np.zeros_like(mask), scale
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (lab == biggest).astype(np.uint8), scale


def crop_fundus(rgb: np.ndarray, size: int) -> np.ndarray:
    """Crop to the fundus field of view's bounding box, resize the long side to `size`, pad to a black square."""
    m, scale = fundus_mask_small(rgb)
    if m.sum() > 100:
        x, y, w, h = cv2.boundingRect(m)
        x0, y0 = int(x / scale), int(y / scale)
        x1, y1 = min(rgb.shape[1], int(np.ceil((x + w) / scale))), min(rgb.shape[0], int(np.ceil((y + h) / scale)))
        rgb = rgb[y0:y1, x0:x1]
    h, w = rgb.shape[:2]
    f = size / max(h, w)
    nh, nw = max(1, round(h * f)), max(1, round(w * f))
    rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[(size - nh) // 2 : (size - nh) // 2 + nh, (size - nw) // 2 : (size - nw) // 2 + nw] = rgb
    return canvas


def to_left_orientation(rgb: np.ndarray, eye: str) -> np.ndarray:
    """Mirror right-eye images so both eyes share the same anatomical layout."""
    return rgb[:, ::-1].copy() if eye == "right" else rgb


def jpeg_roundtrip(rgb: np.ndarray, quality: int = 95) -> np.ndarray:
    """
    Encode/decode as JPEG exactly like the training cache (scripts/prepare_data.py), so that
    inference sees the same pixel statistics as training. The model turned out to be sensitive
    to this (see README, limitations).
    """
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
