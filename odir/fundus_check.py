"""
Heuristic "is this a retinal fundus photograph?" check. Author: Sanchita Sunil

A colour fundus photo has (1) a bright, roughly circular field of view, (2) dark corners
outside it, and (3) a red/orange colour profile inside it. The thresholds in THRESHOLDS were
calibrated on train-split images only (scripts/calibrate_fundus_check.py) and checked on the test
split. This is a sanity filter against obviously wrong inputs, not a quality or OOD guarantee.
"""

from __future__ import annotations

import cv2
import numpy as np

from .preprocess import fundus_mask_small

THRESHOLDS = {
    "corner_max": 40.0,  # brightest of the 4 corner patches (median of max-channel), 0-255
    "fov_min": 0.18,  # field-of-view area / image area
    "fov_max": 0.97,
    "fill_min": 0.50,  # FOV area / area of its minimum enclosing circle
    "red_frac_min": 0.33,  # mean R / (R + G + B) inside the FOV
    "rb_ratio_min": 1.05,  # mean R / mean B inside the FOV
}


def fundus_features(rgb: np.ndarray) -> dict:
    rgb = np.asarray(rgb)[..., :3].astype(np.uint8)
    scale = 256 / max(rgb.shape[:2])
    img = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    h, w = img.shape[:2]
    mx = img.max(axis=2)
    p = max(4, int(0.06 * min(h, w)))
    corners = [mx[:p, :p], mx[:p, -p:], mx[-p:, :p], mx[-p:, -p:]]
    corner_max = float(max(np.median(c) for c in corners))

    mask, _ = fundus_mask_small(img, max_side=256)
    area = float(mask.sum())
    fov = area / (h * w)
    fill = 0.0
    if area > 0:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        (_, _), r = cv2.minEnclosingCircle(max(cnts, key=cv2.contourArea))
        fill = area / (np.pi * r * r + 1e-6)
    if area > 0:
        m = mask.astype(bool)
        R, G, B = (img[..., i][m].astype(np.float64).mean() for i in range(3))
    else:
        R = G = B = 0.0
    return {
        "corner_max": corner_max,
        "fov": fov,
        "fill": float(fill),
        "red_frac": float(R / (R + G + B + 1e-6)),
        "rb_ratio": float(R / (B + 1e-6)),
    }


def check_fundus(rgb: np.ndarray, thresholds: dict = THRESHOLDS) -> tuple[bool, list[str], dict]:
    """Return (is_fundus, reasons_if_rejected, features)."""
    f = fundus_features(rgb)
    t = thresholds
    reasons = []
    if f["corner_max"] > t["corner_max"]:
        reasons.append("no dark border around the image (fundus photos have black corners)")
    if not (t["fov_min"] <= f["fov"] <= t["fov_max"]):
        reasons.append("no bright, bounded field of view")
    elif f["fill"] < t["fill_min"]:
        reasons.append("the bright region is not circular")
    if f["red_frac"] < t["red_frac_min"] or f["rb_ratio"] < t["rb_ratio_min"]:
        reasons.append("colours do not match the red/orange profile of a retina")
    return len(reasons) == 0, reasons, f
