"""
Inference for the v2 dual-eye ODIR-5K model. Author: Sanchita Sunil

    from inference import predict
    out = predict("123_left.jpg", "123_right.jpg")
    if out["rejected"]: print(out["reasons"])
    else: print(out["detected_names"])

Pipeline (the same as training): fundus check -> crop to the fundus circle -> resize ->
mirror the right eye into left-eye orientation -> JPEG q95 round-trip (as in the cache) -> ImageNet normalisation -> DualEyeNet -> per-class thresholds.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from odir import CLASS_NAMES, CLASSES
from odir.data import normalize
from odir.fundus_check import check_fundus
from odir.gradcam import gradcam_pair, overlay
from odir.model import DualEyeNet
from odir.preprocess import crop_fundus, jpeg_roundtrip, to_left_orientation

HERE = Path(__file__).resolve().parent
LOCAL_DIR = Path(os.environ.get("ODIR_MODEL_DIR", HERE / "checkpoints" / "v2"))
# Hugging Face model repo with model.pth and config.json. Override with the HF_MODEL_REPO env var.
HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "sanchita-suni/odir5k-dual-eye-convnext")


def _file(name: str) -> str:
    local = LOCAL_DIR / name
    if local.exists():
        return str(local)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=HF_MODEL_REPO, filename=name)


@lru_cache(maxsize=1)
def load_model(device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.load(open(_file("config.json")))
    model = DualEyeNet(cfg["variant"], cfg["backbone"], pretrained=False, img_size=cfg["img_size"])
    model.load_state_dict(torch.load(_file("model.pth"), map_location="cpu", weights_only=True), strict=True)
    model.eval().to(device)
    return model, cfg, device


def to_rgb(img) -> np.ndarray:
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    if isinstance(img, Image.Image):
        return np.array(img.convert("RGB"))
    a = np.asarray(img)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    return np.ascontiguousarray(a[..., :3]).astype(np.uint8)


def prepare_eye(img, eye: str, size: int) -> tuple[np.ndarray, torch.Tensor]:
    """Returns (cropped RGB in original orientation, model input tensor (1,3,S,S))."""
    crop = crop_fundus(to_rgb(img), size)
    # Same order as the training cache: crop -> mirror (right eye) -> JPEG q95 round-trip.
    model_view = jpeg_roundtrip(to_left_orientation(crop, eye))
    return crop, normalize(model_view)[None]


def predict(left_img, right_img, check: bool = True) -> dict:
    """
    Returns a dict. If an input fails the fundus check: {"rejected": True, "reasons": {eye: [...]}}.
    Otherwise:
      probabilities {code: p}, thresholds {code: t}, labels {code: 0/1},
      detected [codes sorted by p], detected_names, is_normal, rejected=False
    """
    model, cfg, device = load_model()
    imgs = {"left": to_rgb(left_img), "right": to_rgb(right_img)}
    if check:
        reasons = {}
        for eye, im in imgs.items():
            ok, why, _ = check_fundus(im)
            if not ok:
                reasons[eye] = why
        if reasons:
            return {"rejected": True, "reasons": reasons}

    size = cfg["img_size"]
    _, L = prepare_eye(imgs["left"], "left", size)
    _, R = prepare_eye(imgs["right"], "right", size)
    with torch.no_grad():
        p = torch.sigmoid(model(L.to(device), R.to(device)).float())[0].cpu().numpy()
    thr = np.array(cfg["thresholds"])
    labels = (p > thr).astype(int)
    detected = sorted([c for c, y in zip(CLASSES, labels) if y], key=lambda c: -p[CLASSES.index(c)])
    return {
        "rejected": False,
        "probabilities": {c: float(v) for c, v in zip(CLASSES, p)},
        "thresholds": {c: float(t) for c, t in zip(CLASSES, thr)},
        "labels": {c: int(y) for c, y in zip(CLASSES, labels)},
        "detected": detected,
        "detected_names": [CLASS_NAMES[c] for c in detected],
        "is_normal": not any(c != "N" for c in detected),
    }


def gradcam(left_img, right_img, class_code: str) -> tuple[np.ndarray, np.ndarray]:
    """Grad-CAM overlays (uint8 RGB) for both eyes, on the cropped images in their original orientation."""
    model, cfg, device = load_model()
    size = cfg["img_size"]
    crop_l, L = prepare_eye(left_img, "left", size)
    crop_r, R = prepare_eye(right_img, "right", size)
    cl, cr = gradcam_pair(model, L.to(device), R.to(device), CLASSES.index(class_code))
    return overlay(crop_l, cl), overlay(crop_r, cr[:, ::-1])  # un-mirror the right-eye CAM


if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) != 3:
        raise SystemExit("usage: python inference.py LEFT_IMAGE RIGHT_IMAGE")
    t0 = time.time()
    out = predict(sys.argv[1], sys.argv[2])
    print(f"({time.time() - t0:.1f}s)")
    if out["rejected"]:
        print("Rejected: not recognised as fundus photographs:", out["reasons"])
    else:
        for c in CLASSES:
            print(f"  {c} {CLASS_NAMES[c]:<34} p={out['probabilities'][c]:.3f}  thr={out['thresholds'][c]:.2f}  -> {out['labels'][c]}")
        print("Detected:", out["detected_names"] or "nothing above threshold", "| normal:", out["is_normal"])
