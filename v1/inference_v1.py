"""
Inference for the dual-eye ODIR-5K classifier trained by train.py.

Author: Sanchita Sunil

The model definition below is a copy of the one in train.py: same layer names
and shapes, so the saved state_dict loads with strict=True. Keep the two in sync.
train.py is not imported, because importing it downloads the dataset and starts training.

Usage:
    from inference import predict
    out = predict("123_left.jpg", "123_right.jpg")
    print(out["detected_names"])
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image

# ---------------------------------------------------------------------------
# Constants (from train.py)
# ---------------------------------------------------------------------------
IMG_SIZE = 384
CLASSES = ["N", "D", "G", "C", "A", "H", "M", "O"]
NUM_CLASSES = len(CLASSES)
CLASS_NAMES = {
    "N": "Normal",
    "D": "Diabetic retinopathy",
    "G": "Glaucoma",
    "C": "Cataract",
    "A": "Age-related macular degeneration",
    "H": "Hypertensive retinopathy",
    "M": "Pathological myopia",
    "O": "Other diseases / abnormalities",
}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

HERE = Path(__file__).resolve().parent.parent  # repo root, where the v1 weights live
WEIGHTS_FILE = "best_optimized_model.pth"
THRESHOLDS_FILE = "best_thresholds.npy"
# Hugging Face model repo that hosts the weights. Override with the HF_MODEL_REPO env var.
HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "sanchita-suni/odir5k-dual-eye-convnext")


# ---------------------------------------------------------------------------
# Model (identical to train.py)
# ---------------------------------------------------------------------------
class GatedCrossAttn(nn.Module):
    def __init__(self, dim=512, heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=0.2, batch_first=True)
        self.gate = nn.Parameter(torch.ones(1))
        self.norm = nn.LayerNorm(dim)

    def forward(self, q, k):
        out, _ = self.attn(q, k, k)
        return self.norm(q + self.gate * out)


class DualCNN(nn.Module):
    def __init__(self, pretrained: bool = False):
        super().__init__()
        # One ConvNeXt-Base backbone, with weights shared by both eyes.
        self.bb = timm.create_model("convnext_base", pretrained=pretrained, num_classes=0)
        dim = self.bb.num_features
        self.left_proj = nn.Linear(dim, 512)
        self.right_proj = nn.Linear(dim, 512)
        self.cross_lr = GatedCrossAttn(512)
        self.cross_rl = GatedCrossAttn(512)
        self.fc = nn.Sequential(
            nn.Linear(512 * 3, 512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(256, NUM_CLASSES),
        )

    def forward(self, L, R):
        Lp = self.left_proj(self.bb(L)).unsqueeze(1)
        Rp = self.right_proj(self.bb(R)).unsqueeze(1)
        Lx = self.cross_lr(Lp, Rp)
        Rx = self.cross_rl(Rp, Lp)
        fused = (Lx + Rx).squeeze(1) / 2
        return self.fc(torch.cat([Lx.squeeze(1), Rx.squeeze(1), fused], dim=1))


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _local_or_hub(filename: str) -> str:
    """Use a real local file if present (not a Git LFS pointer), else download from the Hub."""
    local = HERE / filename
    if local.exists():
        with open(local, "rb") as f:
            is_lfs_pointer = f.read(40).startswith(b"version https://git-lfs")
        if not is_lfs_pointer:
            return str(local)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=HF_MODEL_REPO, filename=filename)


@lru_cache(maxsize=1)
def load_model(device: str = "cpu"):
    model = DualCNN(pretrained=False)
    state = torch.load(_local_or_hub(WEIGHTS_FILE), map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    thresholds = np.load(_local_or_hub(THRESHOLDS_FILE)).astype(np.float32)
    assert thresholds.shape == (NUM_CLASSES,), thresholds.shape
    return model, thresholds


# ---------------------------------------------------------------------------
# Preprocessing (equivalent to train.py's val_tf: A.Resize + A.Normalize + ToTensorV2)
# ---------------------------------------------------------------------------
def to_rgb_array(img) -> np.ndarray:
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    if isinstance(img, Image.Image):
        return np.array(img.convert("RGB"))
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return arr[..., :3].astype(np.uint8)


def preprocess(img) -> torch.Tensor:
    """Image -> normalised (1, 3, 384, 384) float tensor."""
    arr = cv2.resize(to_rgb_array(img), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    arr = (arr.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_proba(L: torch.Tensor, R: torch.Tensor, model) -> np.ndarray:
    """Horizontal-flip TTA, as in train.py: mean of sigmoid(orig) and sigmoid(flipped)."""
    Lb = torch.cat([L, torch.flip(L, [-1])])
    Rb = torch.cat([R, torch.flip(R, [-1])])
    probs = torch.sigmoid(model(Lb, Rb)).cpu().numpy()
    return probs.mean(axis=0)


def predict(left_img, right_img, device: str = "cpu") -> dict:
    """
    left_img / right_img: file path, PIL image or HxWx3 uint8 array.

    Returns a dict with:
      probabilities  {code: prob}
      thresholds     {code: threshold}
      labels         {code: 0/1}         (prob > threshold, as in train.py)
      detected       [codes]             sorted by probability, highest first
      detected_names [full names]
      is_normal      True if only N is detected, or nothing crosses its threshold
    """
    model, thr = load_model(device)
    L, R = preprocess(left_img).to(device), preprocess(right_img).to(device)
    p = predict_proba(L, R, model)
    labels = (p > thr).astype(int)
    detected = sorted([c for c, y in zip(CLASSES, labels) if y], key=lambda c: -p[CLASSES.index(c)])
    diseases = [c for c in detected if c != "N"]
    return {
        "probabilities": {c: float(v) for c, v in zip(CLASSES, p)},
        "thresholds": {c: float(t) for c, t in zip(CLASSES, thr)},
        "labels": {c: int(y) for c, y in zip(CLASSES, labels)},
        "detected": detected,
        "detected_names": [CLASS_NAMES[c] for c in detected],
        "is_normal": len(diseases) == 0,
    }


# ---------------------------------------------------------------------------
# Grad-CAM over the last ConvNeXt stage, for each eye
# ---------------------------------------------------------------------------
def gradcam(left_img, right_img, class_code: str, device: str = "cpu"):
    """
    Grad-CAM for one class, for both eyes. No TTA, original orientation.
    Returns (left_cam, right_cam), each a 384x384 float array in [0, 1].
    """
    model, _ = load_model(device)
    idx = CLASSES.index(class_code)
    acts = []
    hook = model.bb.stages[-1].register_forward_hook(lambda m, i, o: acts.append(o))
    try:
        L, R = preprocess(left_img).to(device), preprocess(right_img).to(device)
        with torch.enable_grad():
            logit = model(L, R)[0, idx]
            # The shared backbone runs on L first, then R, so acts = [left, right].
            grads = torch.autograd.grad(logit, acts)
    finally:
        hook.remove()

    cams = []
    for a, g in zip(acts, grads):
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * a).sum(dim=1))[0].detach().cpu().numpy()
        cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        cam = cam / cam.max() if cam.max() > 0 else cam
        cams.append(cam)
    return cams[0], cams[1]


def overlay(img, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Draw a jet-coloured CAM over the 384x384 resized image. Returns uint8 RGB."""
    base = cv2.resize(to_rgb_array(img), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8((1 - alpha) * base + alpha * heat)


if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) == 3:
        left, right = sys.argv[1], sys.argv[2]
    else:
        print("No images given: running on random dummy images (shape and load check only).")
        rng = np.random.default_rng(0)
        left = rng.integers(0, 255, (600, 700, 3), dtype=np.uint8)
        right = rng.integers(0, 255, (600, 700, 3), dtype=np.uint8)

    t0 = time.time()
    model, thr = load_model()
    print(f"Loaded model in {time.time() - t0:.1f}s | params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    print("Thresholds:", dict(zip(CLASSES, thr.round(3))))
    t0 = time.time()
    out = predict(left, right)
    print(f"Predict (2-view TTA) in {time.time() - t0:.1f}s")
    for c in CLASSES:
        print(f"  {c} {CLASS_NAMES[c]:<34} p={out['probabilities'][c]:.3f}  thr={out['thresholds'][c]:.3f}  ->  {out['labels'][c]}")
    print("Detected:", out["detected_names"] or "none above threshold", "| normal:", out["is_normal"])
    t0 = time.time()
    lc, rc = gradcam(left, right, out["detected"][0] if out["detected"] else "N")
    print(f"Grad-CAM in {time.time() - t0:.1f}s | shapes {lc.shape} {rc.shape}")
