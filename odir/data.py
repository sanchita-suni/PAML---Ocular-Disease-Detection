"""
Data pipeline for v2: fundus cropping, laterality normalisation, patient-level
iterative stratification, and the training Dataset with augmentations.
Author: Sanchita Sunil
"""

from __future__ import annotations

import os

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import CLASSES
from .preprocess import crop_fundus, to_left_orientation  # noqa: F401

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Patients whose diagnostic keywords say an image is not a usable fundus photo.
NON_FUNDUS_KEYWORDS = ("anterior segment image", "no fundus image")


# ---------------------------------------------------------------------------
# Patient table
# ---------------------------------------------------------------------------
def load_patients(odir_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (kept, excluded) patient tables from data.xlsx."""
    df = pd.read_excel(os.path.join(odir_dir, "data.xlsx"))
    img_dir = os.path.join(odir_dir, "Training Images")
    rows, excluded = [], []
    for _, r in df.iterrows():
        pid = int(r["ID"])
        left, right = os.path.join(img_dir, f"{pid}_left.jpg"), os.path.join(img_dir, f"{pid}_right.jpg")
        kw = f"{r['Left-Diagnostic Keywords']} | {r['Right-Diagnostic Keywords']}".lower()
        rec = {"id": pid, "left": f"{pid}_left.jpg", "right": f"{pid}_right.jpg", **{c: int(r[c]) for c in CLASSES}}
        if not (os.path.exists(left) and os.path.exists(right)):
            excluded.append({**rec, "reason": "missing image"})
        elif any(k in kw for k in NON_FUNDUS_KEYWORDS):
            excluded.append({**rec, "reason": "non-fundus image (keywords)"})
        else:
            rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(excluded)


# ---------------------------------------------------------------------------
# Iterative stratification (Sechidis, Tsoumakas & Vlahavas, 2011)
# ---------------------------------------------------------------------------
def iterative_stratification(Y: np.ndarray, proportions, seed: int = 42) -> np.ndarray:
    """
    Assign each row of the binary label matrix Y (n x k) to a fold so that every
    label's positives are spread across folds in the given proportions.
    Returns an array of fold indices.
    """
    rng = np.random.default_rng(seed)
    n, k = Y.shape
    props = np.asarray(proportions, dtype=float)
    props = props / props.sum()
    folds = np.full(n, -1)
    remaining = np.ones(n, dtype=bool)
    desired_total = props * n
    desired_label = np.outer(props, Y.sum(axis=0))  # (n_folds, k)

    while remaining.any():
        counts = Y[remaining].sum(axis=0)
        if counts.sum() == 0:
            # Rows without any positive label: fill folds by remaining capacity.
            for i in rng.permutation(np.where(remaining)[0]):
                f = int(np.argmax(desired_total))
                folds[i] = f
                desired_total[f] -= 1
                remaining[i] = False
            break
        counts = np.where(counts == 0, np.inf, counts)
        label = int(np.argmin(counts))  # rarest label among the remaining rows
        idx = np.where(remaining & (Y[:, label] == 1))[0]
        for i in rng.permutation(idx):
            d = desired_label[:, label]
            cand = np.flatnonzero(d == d.max())
            if len(cand) > 1:
                t = desired_total[cand]
                cand = cand[t == t.max()]
            f = int(rng.choice(cand))
            folds[i] = f
            desired_label[f] -= Y[i]
            desired_total[f] -= 1
            remaining[i] = False
    return folds


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def _augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rotation +-15 deg, scale 0.9-1.1, small shift, brightness/contrast and colour jitter."""
    h, w = img.shape[:2]
    ang = rng.uniform(-15, 15)
    sc = rng.uniform(0.9, 1.1)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[:, 2] += rng.uniform(-0.03, 0.03, 2) * np.array([w, h])
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    x = img.astype(np.float32)
    if rng.random() < 0.8:  # brightness / contrast
        x = (x - x.mean()) * rng.uniform(0.8, 1.2) + x.mean() * rng.uniform(0.8, 1.2)
    if rng.random() < 0.5:  # per-channel colour gain (mild white-balance shift)
        x = x * rng.uniform(0.92, 1.08, 3)
    if rng.random() < 0.3:  # saturation
        g = x.mean(axis=2, keepdims=True)
        x = g + (x - g) * rng.uniform(0.8, 1.2)
    return np.clip(x, 0, 255).astype(np.uint8)


def normalize(img: np.ndarray) -> torch.Tensor:
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class PairDataset(Dataset):
    """
    Reads pre-cropped images from cache_dir (written by scripts/prepare_data.py),
    which are already laterality-normalised (right eyes mirrored).
    """

    def __init__(self, df: pd.DataFrame, cache_dir: str, img_size: int, train: bool, seed: int = 42):
        self.df = df.reset_index(drop=True)
        self.cache_dir = cache_dir
        self.img_size = img_size
        self.train = train
        self.seed = seed
        self.epoch = 0
        self.Y = self.df[CLASSES].to_numpy(np.float32)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return len(self.df)

    def _load(self, name):
        img = cv2.imread(os.path.join(self.cache_dir, name), cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        L, R = self._load(r["left"]), self._load(r["right"])
        if self.train:
            # Deterministic per (seed, epoch, index): reproducible regardless of worker count.
            rng = np.random.default_rng([self.seed, self.epoch, i])
            L, R = _augment(L, rng), _augment(R, rng)
        if L.shape[0] != self.img_size:
            L = cv2.resize(L, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            R = cv2.resize(R, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        return normalize(L), normalize(R), torch.from_numpy(self.Y[i])
