"""
Metrics and threshold tuning. Author: Sanchita Sunil

ODIR score: the official ODIR-2019 metric flattens the (patients x 8) label and prediction
matrices and averages Cohen's kappa, F1 and ROC-AUC computed on the flattened vectors.
The official script binarises at 0.5. We report it with our tuned thresholds and at 0.5.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, cohen_kappa_score, f1_score, roc_auc_score

from . import CLASSES

THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def tune_thresholds(y: np.ndarray, p: np.ndarray, grid=THRESHOLD_GRID) -> np.ndarray:
    """Per-class threshold maximising that class's F1 (ties -> threshold closest to 0.5)."""
    thr = np.full(y.shape[1], 0.5)
    for i in range(y.shape[1]):
        f1s = np.array([f1_score(y[:, i], (p[:, i] > t).astype(int), zero_division=0) for t in grid])
        best = np.flatnonzero(f1s == f1s.max())
        thr[i] = grid[best[np.argmin(np.abs(grid[best] - 0.5))]]
    return thr


def odir_score(y: np.ndarray, p: np.ndarray, thr) -> dict:
    yf, pf = y.ravel(), p.ravel()
    bf = (p > np.asarray(thr)).astype(int).ravel()
    kappa = cohen_kappa_score(yf, bf)
    f1 = f1_score(yf, bf, average="micro")
    auc = roc_auc_score(yf, pf)
    return {"kappa": float(kappa), "f1": float(f1), "auc": float(auc), "score": float((kappa + f1 + auc) / 3)}


def compute_metrics(y: np.ndarray, p: np.ndarray, thr) -> dict:
    thr = np.broadcast_to(np.asarray(thr, dtype=float), (y.shape[1],))
    pred = (p > thr).astype(int)
    per_f1 = f1_score(y, pred, average=None, zero_division=0)
    per_auc = [roc_auc_score(y[:, i], p[:, i]) if 0 < y[:, i].sum() < len(y) else float("nan") for i in range(y.shape[1])]
    per_ap = [average_precision_score(y[:, i], p[:, i]) if y[:, i].sum() > 0 else float("nan") for i in range(y.shape[1])]
    return {
        "n": int(len(y)),
        "f1_micro": float(f1_score(y, pred, average="micro", zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "mAP": float(np.nanmean(per_ap)),
        "auc_macro": float(np.nanmean(per_auc)),
        "odir": odir_score(y, p, thr),
        "odir_at_0.5": odir_score(y, p, 0.5),
        "per_class": {
            c: {"f1": float(per_f1[i]), "auc": float(per_auc[i]), "ap": float(per_ap[i]),
                "threshold": float(thr[i]), "support": int(y[:, i].sum())}
            for i, c in enumerate(CLASSES)
        },
    }
