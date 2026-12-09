"""
Honest re-evaluation of the shipped checkpoint, with no retraining.
Author: Sanchita Sunil

1. Rebuild train.py's validation split (test_size=0.15, random_state=42).
2. Run the model with flip TTA on every validation pair.
3. Split the validation set 50/50 with a fixed seed into a "tune" half and a "test" half.
4. Tune per-class thresholds on the tune half (same grid as train.py) and report
   F1-micro, F1-macro and per-class F1 on the test half.

The "test" half was still used to pick the checkpoint (best val F1 in train.py),
so the numbers are less optimistic than before, but not fully unbiased.

Usage:
    python reevaluate.py --odir /path/to/ODIR-5K/ODIR-5K
(The folder that contains data.xlsx and "Training Images/".)
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from inference_v1 import CLASSES, load_model, predict_proba, preprocess


def build_df(base):
    """Same as train.py's build_df."""
    df = pd.read_excel(os.path.join(base, "data.xlsx"))
    rows = []
    for _, r in df.iterrows():
        left = os.path.join(base, "Training Images", f"{r['ID']}_left.jpg")
        right = os.path.join(base, "Training Images", f"{r['ID']}_right.jpg")
        if os.path.exists(left) and os.path.exists(right):
            rows.append({"left": left, "right": right, "labels": [int(r[c]) for c in CLASSES]})
    return pd.DataFrame(rows)


def tune_thresholds(true, prob):
    """Same grid and rule as train.py."""
    best = []
    for i in range(len(CLASSES)):
        best_f, best_t = 0, 0.5
        for t in np.linspace(0.1, 0.9, 25):
            f = f1_score(true[:, i], (prob[:, i] > t).astype(int), zero_division=0)
            if f > best_f:
                best_f, best_t = f, t
        best.append(best_t)
    return np.array(best)


def scores(y, prob, thr):
    pred = (prob > thr).astype(int)
    return (
        f1_score(y, pred, average="micro", zero_division=0),
        f1_score(y, pred, average="macro", zero_division=0),
        f1_score(y, pred, average=None, zero_division=0),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--odir", required=True)
    ap.add_argument("--seed", type=int, default=0, help="seed for the 50/50 split of the validation set")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df_all = build_df(args.odir)
    _, val_df = train_test_split(df_all, test_size=0.15, random_state=42)
    print(f"All pairs: {len(df_all)} | val pairs: {len(val_df)} | device: {device}")

    model, shipped_thr = load_model(device)
    probs, ys = [], []
    for i, r in enumerate(val_df.itertuples()):
        probs.append(predict_proba(preprocess(r.left).to(device), preprocess(r.right).to(device), model))
        ys.append(r.labels)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(val_df)}")
    prob, y = np.stack(probs), np.array(ys)

    mi, ma, pc = scores(y, prob, shipped_thr)
    print(f"\n[Full val, shipped thresholds (tuned on full val: optimistic)] F1-micro {mi:.4f} | F1-macro {ma:.4f}")

    idx = np.random.default_rng(args.seed).permutation(len(y))
    tune, test = idx[: len(y) // 2], idx[len(y) // 2 :]
    thr = tune_thresholds(y[tune], prob[tune])
    mi2, ma2, pc2 = scores(y[test], prob[test], thr)
    print(f"[Held-out half, thresholds tuned on the other half] F1-micro {mi2:.4f} | F1-macro {ma2:.4f}")
    print(f"  tune n={len(tune)}, test n={len(test)}, seed={args.seed}")
    print("  thresholds:", dict(zip(CLASSES, thr.round(3))))
    print("\nPer-class F1   full-val/shipped   held-out half   positives in held-out half")
    for c, a, b, n in zip(CLASSES, pc, pc2, y[test].sum(0)):
        print(f"  {c}            {a:.3f}              {b:.3f}           {int(n)}")


if __name__ == "__main__":
    main()
