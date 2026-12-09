"""
Calibrate / test the fundus input check. Author: Sanchita Sunil

    python scripts/calibrate_fundus_check.py --odir C:/dev/odir5k_data/ODIR-5K/ODIR-5K --split train
    python scripts/calibrate_fundus_check.py --odir ... --split test --report results/fundus_check.json

On --split train: prints feature percentiles (used to set THRESHOLDS by hand).
On --split test: reports false rejections on real fundus images and the result on non-fundus inputs.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from odir.fundus_check import THRESHOLDS, check_fundus, fundus_features  # noqa: E402


def load_raw(path):
    # Reduced decode (1/4 size) is fast and enough for a 256-px check.
    img = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_4)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def non_fundus_inputs(odir):
    rng = np.random.default_rng(0)
    out = {
        "uniform noise": rng.integers(0, 256, (480, 640, 3), dtype=np.uint8),
        "gaussian noise (dark)": np.clip(rng.normal(40, 30, (512, 512, 3)), 0, 255).astype(np.uint8),
        "flat grey": np.full((400, 400, 3), 128, np.uint8),
        "white disc on black (grey)": cv2.circle(np.zeros((512, 512, 3), np.uint8), (256, 256), 230, (200, 200, 200), -1),
    }
    import matplotlib

    sample = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "sample_data")
    for name in ("grace_hopper.jpg", "Minduka_Present_Blue_Pack.png", "logo2.png"):
        p = os.path.join(sample, name)
        if os.path.exists(p):
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            out[f"photo: {name}"] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # ODIR images flagged by their own keywords as non-fundus (anterior segment / no fundus)
    exc = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits", "excluded.csv")
    if os.path.exists(exc):
        df = pd.read_excel(os.path.join(odir, "data.xlsx"))
        for pid in pd.read_csv(exc)["id"]:
            r = df[df.ID == pid].iloc[0]
            for eye in ("Left", "Right"):
                kw = str(r[f"{eye}-Diagnostic Keywords"]).lower()
                if "anterior segment" in kw or "no fundus" in kw:
                    out[f"ODIR {pid} {eye.lower()} ({kw})"] = load_raw(os.path.join(odir, "Training Images", f"{pid}_{eye.lower()}.jpg"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--odir", required=True)
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--report", default="")
    args = ap.parse_args()
    splits = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits")
    df = pd.read_csv(os.path.join(splits, f"{args.split}.csv"))
    files = [f for _, r in df.iterrows() for f in (r["left"], r["right"])]

    feats, rejected = [], []
    for name in files:
        img = load_raw(os.path.join(args.odir, "Training Images", name))
        ok, reasons, f = check_fundus(img)
        feats.append(f)
        if not ok:
            rejected.append({"image": name, "reasons": reasons, **{k: round(v, 3) for k, v in f.items()}})
    F = pd.DataFrame(feats)
    print(f"{args.split}: {len(files)} fundus images, rejected {len(rejected)} ({100 * len(rejected) / len(files):.2f}%)")
    print(F.describe(percentiles=[0.001, 0.005, 0.01, 0.05, 0.5, 0.95, 0.99, 0.995, 0.999]).T.round(3).to_string())
    for r in rejected[:15]:
        print("  rejected:", r)

    others = {}
    for name, img in non_fundus_inputs(args.odir).items():
        ok, reasons, f = check_fundus(img)
        others[name] = {"accepted": ok, "reasons": reasons, **{k: round(v, 3) for k, v in f.items()}}
        print(f"  [{'ACCEPTED' if ok else 'rejected'}] {name}: {reasons}")

    if args.report:
        os.makedirs(os.path.dirname(args.report), exist_ok=True)
        json.dump({"split": args.split, "n_fundus_images": len(files), "false_rejections": len(rejected),
                   "false_rejection_rate": len(rejected) / len(files), "rejected_fundus": rejected,
                   "non_fundus_inputs": others, "thresholds": THRESHOLDS}, open(args.report, "w"), indent=2)


if __name__ == "__main__":
    main()
