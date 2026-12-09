"""
Make the patient-level 70/15/15 split (iterative stratification, fixed seed) and
cache fundus-cropped, laterality-normalised images.
Author: Sanchita Sunil

    python scripts/prepare_data.py --odir C:/dev/odir5k_data/ODIR-5K/ODIR-5K --cache C:/dev/odir5k_data/cache_384
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from odir.preprocess import crop_fundus, to_left_orientation  # noqa: E402

SPLIT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits")


def _cache_one(args):
    src, dst, eye, size = args
    if os.path.exists(dst):
        return 0
    img = cv2.cvtColor(cv2.imread(src, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    img = to_left_orientation(crop_fundus(img, size), eye)
    cv2.imwrite(dst, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--odir", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    import pandas as pd

    from odir import CLASSES
    from odir.data import iterative_stratification, load_patients


    kept, excluded = load_patients(args.odir)
    Y = kept[CLASSES].to_numpy()
    folds = iterative_stratification(Y, [0.70, 0.15, 0.15], seed=args.seed)
    os.makedirs(SPLIT_DIR, exist_ok=True)
    counts = {}
    for f, name in enumerate(["train", "val", "test"]):
        part = kept[folds == f].sort_values("id")
        part.to_csv(os.path.join(SPLIT_DIR, f"{name}.csv"), index=False)
        counts[name] = {"patients": len(part), **part[CLASSES].sum().to_dict()}
    excluded.to_csv(os.path.join(SPLIT_DIR, "excluded.csv"), index=False)
    table = pd.DataFrame(counts).T
    table.loc["total"] = table.sum()
    table.to_csv(os.path.join(SPLIT_DIR, "class_counts.csv"))
    print(table.to_string())
    print(f"\nExcluded {len(excluded)} patients:", excluded["reason"].value_counts().to_dict() if len(excluded) else {})

    os.makedirs(args.cache, exist_ok=True)
    jobs = []
    img_dir = os.path.join(args.odir, "Training Images")
    for _, r in kept.iterrows():
        for eye in ("left", "right"):
            jobs.append((os.path.join(img_dir, r[eye]), os.path.join(args.cache, r[eye]), eye, args.size))
    with ProcessPoolExecutor(max_workers=4) as ex:
        n = sum(ex.map(_cache_one, jobs, chunksize=16))
    print(f"Cached {n} new images ({len(jobs)} total) in {args.cache}")


if __name__ == "__main__":
    main()
