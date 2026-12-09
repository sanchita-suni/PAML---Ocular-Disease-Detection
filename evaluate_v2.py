"""
Final evaluation. Author: Sanchita Sunil

1. For each trained variant: predict on val, tune per-class thresholds on val, report val metrics.
2. Choose the variant with the higher val macro-F1.
3. Evaluate the chosen model on the test split ONCE (a lock file blocks reruns unless --force).
4. Write results/results.json, results/summary.md, charts, Grad-CAM examples,
   and export the shipped model to checkpoints/v2/.

    python evaluate_v2.py --runs runs/v2_concat runs/v2_xattn
"""

import argparse
import json
import os
import shutil
import time

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from odir import CLASS_NAMES, CLASSES
from odir.data import PairDataset
from odir.gradcam import gradcam_pair, overlay
from odir.metrics import compute_metrics, tune_thresholds
from odir.model import DualEyeNet



def load_run(run_dir, device):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    model = DualEyeNet(cfg["variant"], cfg["backbone"], pretrained=False, img_size=cfg["img"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg, ck


@torch.no_grad()
def predict(model, df, cfg, device):
    ds = PairDataset(df, cfg["cache"], cfg["img"], train=False)
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
    ps = []
    for L, R, _ in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            ps.append(torch.sigmoid(model(L.to(device), R.to(device)).float()).cpu().numpy())
    return ds.Y.astype(int), np.concatenate(ps)


def paired_bootstrap(y, pa, pb, thr_a, thr_b, n_boot=2000, seed=0):
    """
    Paired bootstrap over val patients of (metric_a - metric_b). mAP and macro-AUC are threshold-free;
    macro-F1 uses each model's val-tuned thresholds (fixed, not re-tuned per resample), so it is optimistic.
    """
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

    def stats(idx):
        yy = y[idx]
        out = {}
        for name, fn in (("mAP", average_precision_score), ("auc_macro", roc_auc_score)):
            vals = []
            for p in (pa[idx], pb[idx]):
                cols = [fn(yy[:, c], p[:, c]) for c in range(yy.shape[1]) if 0 < yy[:, c].sum() < len(yy)]
                vals.append(np.mean(cols))
            out[name] = vals[0] - vals[1]
        fa = f1_score(yy, (pa[idx] > thr_a).astype(int), average="macro", zero_division=0)
        fb = f1_score(yy, (pb[idx] > thr_b).astype(int), average="macro", zero_division=0)
        out["f1_macro"] = fa - fb
        return out

    rng = np.random.default_rng(seed)
    n = len(y)
    point = stats(np.arange(n))
    boots = [stats(rng.integers(0, n, n)) for _ in range(n_boot)]
    res = {}
    for k in point:
        d = np.array([b[k] for b in boots])
        res[k] = {"diff": float(point[k]), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                  "p_a_better": float((d > 0).mean())}
    return res


def per_class_chart(val_m, test_m, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(CLASSES))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for a, key, title in [(ax[0], "f1", "Per-class F1"), (ax[1], "auc", "Per-class ROC-AUC")]:
        v = [val_m["per_class"][c][key] for c in CLASSES]
        t = [test_m["per_class"][c][key] for c in CLASSES]
        a.bar(x - 0.2, v, 0.4, label="val", color="#9db4c8")
        a.bar(x + 0.2, t, 0.4, label="test", color="#1f4e79")
        for xi, ti in zip(x, t):
            a.text(xi + 0.2, ti + 0.01, f"{ti:.2f}", ha="center", fontsize=8)
        a.set_xticks(x, CLASSES)
        a.set_title(title)
        a.set_ylim(0, 1.05)
        a.grid(axis="y", alpha=0.3)
    ax[0].legend(loc="lower left")
    fig.suptitle("Shipped model, thresholds tuned on val; test evaluated once")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def gradcam_examples(model, cfg, df, y, p, thr, device, out_dir, n_each=3):
    """Pick test cases: correct (all 8 labels right, at least one disease) and incorrect; draw Grad-CAM."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    pred = (p > thr).astype(int)
    exact = (pred == y).all(1)
    has_disease = y[:, 1:].sum(1) > 0
    rng = np.random.default_rng(0)
    correct = rng.permutation(np.flatnonzero(exact & has_disease))[:n_each]
    wrong = rng.permutation(np.flatnonzero(~exact & has_disease))[:n_each]
    ds = PairDataset(df, cfg["cache"], cfg["img"], train=False)
    saved = []
    for kind, idxs in (("correct", correct), ("incorrect", wrong)):
        if len(idxs) == 0:
            continue
        fig, axes = plt.subplots(len(idxs), 2, figsize=(7, 3.6 * len(idxs)))
        axes = np.atleast_2d(axes)
        for row, i in enumerate(idxs):
            L, R, _ = ds[i]
            cand = [c for c in range(1, 8) if pred[i, c]] or [int(np.argmax(p[i, 1:])) + 1]
            ci = max(cand, key=lambda c: p[i, c])
            cl, cr = gradcam_pair(model, L[None].to(device), R[None].to(device), ci)
            raw_l = cv2.cvtColor(cv2.imread(os.path.join(cfg["cache"], df.iloc[i]["left"])), cv2.COLOR_BGR2RGB)
            raw_r = cv2.cvtColor(cv2.imread(os.path.join(cfg["cache"], df.iloc[i]["right"])), cv2.COLOR_BGR2RGB)
            # Show the right eye in its original orientation (un-mirror image and CAM).
            ims = [overlay(raw_l, cl), overlay(raw_r[:, ::-1], cr[:, ::-1])]
            truth = ",".join(c for c, v in zip(CLASSES, y[i]) if v)
            predicted = ",".join(c for c, v in zip(CLASSES, pred[i]) if v) or "none"
            for col, (im, eye) in enumerate(zip(ims, ("left", "right"))):
                ax = axes[row, col]
                ax.imshow(im)
                ax.axis("off")
                ax.set_title(f"ID {df.iloc[i]['id']} {eye} | CAM: {CLASSES[ci]} (p={p[i, ci]:.2f})\n"
                             f"true: {truth} | pred: {predicted}", fontsize=8)
        fig.tight_layout()
        path = os.path.join(out_dir, f"test_{kind}.png")
        fig.savefig(path, dpi=110)
        plt.close(fig)
        saved.append(path)
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--results", default="results")
    ap.add_argument("--export", default="checkpoints/v2")
    ap.add_argument("--force", action="store_true", help="allow a second look at the test set (not recommended)")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    RESULTS, EXPORT = args.results, args.export
    LOCK = os.path.join(RESULTS, ".test_evaluated")
    os.makedirs(RESULTS, exist_ok=True)
    va_df = pd.read_csv(os.path.join(args.splits, "val.csv"))
    te_df = pd.read_csv(os.path.join(args.splits, "test.csv"))

    # ---- 1. validation, every variant --------------------------------------------------
    variants, val_probs = {}, {}
    for run in args.runs:
        model, cfg, ck = load_run(run, device)
        yv, pv = predict(model, va_df, cfg, device)
        thr = tune_thresholds(yv, pv)
        m = compute_metrics(yv, pv, thr)
        val_probs[cfg["variant"]] = (yv, pv, thr)
        log = pd.read_csv(os.path.join(run, "log.csv"))
        variants[cfg["variant"]] = {
            "run": run, "best_epoch": int(ck["epoch"]), "epochs_run": int(log.epoch.max()),
            "train_time_min": float(log.epoch_time_s.sum() / 60), "thresholds": thr.tolist(), "val": m,
            "backbone": cfg["backbone"], "img": cfg["img"],
        }
        shutil.copy(os.path.join(run, "curves.png"), os.path.join(RESULTS, f"curves_{cfg['variant']}.png"))
        shutil.copy(os.path.join(run, "log.csv"), os.path.join(RESULTS, f"log_{cfg['variant']}.csv"))
        print(f"[val] {cfg['variant']}: macro-F1 {m['f1_macro']:.4f} micro-F1 {m['f1_micro']:.4f} "
              f"mAP {m['mAP']:.4f} ODIR {m['odir']['score']:.4f} (best epoch {ck['epoch']})")
        del model
        torch.cuda.empty_cache()

    chosen = max(variants, key=lambda v: variants[v]["val"]["f1_macro"])
    print(f"Chosen by val macro-F1: {chosen}")

    comparison = None
    if {"concat", "xattn"} <= set(val_probs):
        (yv, pa, ta), (_, pb, tb) = val_probs["concat"], val_probs["xattn"]
        comparison = {"a": "concat", "b": "xattn", "split": "val", "n_boot": 2000,
                      "metrics": paired_bootstrap(yv, pa, pb, ta, tb)}
        for k, r in comparison["metrics"].items():
            print(f"[bootstrap val] concat - xattn {k}: {r['diff']:+.4f} 95% CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] "
                  f"P(concat better) {r['p_a_better']:.2f}")

    # ---- 2. test, chosen variant only, once --------------------------------------------
    model, cfg, _ = load_run(variants[chosen]["run"], device)
    thr = np.array(variants[chosen]["thresholds"])
    probs_path = os.path.join(RESULTS, "test_probs.npy")
    if os.path.exists(LOCK) and not args.force:
        # Re-rendering only: reuse the saved test predictions of the same model; no new test pass.
        lock = open(LOCK).read().strip()
        if f"variant={chosen}" not in lock or not os.path.exists(probs_path):
            raise SystemExit(f"Test set already evaluated ({lock}). Use --force to override.")
        print(f"Test already evaluated ({lock}); reusing saved test predictions.")
        yt, pt = te_df[CLASSES].to_numpy(int), np.load(probs_path)
    else:
        yt, pt = predict(model, te_df, cfg, device)
        np.save(probs_path, pt)
        with open(LOCK, "w") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} variant={chosen}\n")
    test_m = compute_metrics(yt, pt, thr)

    per_class_chart(variants[chosen]["val"], test_m, os.path.join(RESULTS, "per_class_f1_auc.png"))
    cams = gradcam_examples(model, cfg, te_df, yt, pt, thr, device, os.path.join(RESULTS, "gradcam"))

    results = {"chosen_variant": chosen, "selection_metric": "val macro-F1 (thresholds tuned on val)",
               "variants": variants, "variant_comparison_val": comparison, "test": test_m, "test_variant": chosen, "gradcam_examples": cams,
               "splits": {k: int(len(pd.read_csv(os.path.join(args.splits, f"{k}.csv")))) for k in ("train", "val", "test")}}
    json.dump(results, open(os.path.join(RESULTS, "results.json"), "w"), indent=2)

    # ---- 3. summary table ---------------------------------------------------------------
    vm = variants[chosen]["val"]
    lines = ["| Metric | Val | Test |", "|---|---|---|"]
    for k, lab in [("f1_micro", "F1-micro"), ("f1_macro", "F1-macro"), ("mAP", "mAP"), ("auc_macro", "AUC (macro)")]:
        lines.append(f"| {lab} | {vm[k]:.3f} | {test_m[k]:.3f} |")
    for k, lab in [("kappa", "ODIR kappa"), ("f1", "ODIR F1"), ("auc", "ODIR AUC"), ("score", "**ODIR score**")]:
        lines.append(f"| {lab} | {vm['odir'][k]:.3f} | {test_m['odir'][k]:.3f} |")
    lines.append(f"| ODIR score at 0.5 (official binarisation) | {vm['odir_at_0.5']['score']:.3f} | {test_m['odir_at_0.5']['score']:.3f} |")
    lines += ["", "| Class | Threshold | Val F1 | Test F1 | Val AUC | Test AUC | Test AP | Test support |", "|---|---|---|---|---|---|---|---|"]
    for c in CLASSES:
        v, t = vm["per_class"][c], test_m["per_class"][c]
        lines.append(f"| {c} ({CLASS_NAMES[c]}) | {t['threshold']:.2f} | {v['f1']:.3f} | {t['f1']:.3f} | "
                     f"{v['auc']:.3f} | {t['auc']:.3f} | {t['ap']:.3f} | {t['support']} |")
    lines += ["", "| Variant | Val F1-macro | Val F1-micro | Val mAP | Val AUC | Val ODIR | Best epoch | Epochs run | Train time |",
              "|---|---|---|---|---|---|---|---|---|"]
    for v, d in variants.items():
        m = d["val"]
        lines.append(f"| {v}{' (shipped)' if v == chosen else ''} | {m['f1_macro']:.3f} | {m['f1_micro']:.3f} | {m['mAP']:.3f} | "
                     f"{m['auc_macro']:.3f} | {m['odir']['score']:.3f} | {d['best_epoch']} | {d['epochs_run']} | {d['train_time_min']:.0f} min |")
    open(os.path.join(RESULTS, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- 4. export the shipped model ----------------------------------------------------
    os.makedirs(EXPORT, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(EXPORT, "model.pth"))
    json.dump({"variant": chosen, "backbone": cfg["backbone"], "img_size": cfg["img"], "classes": CLASSES,
               "thresholds": thr.tolist(), "right_eye_mirrored": True},
              open(os.path.join(EXPORT, "config.json"), "w"), indent=2)
    shutil.copy(os.path.join(EXPORT, "config.json"), os.path.join(RESULTS, "model_config.json"))
    print(f"Exported {EXPORT}/model.pth and config.json")


if __name__ == "__main__":
    main()
