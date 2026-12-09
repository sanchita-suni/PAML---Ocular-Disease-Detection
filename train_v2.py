"""
v2 training: patient-level split, shared ConvNeXt backbone, concat or cross-attention fusion,
BCE with sqrt pos_weight, AdamW (lower backbone LR), per-iteration warmup + cosine,
early stopping on val macro-F1 (thresholds tuned on val each epoch), resumable checkpoints.
Author: Sanchita Sunil

    python train_v2.py --variant xattn --out runs/v2_xattn
    python train_v2.py --variant concat --out runs/v2_concat
Rerunning the same command resumes from <out>/last.pt.
"""

import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from odir import CLASSES
from odir.data import PairDataset
from odir.metrics import compute_metrics, tune_thresholds
from odir.model import DualEyeNet


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["concat", "xattn"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="C:/dev/odir5k_data/cache_384")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--backbone", default="convnext_small")
    ap.add_argument("--img", type=int, default=384)
    ap.add_argument("--micro_bs", type=int, default=4, help="pairs per forward pass")
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation steps")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr_bb", type=float, default=5e-5)
    ap.add_argument("--lr_head", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup_epochs", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_pretrained", action="store_true", help="debug only")
    ap.add_argument("--max_steps", type=int, default=0, help="debug: stop each epoch after N micro-batches")
    return ap.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, dl, device, crit=None, max_steps=0):
    amp = device == "cuda"
    model.eval()
    probs, ys, loss_sum, n = [], [], 0.0, 0
    for i, (L, R, y) in enumerate(dl):
        if max_steps and i >= max_steps:
            break
        L, R, y = L.to(device, non_blocking=True), R.to(device, non_blocking=True), y.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = model(L, R)
        logits = logits.float()
        if crit is not None:
            loss_sum += crit(logits, y).item() * len(y)
            n += len(y)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.cpu().numpy())
    return np.concatenate(ys), np.concatenate(probs), (loss_sum / max(n, 1))


def plot_curves(log_path, out_png):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = pd.read_csv(log_path)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h.epoch, h.train_loss, label="train")
    ax[0].plot(h.epoch, h.val_loss, label="val")
    ax[0].set(title="Loss (BCE, pos_weight)", xlabel="epoch")
    ax[0].legend()
    for col, lab in [("val_f1_macro", "val macro-F1 (tuned thr)"), ("val_f1_micro", "val micro-F1 (tuned thr)"),
                     ("val_mAP", "val mAP"), ("val_auc_macro", "val macro-AUC")]:
        ax[1].plot(h.epoch, h[col], label=lab)
    ax[1].set(title="Validation metrics", xlabel="epoch", ylim=(0, 1))
    ax[1].legend(loc="lower right")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def main():
    args = get_args()
    os.makedirs(args.out, exist_ok=True)
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    device = args.device
    amp = device == "cuda"

    tr_df = pd.read_csv(os.path.join(args.splits, "train.csv"))
    va_df = pd.read_csv(os.path.join(args.splits, "val.csv"))
    tr_ds = PairDataset(tr_df, args.cache, args.img, train=True, seed=args.seed)
    va_ds = PairDataset(va_df, args.cache, args.img, train=False)
    g = torch.Generator().manual_seed(args.seed)
    tr_dl = DataLoader(tr_ds, batch_size=args.micro_bs, shuffle=True, drop_last=True, num_workers=args.workers,
                       pin_memory=amp, persistent_workers=args.workers > 0, generator=g)
    va_dl = DataLoader(va_ds, batch_size=8, shuffle=False, num_workers=args.workers,
                       pin_memory=amp, persistent_workers=args.workers > 0)

    # Loss: BCE with sqrt(neg/pos) class weights (see README for the rationale).
    Y = tr_df[CLASSES].to_numpy(np.float32)
    pos = Y.sum(0)
    pos_weight = torch.tensor(np.sqrt((len(Y) - pos) / pos), dtype=torch.float32, device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = DualEyeNet(args.variant, args.backbone, pretrained=not args.no_pretrained, img_size=args.img,
                       grad_checkpointing=args.grad_ckpt).to(device)
    opt = torch.optim.AdamW(model.param_groups(args.lr_bb, args.lr_head, args.wd), betas=(0.9, 0.999))
    steps_per_epoch = len(tr_dl) // args.accum
    if args.max_steps:
        steps_per_epoch = max(1, min(steps_per_epoch, args.max_steps // args.accum))
    total_steps = steps_per_epoch * args.epochs
    warmup = int(args.warmup_epochs * steps_per_epoch)

    def lr_lambda(step):  # linear warmup, then cosine to 1% (stepped once per optimizer step)
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start_epoch, best, no_improve = 1, -1.0, 0
    last_path, best_path, log_path = (os.path.join(args.out, f) for f in ("last.pt", "best.pt", "log.csv"))
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, no_improve = ck["epoch"] + 1, ck["best"], ck["no_improve"]
        torch.set_rng_state(ck["torch_rng"])
        g.set_state(ck["loader_rng"])
        print(f"Resumed from epoch {ck['epoch']} (best val macro-F1 {best:.4f}, no_improve {no_improve})")
    json.dump(vars(args) | {"pos_weight": pos_weight.tolist(), "steps_per_epoch": steps_per_epoch},
              open(os.path.join(args.out, "config.json"), "w"), indent=2)

    print(f"Train {len(tr_ds)} | val {len(va_ds)} | {args.backbone} @ {args.img} | variant {args.variant} | "
          f"effective batch {args.micro_bs * args.accum} | {steps_per_epoch} steps/epoch", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        if no_improve >= args.patience:
            break
        t0 = time.time()
        model.train()
        tr_ds.set_epoch(epoch)
        run_loss, seen = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (L, R, y) in enumerate(tr_dl):
            if i >= steps_per_epoch * args.accum:
                break
            L, R, y = L.to(device, non_blocking=True), R.to(device, non_blocking=True), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(L, R)
            loss = crit(logits.float(), y)
            scaler.scale(loss / args.accum).backward()
            if (i + 1) % args.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            run_loss += loss.item() * len(y)
            seen += len(y)
            if i % 100 == 0:
                print(f"  ep {epoch} it {i}/{steps_per_epoch * args.accum} loss {run_loss / seen:.4f} "
                      f"lr_bb {opt.param_groups[0]['lr']:.2e} {time.time() - t0:.0f}s", flush=True)

        yv, pv, val_loss = predict(model, va_dl, device, crit, max_steps=args.max_steps)
        thr = tune_thresholds(yv, pv)
        m = compute_metrics(yv, pv, thr)
        m05 = compute_metrics(yv, pv, 0.5)
        score = m["f1_macro"]
        improved = score > best
        if improved:
            best, no_improve = score, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_f1_macro": score, "thresholds": thr,
                        "args": vars(args)}, best_path)
            np.save(os.path.join(args.out, "best_val_probs.npy"), pv)
        else:
            no_improve += 1

        row = {"epoch": epoch, "train_loss": run_loss / seen, "val_loss": val_loss,
               "val_f1_macro": m["f1_macro"], "val_f1_micro": m["f1_micro"], "val_f1_macro_at_0.5": m05["f1_macro"],
               "val_mAP": m["mAP"], "val_auc_macro": m["auc_macro"], "val_odir": m["odir"]["score"],
               "lr_bb": opt.param_groups[0]["lr"], "epoch_time_s": time.time() - t0, "improved": int(improved)}
        new = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        plot_curves(log_path, os.path.join(args.out, "curves.png"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "no_improve": no_improve,
                    "torch_rng": torch.get_rng_state(), "loader_rng": g.get_state()}, last_path)
        print(f"Epoch {epoch}: train {row['train_loss']:.4f} | val loss {val_loss:.4f} | macro-F1 {m['f1_macro']:.4f} "
              f"| micro-F1 {m['f1_micro']:.4f} | mAP {m['mAP']:.4f} | AUC {m['auc_macro']:.4f} | "
              f"{row['epoch_time_s']:.0f}s {'*best*' if improved else f'(no improve {no_improve}/{args.patience})'}",
              flush=True)

    print(f"Done. Best val macro-F1 {best:.4f}", flush=True)
    open(os.path.join(args.out, "DONE"), "w").write(str(best))


if __name__ == "__main__":
    main()
