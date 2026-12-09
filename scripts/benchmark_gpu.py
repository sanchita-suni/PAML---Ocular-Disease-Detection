"""
Measure peak VRAM and time per training iteration for candidate configs. Author: Sanchita Sunil

    python scripts/benchmark_gpu.py
"""

import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from odir.model import DualEyeNet  # noqa: E402

CONFIGS = [
    # backbone, img, micro_bs (pairs), grad_ckpt
    ("convnext_small", 384, 4, False),
    ("convnext_small", 384, 4, True),
    ("convnext_small", 384, 2, False),
    ("convnext_base", 384, 2, True),
    ("convnext_small", 320, 4, False),
]


def bench(backbone, img, bs, ckpt, variant="xattn", iters=12):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = DualEyeNet(variant, backbone, pretrained=False, img_size=img, grad_checkpointing=ckpt).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    L = torch.randn(bs, 3, img, img, device="cuda")
    R = torch.randn(bs, 3, img, img, device="cuda")
    y = torch.randint(0, 2, (bs, 8), device="cuda").float()
    crit = nn.BCEWithLogitsLoss()
    times = []
    try:
        for i in range(iters):
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(L, R).float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            if i >= 2:
                times.append(time.time() - t0)
        peak = torch.cuda.max_memory_allocated() / 2**30
        res = f"OK   peak {peak:.2f} GiB | {sum(times) / len(times):.3f} s/iter | {bs / (sum(times) / len(times)):.1f} pairs/s"
    except torch.cuda.OutOfMemoryError:
        res = "OOM"
    del model, opt
    torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    free, total = torch.cuda.mem_get_info()
    print(f"{torch.cuda.get_device_name(0)} | free {free / 2**30:.2f} / {total / 2**30:.2f} GiB")
    for cfg in CONFIGS:
        print(cfg, bench(*cfg), flush=True)
