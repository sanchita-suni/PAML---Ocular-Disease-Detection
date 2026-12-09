"""
Export the v2 model to ONNX for the in-browser demo (web/). Author: Sanchita Sunil

The exported graph takes the two preprocessed eyes and returns
  probs : (8,)            sigmoid probabilities
  cams  : (8, 2, 12, 12)  Grad-CAM on the last ConvNeXt stage, for every class and both eyes
                          (unnormalised, model orientation: the right eye is still mirrored)

ONNX has no autograd, so the Grad-CAM gradient is written out by hand. For the concat variant the
head only sees the spatial mean of each eye's feature map, so d(logit)/d(feature map) is the same at
every position and equals d(logit)/d(pooled) / (h*w). That vector is computed with explicit
backward passes through Linear -> LayerNorm -> concat -> Linear -> GELU -> Linear. The constant
1/(h*w) is dropped because each map is rescaled to [0, 1] for display.

Weights are stored as float16 with a Cast to float32 in front of each one, which halves the download;
all arithmetic stays float32. Use --check to compare against the PyTorch model and odir.gradcam.

  python scripts/export_onnx.py --out checkpoints/v2/model.onnx --check 40
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))


class WebModel(nn.Module):
    def __init__(self, net):
        super().__init__()
        assert net.variant == "concat", "the hand-written Grad-CAM backward assumes the concat variant"
        self.net = net

    def forward(self, L, R):
        net = self.net
        f = net.features(torch.cat([L, R], dim=0))  # (2, C, h, w)
        p = f.mean(dim=(2, 3))  # (2, C)
        lin, ln = net.proj[0], net.proj[1]
        u = lin(p)  # (2, D)
        mu = u.mean(-1, keepdim=True)
        sig = torch.sqrt(((u - mu) ** 2).mean(-1, keepdim=True) + ln.eps)
        xhat = (u - mu) / sig
        z = xhat * ln.weight + ln.bias  # == ln(u)
        zc = torch.cat([z[0], z[1]])  # (2D,)
        fc1, fc2 = net.head[0], net.head[3]
        h = fc1(zc)
        logits = fc2(torch.nn.functional.gelu(h))  # dropout is identity in eval
        probs = torch.sigmoid(logits)

        # d logits / d zc : W2 diag(gelu'(h)) W1   (exact erf GELU, as nn.GELU())
        dgelu = 0.5 * (1 + torch.erf(h / math.sqrt(2))) + h * torch.exp(-0.5 * h * h) / math.sqrt(2 * math.pi)
        dz = (fc2.weight * dgelu[None, :]) @ fc1.weight  # (K, 2D)
        D = z.shape[1]
        cams = []
        for e in range(2):
            v = dz[:, e * D : (e + 1) * D] * ln.weight  # through LayerNorm's affine
            xe = xhat[e]
            du = (v - v.mean(-1, keepdim=True) - xe * (v * xe).mean(-1, keepdim=True)) / sig[e]
            dp = du @ lin.weight  # (K, C) = d logit / d pooled features
            cams.append(torch.relu(torch.einsum("kc,chw->khw", dp, f[e])))
        return probs, torch.stack(cams, dim=1)  # (K,), (K, 2, h, w)


def to_fp16_weights(path: Path, min_elems: int = 1024):
    """Store large float32 initializers as float16 with a Cast back to float32 (compute stays fp32)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(str(path))
    g = m.graph
    casts, keep = [], []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if init.data_type == TensorProto.FLOAT and arr.size >= min_elems:
            half = numpy_helper.from_array(arr.astype(np.float16), init.name + "__fp16")
            keep.append(half)
            casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT))
        else:
            keep.append(init)
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = casts + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(m)
    onnx.save(m, str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=str(HERE / "checkpoints" / "v2"))
    ap.add_argument("--out", default=str(HERE / "checkpoints" / "v2" / "model.onnx"))
    ap.add_argument("--fp32", action="store_true", help="keep float32 weights (about 2x larger)")
    ap.add_argument("--check", type=int, default=0, help="compare with PyTorch on N val pairs")
    ap.add_argument("--odir_dir", default="C:/dev/odir5k_data/ODIR-5K/ODIR-5K")
    args = ap.parse_args()

    from odir.model import DualEyeNet

    cfg = json.loads((Path(args.model_dir) / "config.json").read_text())
    net = DualEyeNet(cfg["variant"], cfg["backbone"], pretrained=False, img_size=cfg["img_size"])
    net.load_state_dict(torch.load(Path(args.model_dir) / "model.pth", map_location="cpu"))
    net.eval()
    wm = WebModel(net).eval()
    S = cfg["img_size"]
    dummy = (torch.randn(1, 3, S, S), torch.randn(1, 3, S, S))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wm, dummy, str(out), input_names=["left", "right"], output_names=["probs", "cams"],
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
    if not args.fp32:
        to_fp16_weights(out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")

    if args.check:
        check(net, out, cfg, args)


def check(net, onnx_path, cfg, args):
    """Compare ONNX vs PyTorch (probabilities, decisions, Grad-CAM) on real val pairs."""
    import onnxruntime as ort
    import pandas as pd
    from PIL import Image

    from inference import prepare_eye
    from odir.gradcam import gradcam_pair

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    thr = np.array(cfg["thresholds"])
    val = pd.read_csv(HERE / "splits" / "val.csv").head(args.check)
    img_dir = Path(args.odir_dir) / "Training Images"
    dp, flips, cam_err = [], 0, []
    for _, r in val.iterrows():
        L_img = Image.open(img_dir / r["left"]).convert("RGB")
        R_img = Image.open(img_dir / r["right"]).convert("RGB")
        _, L = prepare_eye(L_img, "left", cfg["img_size"])
        _, R = prepare_eye(R_img, "right", cfg["img_size"])
        with torch.no_grad():
            pt = torch.sigmoid(net(L, R))[0].numpy()
        po, cams = sess.run(None, {"left": L.numpy(), "right": R.numpy()})
        dp.append(np.abs(pt - po).max())
        flips += int(((pt >= thr) != (po >= thr)).sum())
        c = int(np.argmax(pt))
        tl, tr = gradcam_pair(net, L, R, c)
        for e, ref in enumerate((tl, tr)):
            cam = cams[c, e]
            cam = torch.nn.functional.interpolate(torch.from_numpy(cam)[None, None], size=ref.shape, mode="bilinear", align_corners=False)[0, 0].numpy()
            cam = cam / cam.max() if cam.max() > 0 else cam
            cam_err.append(np.abs(cam - ref).max())
    print(f"checked {len(val)} val pairs: max |dp| = {max(dp):.2e}, decision flips = {flips} / {len(val) * 8}, "
          f"max Grad-CAM diff = {max(cam_err):.3f}")


if __name__ == "__main__":
    main()
