"""
Grad-CAM on the last ConvNeXt stage for both eyes of a DualEyeNet. Author: Sanchita Sunil
"""

import cv2
import numpy as np
import torch


def gradcam_pair(model, L: torch.Tensor, R: torch.Tensor, class_idx: int):
    """
    L, R: (1, 3, H, W) normalised tensors, in model orientation (right eye already mirrored).
    Returns (cam_left, cam_right), each (H, W) in [0, 1], in model orientation.
    """
    acts = []
    hook = model.bb.stages[-1].register_forward_hook(lambda m, i, o: acts.append(o))
    was_training = model.training
    model.eval()
    try:
        with torch.enable_grad():
            logit = model(L, R)[0, class_idx]
            (grad,) = torch.autograd.grad(logit, acts[-1])
    finally:
        hook.remove()
        model.train(was_training)
    a = acts[-1].detach()  # (2, C, h, w): row 0 = left, row 1 = right (one backbone pass)
    w = grad.mean(dim=(2, 3), keepdim=True)
    cams = torch.relu((w * a).sum(dim=1)).float().cpu().numpy()
    H, W = L.shape[-2:]
    out = []
    for cam in cams:
        cam = cv2.resize(cam, (W, H), interpolation=cv2.INTER_LINEAR)
        out.append(cam / cam.max() if cam.max() > 0 else cam)
    return out[0], out[1]


def overlay(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    if heat.shape[:2] != rgb.shape[:2]:
        heat = cv2.resize(heat, (rgb.shape[1], rgb.shape[0]))
    return np.uint8((1 - alpha) * rgb + alpha * heat)
