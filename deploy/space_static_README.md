---
title: Dual-Eye Retinal Disease Screening
emoji: 👁️
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: mit
short_description: ODIR-5K fundus screening that runs in your browser
custom_headers:
  cross-origin-embedder-policy: credentialless
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Dual-Eye Retinal Disease Screening (ODIR-5K)

By Sanchita Sunil. **Research demo, not a medical device, not for diagnosis.**

Upload a left and a right colour fundus photograph and get probabilities for the 8 ODIR-5K categories,
with per-class thresholds and Grad-CAM heatmaps. The model (ConvNeXt-Small, shared backbone for both
eyes, concatenation fusion) runs entirely in your browser with ONNX Runtime Web: on the GPU through
WebGPU where available, otherwise on the CPU. Images are never uploaded.

On a held-out patient-level test split (519 patients, evaluated once) it scores F1-macro 0.662,
mAP 0.674 and ODIR score 0.825.

- Model: https://huggingface.co/sally77/odir5k-dual-eye-convnext (`model.onnx`)
- Code, training details and limitations: https://github.com/sanchita-suni/PAML---Ocular-Disease-Detection
