---
title: Dual-Eye Retinal Disease Screening
emoji: 👁️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Multi-label ODIR-5K screening from paired fundus images
---

# Dual-Eye Retinal Disease Screening (ODIR-5K)

By Sanchita Sunil. **Research demo, not a medical device, not for diagnosis.**

Upload a left and a right fundus photograph. Non-fundus images are rejected by a simple input check.
The model (v2: ConvNeXt-Small with a shared backbone for both eyes and concatenation fusion) predicts the
8 ODIR-5K categories with per-class thresholds, and shows Grad-CAM heatmaps. On a held-out patient-level
test split it scores F1-macro 0.662 and mAP 0.674.

The weights (`model.pth`, `config.json`) are downloaded at startup from the Hugging Face model repo set in
`HF_MODEL_REPO` (default `sanchita-suni/odir5k-dual-eye-convnext`).

Code, training details and limitations: https://github.com/sanchita-suni/PAML---Ocular-Disease-Detection
