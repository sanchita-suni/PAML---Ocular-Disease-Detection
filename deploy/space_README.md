---
title: Dual-Eye Retinal Disease Screening
emoji: 👁️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: GRADIO_VERSION
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Multi-label ODIR-5K screening from paired fundus images
---

# Dual-Eye Retinal Disease Screening (ODIR-5K)

By Sanchita Sunil. **Research demo, not a medical device, not for diagnosis.**

Upload a left and a right fundus photograph. The model (ConvNeXt-Base with gated cross-attention
fusion between the two eyes) predicts 8 ODIR-5K categories and shows Grad-CAM heatmaps.

The weights are downloaded at startup from the Hugging Face model repo set in `HF_MODEL_REPO`
(default `sanchita-suni/odir5k-dual-eye-convnext`).

Code, training details and limitations: https://github.com/sanchita-suni/PAML---Ocular-Disease-Detection
