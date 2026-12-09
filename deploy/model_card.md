---
license: mit
library_name: pytorch
tags:
- image-classification
- multi-label-classification
- medical-imaging
- ophthalmology
- fundus
- convnext
pipeline_tag: image-classification
---

# Dual-Eye ODIR-5K Classifier (ConvNeXt-Base + Gated Cross-Attention)

Author: Sanchita Sunil. **Research model, not a medical device, not for diagnosis.**

- `best_optimized_model.pth`: PyTorch `state_dict` of `DualCNN` (91.6M parameters, fp32)
- `best_thresholds.npy`: per-class decision thresholds for classes `[N, D, G, C, A, H, M, O]`

Input: one left and one right fundus image, resized to 384×384 and normalised with ImageNet mean/std.
Output: 8 sigmoid probabilities. Inference uses horizontal-flip TTA.

Reported validation scores: F1-micro ≈ 0.71, F1-macro ≈ 0.72. These are **optimistic**: the
thresholds and the checkpoint were both chosen on the same validation split. See the GitHub README
for the full list of limitations.

Code and loading example: https://github.com/sanchita-suni/PAML---Ocular-Disease-Detection
(`inference.py`). The ODIR-5K images are not included.
