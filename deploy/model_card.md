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

# Dual-Eye ODIR-5K Classifier v2 (ConvNeXt-Small, concat fusion)

Author: Sanchita Sunil. **Research model, not a medical device, not for diagnosis.**

- `model.pth`: PyTorch `state_dict` of `odir.model.DualEyeNet(variant="concat", backbone="convnext_small", img_size=384)`
- `config.json`: variant, backbone, image size, classes `[N, D, G, C, A, H, M, O]` and the per-class
  thresholds (tuned on the validation split)
- `model.onnx`: the same model for ONNX Runtime (used by the in-browser demo). Inputs `left`, `right`
  (1×3×384×384, preprocessed as below); outputs `probs` (8) and `cams` (8×2×12×12, Grad-CAM for every
  class and both eyes, right eye still mirrored). Weights are stored as float16 and cast to float32, so all
  arithmetic is float32. Exported with `scripts/export_onnx.py`; on 60 validation pairs it gives the same
  decisions as PyTorch (largest probability difference 0.003).
- Demo: https://huggingface.co/spaces/sally77/odir5k-dual-eye-demo (runs in the browser)

**Input:** a left and a right colour fundus photograph of the same patient. Each is cropped to the fundus
circle and resized to 384×384; the right eye is mirrored; each goes through a JPEG q95 round-trip (as in
training); then ImageNet normalisation. Use `inference.py` from the GitHub repo, which does all of this
and also runs a fundus/non-fundus input check.

**Results.** Patient-level 70/15/15 split of ODIR-5K; the test split (519 patients) was evaluated once:

| F1-micro | F1-macro | mAP | macro-AUC | ODIR score |
|---|---|---|---|---|
| 0.697 | 0.662 | 0.674 | 0.889 | 0.825 |

Best classes: pathological myopia (F1 0.94) and cataract (0.83). Worst: hypertensive retinopathy (0.19)
and AMD (0.56). The probabilities are not calibrated. Labels are per patient, not per eye. The data comes
from Chinese hospitals and has not been validated externally. Full details and limitations:
https://github.com/sanchita-suni/PAML---Ocular-Disease-Detection

The ODIR-5K images are not included.
