# Dual-Eye Retinal Disease Screening on ODIR-5K

**Author:** Sanchita Sunil · **Live demo:** [Hugging Face Space](https://huggingface.co/spaces/SPACE_OWNER/SPACE_NAME) *(link placeholder)* · **Licence:** MIT

> ⚠️ **Research demo, not a medical device, not for diagnosis.**

A multi-label classifier that looks at a **pair** of fundus photographs (left and right eye of the
same patient) and predicts which of 8 ODIR-5K categories apply. It uses a ConvNeXt-Base backbone,
gated cross-attention fusion between the two eyes, a hybrid BCE + focal loss, per-class decision
thresholds, and horizontal-flip test-time augmentation.

![Demo screenshot](docs/demo.png)
*Screenshot / GIF placeholder: add `docs/demo.png` (or `docs/demo.gif`) after the Space is live.*

---

## 1. Problem

Retinal diseases such as diabetic retinopathy, glaucoma and AMD can often be seen on a fundus photograph,
and screening programmes produce more images than specialists can grade. ODIR-5K frames this as
**patient-level multi-label classification**: each patient has a left and a right fundus image
and one label vector that covers both eyes, so several conditions can be present at once. That is
why the model takes both eyes as input instead of classifying single images.

## 2. Dataset

[ODIR-5K](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k) (Ocular Disease
Intelligent Recognition) was collected by Shanggong Medical Technology from hospitals in China, with
images from several fundus camera models. `train.py` reads `data.xlsx` and keeps every patient that has
both `{ID}_left.jpg` and `{ID}_right.jpg` in `Training Images/`.

| Code | Class |
|---|---|
| N | Normal |
| D | Diabetic retinopathy |
| G | Glaucoma |
| C | Cataract |
| A | Age-related macular degeneration |
| H | Hypertensive retinopathy |
| M | Pathological myopia |
| O | Other diseases / abnormalities |

**Split:** a single random patient-level split, `train_test_split(test_size=0.15, random_state=42)`
(85 % train / 15 % validation). For the standard 3,500 patient records this gives about 2,975 / 525 pairs;
`train.py` prints the exact sizes. There is **no separate test set**: the validation split is used for
checkpoint selection, threshold tuning and reporting (see Limitations).

The images are **not** in this repository. I couldn't confirm a licence that allows redistribution, so
the demo also ships without example images.

## 3. Architecture

```mermaid
flowchart LR
    L["Left fundus<br/>3×384×384"] --> BB["ConvNeXt-Base<br/>(shared weights,<br/>ImageNet-pretrained)"]
    R["Right fundus<br/>3×384×384"] --> BB
    BB -- "1024-d" --> LP["Linear 1024→512<br/>(left_proj)"]
    BB -- "1024-d" --> RP["Linear 1024→512<br/>(right_proj)"]
    LP --> CLR["Gated cross-attn L→R<br/>q = left, k/v = right"]
    RP --> CLR
    RP --> CRL["Gated cross-attn R→L<br/>q = right, k/v = left"]
    LP --> CRL
    CLR --> CAT["concat [Lx, Rx, (Lx+Rx)/2]<br/>1536-d"]
    CRL --> CAT
    CAT --> HEAD["MLP 1536→512→256→8<br/>GELU + dropout 0.3/0.25"]
    HEAD --> OUT["8 sigmoid probabilities<br/>→ per-class thresholds"]
```

- **Backbone:** `timm` `convnext_base` with its classifier removed (`num_classes=0`), giving a 1024-d pooled
  feature per image. **One backbone is shared by both eyes**, so there are not two separate branches.
  (Earlier descriptions of this project said ConvNeXt-Small. The code and checkpoint are ConvNeXt-Base:
  91.6M parameters in total.)
- **Gated cross-attention:** `MultiheadAttention(512, 8 heads, dropout 0.2)`, with output
  `LayerNorm(q + g · attn(q, k, k))` and a learnable scalar gate `g` (initialised to 1).
- **Head:** the two cross-attended vectors and their mean are concatenated and passed to a 3-layer MLP.

## 4. Training setup (from `train.py`)

| | |
|---|---|
| Image size | 384 × 384 |
| Augmentation (train) | Resize, H-flip (0.5), V-flip (0.2), Rotate ±15° (0.7), GridDistortion (0.4), ColorJitter (0.4), RandomBrightnessContrast (0.5), CLAHE (0.3), ImageNet normalisation |
| Loss | `0.8 · BCEWithLogits(pos_weight = neg/pos per class) + 0.2 · Focal(α = 0.25, γ = 2.5)` |
| Sampling | `WeightedRandomSampler`, weight = 1 / (number of positive labels for the patient) |
| Optimiser | AdamW, lr 4e-5, weight decay 1e-4 |
| Scheduler | `CosineAnnealingWarmRestarts(T_0=3, T_mult=2)` (but see Limitations, item 3) |
| Batch / precision | 6, mixed precision (fp16 autocast + GradScaler), gradient checkpointing |
| Epochs | up to 25, early-stopping patience 2 (in practice 2, see Limitations, item 2) |
| TTA | mean of sigmoid outputs on the original and the horizontally flipped pair |
| Thresholds | per class, grid search over 25 values in [0.1, 0.9] that maximises that class's F1 on validation |

Shipped thresholds (`best_thresholds.npy`):

| N | D | G | C | A | H | M | O |
|---|---|---|---|---|---|---|---|
| 0.300 | 0.500 | 0.333 | 0.767 | 0.100 | 0.367 | 0.767 | 0.633 |

## 5. Results

| Metric | Value | Split |
|---|---|---|
| F1-micro | **≈ 0.71** | validation (15 %), thresholds tuned on the same split |
| F1-macro | **≈ 0.72** | validation (15 %), thresholds tuned on the same split |

**These are validation scores, and they are optimistic.** The same validation set was used to pick the
checkpoint *and* to tune the 8 thresholds, then the F1 was reported on it. Read them as an upper bound.

**Per-class F1 and a held-out re-evaluation:** not computed yet, because the dataset wasn't available on
the machine where this README was written. `reevaluate.py` does this without retraining. It rebuilds the
exact validation split, splits it 50/50 with a fixed seed, tunes thresholds on one half, and reports
F1-micro, F1-macro and per-class F1 on the other half:

```bash
python reevaluate.py --odir /path/to/ODIR-5K/ODIR-5K
```

| Metric | Held-out half of validation |
|---|---|
| F1-micro | *TBD: run `reevaluate.py`* |
| F1-macro | *TBD: run `reevaluate.py`* |

## 6. Demo

`app.py` is a Gradio app:

- two uploads, one per eye (left / right fundus);
- one bar per class with its probability and a marker at that class's threshold, with text labels so
  colour isn't the only cue;
- a clear **Normal** result when no disease class crosses its threshold;
- Grad-CAM heatmaps (last ConvNeXt stage) for each eye, for the top predicted class;
- a "How it works" panel and a visible disclaimer.

On CPU a prediction takes about 5 s (2-view TTA) plus about 2 s for Grad-CAM, measured on a laptop.

## 7. Run locally

```bash
git clone https://github.com/sanchita-suni/PAML---Ocular-Disease-Detection
cd PAML---Ocular-Disease-Detection
pip install -r requirements.txt gradio

python inference.py left.jpg right.jpg   # CLI prediction (no arguments = dummy-image smoke test)
python app.py                            # Gradio demo at http://127.0.0.1:7860
```

If `best_optimized_model.pth` isn't present locally (or is only a Git LFS pointer), `inference.py`
downloads it from the Hugging Face model repo named in the `HF_MODEL_REPO` environment variable.

```python
from inference import predict
out = predict("123_left.jpg", "123_right.jpg")
out["probabilities"], out["detected_names"], out["is_normal"]
```

Training (GPU strongly recommended; downloads ODIR-5K through `kagglehub`):

```bash
pip install -r requirements-train.txt
python train.py
```

## 8. Limitations

1. **Thresholds tuned on the evaluation set.** Per-class thresholds and checkpoint selection both use
   the validation split that the F1 scores are reported on, so the scores are optimistic. A proper
   train / val / test split (or cross-validation) is needed for an unbiased number.
2. **Early-stopping bug (fixed in code, not in the shipped weights).** The original loop set `best_f1`
   before checking `if f1_micro > best_f1`, so the check never passed and `no_improve` went up every epoch.
   With `patience = 2`, training always stopped after **epoch 2**, whatever the validation score was.
   The shipped checkpoint therefore comes from epoch 1 or 2 of a planned 25. `train.py` is now fixed,
   but the model has not been retrained.
3. **Scheduler stepping (not fixed).** `sched.step(epoch + len(pbar))` is called every batch with the
   same value, so the learning rate is constant within an epoch and doesn't follow the intended
   warm-restart cosine schedule. The usual pattern is `sched.step(epoch - 1 + i / len(train_dl))`.
4. **The "cross-attention" attends over a single token.** Each eye is pooled to one 512-d vector before
   fusion. With one key, the softmax weight is always 1, so each block reduces to a gated, normalised
   linear mixing of the other eye's features. It still fuses information across the eyes, but it doesn't
   learn *where* to attend. Using spatial feature tokens would make it real attention.
5. **Patient-level labels.** ODIR labels describe the patient, not each eye, so the model can't say
   *which* eye has a condition. The per-eye Grad-CAM maps are a visual aid only.
6. **Dataset bias.** The data comes from Chinese hospitals and a limited set of cameras. Classes are
   heavily imbalanced (Normal, Diabetic retinopathy and Other dominate; Hypertension and AMD are rare), and
   "Other" is a mixed bag of conditions. Performance on other populations, cameras or image qualities is
   unknown.
7. **No out-of-distribution detection.** The model returns confident probabilities for any input,
   including images that aren't fundus photographs (random noise is classified as Cataract with p ≈ 1.0).
8. **Not clinically validated.** This is a course / portfolio project. It hasn't been evaluated
   prospectively or by clinicians, and it isn't a medical device.

## 9. Repository layout

| File | Purpose |
|---|---|
| `train.py` | Training script (Colab / GPU) |
| `inference.py` | Model definition (mirrors `train.py`), loading, preprocessing, TTA, `predict()`, Grad-CAM |
| `app.py` | Gradio demo |
| `reevaluate.py` | Held-out threshold re-evaluation (no retraining) |
| `best_optimized_model.pth` | Weights (Git LFS; also on the Hugging Face Hub) |
| `best_thresholds.npy` | Per-class thresholds |
| `deploy/` | Hugging Face Space README header and model card |

## Acknowledgements

ODIR-5K dataset: Peking University / Shanggong Medical Technology, ODIR-2019 challenge. Backbone weights:
[`timm`](https://github.com/huggingface/pytorch-image-models) ConvNeXt (Liu et al., 2022).
