# Dual-Eye Retinal Disease Screening on ODIR-5K

**Author:** Sanchita Sunil · **Live demo:** [sally77-odir5k-dual-eye-demo.static.hf.space](https://sally77-odir5k-dual-eye-demo.static.hf.space) (runs in your browser) · **Model:** [sally77/odir5k-dual-eye-convnext](https://huggingface.co/sally77/odir5k-dual-eye-convnext) · **Licence:** MIT

> ⚠️ **Research demo, not a medical device, not for diagnosis.**

A multi-label classifier that looks at a **pair** of fundus photographs (left and right eye of the
same patient) and predicts which of the 8 ODIR-5K categories apply. **v2** retrains the model with a
leak-free patient-level train/val/test split. It compares a plain concatenation baseline with real
spatial cross-attention between the two eyes, and adds an input check that rejects images that are not
fundus photos.

![Demo screenshot](docs/demo.png)
*The [live demo](https://sally77-odir5k-dual-eye-demo.static.hf.space) on a healthy left/right pair from outside ODIR-5K: Normal at 99%, every disease class far below its threshold. Images: "Fundus photograph of normal left eye" and "... right eye" by Mikael Häggström, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_left_eye.jpg), CC0. No ODIR-5K images are redistributed in this repo, as the dataset's licence is unspecified.*

**v2 test results** (519 held-out patients, evaluated once; thresholds tuned on val):
**F1-micro 0.697 · F1-macro 0.662 · mAP 0.674 · ODIR score 0.825.** Spatial cross-attention gave
**no measurable gain** over a plain concatenation baseline (details in [Results](#4-results)).

---

## 1. Problem

Retinal diseases such as diabetic retinopathy, glaucoma and AMD can often be seen on a colour fundus
photograph, and screening programmes produce far more images than specialists can grade. ODIR-5K frames
this as **patient-level multi-label classification**: each patient has a left and a right fundus image
and one label vector that covers both eyes, and several conditions can be present at once. That's why
the model takes both eyes together.

## 2. Data and split

[ODIR-5K](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k): 3,500 patients from
Chinese hospitals (Shanggong Medical Technology), with images from several fundus camera models. Only the
labelled "Training Images" set is used; the official test images have no public labels.

- **Excluded:** 3 patients whose diagnostic keywords mark an image as "anterior segment image" or
  "no fundus image" (`splits/excluded.csv`). **3,497 patients are kept.**
- **Split:** 70 / 15 / 15 at the **patient level**, so both eyes of a patient are always in the same split.
  It uses iterative multi-label stratification (Sechidis et al., 2011; implemented in `odir/data.py`) with
  seed 42. The split is committed in `splits/{train,val,test}.csv`.
- **Discipline:** everything tunable is tuned on **val** only: the epoch / early stopping, the per-class
  thresholds, and the choice between the two variants. **The test split was evaluated exactly once**, at the
  end; `evaluate_v2.py` writes a lock file and refuses a second test pass.

Class counts (patients with the label; a patient can have several):

| Split | Patients | N | D | G | C | A | H | M | O |
|---|---|---|---|---|---|---|---|---|---|
| train | 2458 | 798 | 788 | 151 | 148 | 115 | 72 | 120 | 685 |
| val | 520 | 171 | 169 | 32 | 32 | 25 | 16 | 26 | 147 |
| test | 519 | 171 | 169 | 32 | 32 | 24 | 15 | 26 | 147 |
| total | 3497 | 1140 | 1126 | 215 | 212 | 164 | 103 | 172 | 979 |

N = Normal, D = Diabetic retinopathy, G = Glaucoma, C = Cataract, A = Age-related macular degeneration,
H = Hypertensive retinopathy, M = Pathological myopia, O = Other diseases / abnormalities.

## 3. Method

```mermaid
flowchart LR
    L["Left fundus<br/>crop → 384²"] --> BB["ConvNeXt-Small<br/>shared weights<br/>ImageNet-pretrained"]
    R["Right fundus<br/>crop → 384² → mirrored"] --> BB
    BB --> FL["left feature map<br/>768 × 12 × 12"]
    BB --> FR["right feature map<br/>768 × 12 × 12"]
    FL --> A1["A: global-avg-pool → Linear 768→256"]
    FR --> A2["A: global-avg-pool → Linear 768→256"]
    FL --> B1["B: 144 tokens → Linear 768→256 + pos-emb"]
    FR --> B2["B: 144 tokens → Linear 768→256 + pos-emb"]
    B1 --> X["B: bidirectional cross-attention<br/>L→R and R→L, 8 heads,<br/>residual + LayerNorm + FFN"]
    B2 --> X
    X --> BP["B: mean-pool tokens per eye"]
    A1 --> H["concat [left, right] 512<br/>MLP 512→256→8"]
    A2 --> H
    BP --> H
    H --> O["8 sigmoid probabilities<br/>→ per-class thresholds (tuned on val)"]
```

- **Preprocessing.** Each image is cropped to the bounding box of the fundus field of view, padded to a
  square and resized to **384×384**. **The right eye is mirrored** into left-eye orientation, so both
  eyes share the same anatomical layout (optic disc on the same side). That keeps the shared backbone
  consistent and lines up token positions for cross-attention. For the same reason there are **no random
  horizontal flips**, since they would scramble laterality.
- **Augmentation (train only, same random parameters for both eyes):** rotation ±15°, scale 0.9–1.1,
  ±3 % shift, brightness/contrast, mild per-channel colour gain, saturation.
- **Backbone choice.** On the 6 GB RTX 3050 Laptop GPU used for training, ConvNeXt-**Small** at 384 px
  peaked at 2.9 GiB with 4 pairs per step and no gradient checkpointing, at about 14 pairs/s. ConvNeXt-**Base**
  only fitted with gradient checkpointing, and was then about 4× slower. With 2,458 training patients, Small
  is the better trade-off.
- **Two variants, identical except for the fusion step** (`odir/model.py`):
  **A, concat**: pool each eye's feature map, project, concatenate.
  **B, xattn**: keep the 12×12 feature map of each eye as 144 tokens, add a learned positional embedding,
  then left→right and right→left cross-attention blocks (residual + LayerNorm + FFN), then mean-pool.
- **Loss.** `BCEWithLogits` with `pos_weight = sqrt(neg/pos)` per class (1.4 for N/D up to 5.7 for H).
  It is simple, has no extra hyperparameters (unlike focal loss), and up-weights the rare classes. The
  square root avoids the about 30× weight that raw `neg/pos` would give H. No re-sampling, to avoid
  correcting for imbalance twice. The decision point per class is set afterwards by threshold tuning.
- **Optimiser.** AdamW, LR **5e-5 for the backbone and 5e-4 for the new layers**, weight decay 0.05 (none on
  norms, biases or positional embeddings), gradient clipping at 1.0.
- **Schedule.** 1 epoch of linear warmup, then cosine decay to 1 % over 30 epochs, **stepped once per
  optimiser step** (153 per epoch).
- **Batch.** 4 pairs per forward pass with 4× gradient accumulation (effective batch 16), mixed precision.
- **Early stopping.** On val macro-F1, with per-class thresholds re-tuned on val every epoch, patience 5,
  up to 30 epochs. The checkpoint is saved every epoch for resuming; the best one is saved separately.
- **Thresholds.** Per class, a grid of 0.05–0.95 in steps of 0.01 that maximises that class's F1 on
  **val**.
- **Seeds.** Fixed (42). Augmentation randomness is keyed on (seed, epoch, sample), so it does not depend
  on the number of data-loader workers. cuDNN autotuning is on, so GPU runs are not bit-exact.
- **Input check** (`odir/fundus_check.py`). Before predicting, each image must have dark corners, a
  bright, bounded and roughly circular field of view, and a red/orange colour profile. The thresholds sit
  at about the 0.1st percentile of the **train** images.

## 4. Results

All numbers come from `results/results.json`. **Val** is the split used for all tuning. **Test**
was evaluated **once**, for the chosen model only.

### 4.1 Variant comparison (val) and model choice

| Variant | Val F1-macro | Val F1-micro | Val mAP | Val macro-AUC | Val ODIR score | Best epoch / run | Train time |
|---|---|---|---|---|---|---|---|
| **A, concat (shipped)** | **0.661** | **0.694** | **0.658** | **0.880** | **0.821** | 18 / 23 | 62 min |
| B, cross-attention | 0.644 | 0.663 | 0.650 | 0.860 | 0.804 | 14 / 19 | 64 min |

Paired bootstrap over the 520 val patients (2,000 resamples; difference = concat − xattn):

| Metric | Difference | 95 % CI | P(concat better) |
|---|---|---|---|
| mAP (threshold-free) | +0.008 | [−0.027, +0.041] | 0.67 |
| macro-AUC (threshold-free) | +0.020 | [−0.003, +0.043] | 0.96 |
| macro-F1 (val-tuned thresholds) | +0.017 | [−0.025, +0.059] | 0.79 |

**Conclusion: spatial cross-attention did not help.** The concat baseline is ahead on every val metric,
but every 95 % interval includes zero, so the honest reading is "no measurable difference at this data
size", not "cross-attention hurts". Likely reasons:
1. ODIR labels are per patient, so the model never learns *which* eye has a finding, and "either eye looks
   abnormal" is already available from two pooled vectors.
2. About 2,500 training patients is little data for learning cross-eye attention, and both variants overfit
   after about 6–10 epochs.
3. Several classes are global appearance changes (cataract haze, myopic fundus) that pooling captures well.

Each variant was trained once, with one seed and one hyperparameter setting. **Future work:** repeat both
variants over several seeds, and try a deeper or tuned attention design. Those runs were left out of this
release to save GPU time.

The shipped model was chosen by the pre-registered rule: higher val macro-F1.

### 4.2 Shipped model: val vs test

| Metric | Val | **Test** |
|---|---|---|
| F1-micro | 0.694 | **0.697** |
| F1-macro | 0.661 | **0.662** |
| mAP | 0.658 | **0.674** |
| macro ROC-AUC | 0.880 | **0.889** |
| ODIR kappa | 0.640 | 0.644 |
| ODIR F1 | 0.908 | 0.909 |
| ODIR AUC | 0.916 | 0.922 |
| **ODIR score** (mean of kappa, F1, AUC) | 0.821 | **0.825** |
| ODIR score at 0.5 (official binarisation) | 0.814 | 0.823 |

Test is in line with val, so the val-based choices (thresholds, epoch, variant) did not overfit val in any
way that shows up. Notes on the ODIR score: it follows the ODIR-2019 definition on the flattened
patients × 8 matrix, so its "F1" equals flattened accuracy and is inflated by the many true negatives. It
is computed on our own test split, so **it is not comparable to the ODIR-2019 leaderboard**.

### 4.3 Per class

| Class | Threshold | Val F1 | **Test F1** | Val AUC | **Test AUC** | Test AP | Test positives |
|---|---|---|---|---|---|---|---|
| N, Normal | 0.07 | 0.706 | **0.742** | 0.843 | **0.857** | 0.684 | 171 |
| D, Diabetic retinopathy | 0.16 | 0.768 | **0.716** | 0.865 | **0.869** | 0.802 | 169 |
| G, Glaucoma | 0.94 | 0.594 | **0.690** | 0.900 | **0.940** | 0.619 | 32 |
| C, Cataract | 0.14 | 0.794 | **0.833** | 0.970 | **0.950** | 0.843 | 32 |
| A, AMD | 0.50 | 0.711 | **0.564** | 0.926 | **0.850** | 0.611 | 24 |
| H, Hypertensive retinopathy | 0.16 | 0.222 | **0.194** | 0.766 | **0.834** | 0.239 | 15 |
| M, Pathological myopia | 0.50 | 0.889 | **0.939** | 0.994 | **0.993** | 0.952 | 26 |
| O, Other | 0.65 | 0.601 | **0.621** | 0.772 | **0.822** | 0.645 | 147 |

**Best classes:** pathological myopia (test F1 0.94) and cataract (0.83). Both have distinctive,
image-wide appearance. **Worst:** hypertensive retinopathy (0.19; only 103 patients in total, subtle
vessel changes) and AMD (0.56; val→test drop on 24 test positives, which is within small-sample noise).
With 15–32 positives, rare-class F1 has wide uncertainty: one or two patients move it by about 0.05.

![Per-class F1 and AUC](results/per_class_f1_auc.png)

### 4.4 Training curves

| A, concat (shipped) | B, cross-attention |
|---|---|
| ![concat](results/curves_concat.png) | ![xattn](results/curves_xattn.png) |

Both variants **overfit**: train loss heads towards 0, while val loss reaches its minimum at epoch 3
(concat) or 6 (cross-attention) and then rises to about 1.1–1.3. Val macro-F1, mAP and AUC plateau rather than fall, so early stopping on macro-F1 kept
training into the over-confident regime. See Limitations.

### 4.5 Grad-CAM examples (test)

Grad-CAM on the last ConvNeXt stage, for the highest-probability predicted disease. The right eye is shown
in its original orientation.

`evaluate_v2.py` writes `results/gradcam/test_correct.png` and `results/gradcam/test_incorrect.png`
(3 test patients each). **They are not committed**, because they contain ODIR fundus images and I couldn't
confirm that the dataset licence allows redistribution. Regenerate them locally.

Heatmaps for diabetic retinopathy often land on lesion-like regions. For cataract they mark the hazy
periphery. These maps show *where the model looked*, not validated lesion segmentations.

### 4.6 Input check

| Input | Result |
|---|---|
| Test-split fundus images (1,038) | **3 falsely rejected (0.29 %)**. All 3 are white-canvas captures (patients 2177–2178) |
| Train-split fundus images (4,916, used for calibration) | 14 rejected (0.28 %) |
| Uniform noise, dark Gaussian noise, flat grey | rejected |
| Grey disc on black (shape right, colour wrong) | rejected |
| Ordinary photos (portrait, product photo, logo) | rejected |
| ODIR's own anterior-segment / "no fundus" images (3) | **accepted**: a known gap, see Limitations |

Details: `results/fundus_check_test.json`, `results/fundus_check_train.json`.

## 5. What changed from v1, and why

v1 (`v1/`, weights `best_optimized_model.pth`, ConvNeXt-Base) reported about 0.71 F1-micro and 0.72 F1-macro
on validation. Those numbers are not comparable with v2 and should not be quoted (see Limitations, item 9).
Problems found in the v1 run:

| v1 problem | Effect | v2 fix |
|---|---|---|
| Early stopping updated `best_f1` *before* checking `f1 > best_f1` | `no_improve` went up every epoch; training always stopped after **epoch 2 of 25** | Correct logic, patience 5 on val macro-F1 |
| `sched.step(epoch + len(pbar))` called every batch with the same value | The warm-restart cosine schedule never ran; the LR was effectively constant | `LambdaLR` warmup + cosine, stepped once per optimizer step |
| "Cross-attention" on one pooled vector per eye | With a single key the softmax weight is always 1, so it was only a gated linear mix of the two eyes | Spatial tokens (12×12 per eye) with bidirectional cross-attention, compared against a concat baseline |
| Thresholds tuned on the same val set the F1 was reported on (and checkpoint chosen on it) | Optimistic score; no untouched test set | 70/15/15 split; thresholds and model selection on val; test used once |
| Random 85/15 split of rows | Not stratified for rare labels | Patient-level iterative multi-label stratification |
| Random horizontal flips | Mixed up left/right laterality cues | Right eye mirrored to left orientation; no random flips |
| No input check | Random noise was classified as Cataract with p ≈ 1.0 | Heuristic fundus check rejects non-fundus inputs |

## 6. Live demo and running locally

**Live demo: [sally77-odir5k-dual-eye-demo.static.hf.space](https://sally77-odir5k-dual-eye-demo.static.hf.space)** (also listed as a
[Hugging Face Space](https://huggingface.co/spaces/sally77/odir5k-dual-eye-demo)).

The demo runs the model inside the visitor's browser with ONNX Runtime Web, so it is a static site with no
server, and images never leave the device. (Hugging Face now charges for hosting Gradio Spaces; a static
site avoids that.)

- `scripts/export_onnx.py` exports the model to ONNX with float16 weights (100 MB instead of 200 MB; all
  arithmetic stays float32). ONNX has no autograd, so the Grad-CAM gradient is written out by hand inside the
  graph. For the concat head, the gradient with respect to the feature map is the same at every position,
  so it reduces to a backward pass through the small head. The graph outputs the probabilities and the
  Grad-CAM maps for all 8 classes and both eyes.
- `web/preprocess.js` ports the preprocessing and the fundus check from Python. It reproduces OpenCV's
  `INTER_AREA` weights, the fixed-point Gaussian blur and the JPEG q95 round-trip, because the model is
  sensitive to small pixel changes (section 7).
- **Checked against the Python pipeline** on 40 validation pairs in headless Chrome: none of the 320 class
  decisions differ, on either the WebGPU or the CPU backend, and the largest probability difference is
  0.0017. Crops match to within one grey level, and the fundus-check features match.
- **Speed** (laptop with an RTX 3050): about 2 s per pair on WebGPU (the first run takes longer while the
  GPU warms up) and 3 to 6 s on the CPU with 4 threads. The first visit downloads the 100 MB model once;
  the browser then keeps it. Multi-threading needs cross-origin isolation, which the direct URL above
  provides; inside the embedded Space page the CPU path runs on one thread (about 8 s).

To run the Python version (with the Gradio app) locally:

```bash
git clone https://github.com/sanchita-suni/PAML---Ocular-Disease-Detection
cd PAML---Ocular-Disease-Detection
pip install -r requirements.txt gradio

python inference.py left.jpg right.jpg   # CLI prediction
python app.py                            # Gradio demo at http://127.0.0.1:7860
```

`inference.py` loads `checkpoints/v2/model.pth` + `config.json` if present, otherwise it downloads them
from the Hugging Face model repo named in `HF_MODEL_REPO`
(default [`sally77/odir5k-dual-eye-convnext`](https://huggingface.co/sally77/odir5k-dual-eye-convnext)),, so
`python app.py` works straight after cloning.

Reproduce training and evaluation (GPU; ODIR-5K from Kaggle, which is not redistributed here):

```bash
pip install -r requirements-train.txt
python scripts/prepare_data.py --odir <ODIR-5K/ODIR-5K> --cache <cache_384>   # split check + cropped cache
python train_v2.py --variant xattn  --out runs/v2_xattn  --cache <cache_384>
python train_v2.py --variant concat --out runs/v2_concat --cache <cache_384>
python evaluate_v2.py --runs runs/v2_concat runs/v2_xattn                      # val tuning, test once
python scripts/calibrate_fundus_check.py --odir <ODIR-5K/ODIR-5K> --split test --report results/fundus_check_test.json
```

## 7. Limitations

1. **Not clinically validated.** This is a portfolio / course project: no prospective evaluation, no
   clinician review, and not a medical device. **Research demo, not for diagnosis.**
2. **Patient-level labels.** ODIR gives one label vector per patient. The model can't say *which* eye is
   affected, and per-eye Grad-CAM is only a visual aid. (The per-eye diagnostic keywords in ODIR could be
   used to build per-eye labels in future.)
3. **Label noise and artefacts.** ODIR labels are derived from free-text diagnostic keywords. "Other" is a
   mixed bag of conditions. Image-quality notes are part of the keywords: "lens dust" appears for 265
   patients and "low image quality" for 19, including on eyes of patients labelled Normal. The model can
   pick up such artefacts as shortcuts.
4. **Small rare classes.** Hypertensive retinopathy (103 patients) and AMD (164) have 15–24 test positives.
   Their F1 values are uncertain to about ±0.1, and H is essentially not solved (F1 0.19).
5. **Over-confident and fragile.** Both runs overfit (val loss climbs after epoch 3–6) and the model's
   probabilities are not calibrated: some tuned thresholds sit at the extremes (Normal 0.07, Glaucoma
   0.94). It's also sensitive to tiny input changes. Re-encoding the input as JPEG (q95, about 1 grey
   level per pixel on average) changed 3.3 % of per-class decisions before inference was made to apply
   exactly the same JPEG round-trip as the training cache. Treat the probabilities in the demo as scores,
   not risks. Temperature scaling on val, stronger regularisation, or stopping on val loss are the obvious
   next steps.
6. **Single seed, one configuration per variant.** The concat-vs-cross-attention conclusion is "no
   measurable difference", based on one run each (future work: multiple seeds).
7. **Dataset bias.** The data comes from Chinese hospitals and a limited set of cameras. Performance on other
   populations, devices or image quality is unknown. There is no external test set.
8. **The input check is a heuristic.** It rejects noise and ordinary photos, but it accepts some non-fundus
   eye photos (ODIR's anterior-segment images), and it rejects a rare white-canvas capture format. It is not
   an out-of-distribution or image-quality guarantee.
9. **v1 is not comparable.** v1's 0.71 / 0.72 came from a different random split, with thresholds tuned on
   the reporting set, and its training split overlaps v2's test patients, so v1 cannot be scored on v2's
   test split either.

## 8. Repository layout

| Path | Purpose |
|---|---|
| `odir/` | Package: preprocessing, data/split, model (both variants), metrics, Grad-CAM, fundus check |
| `train_v2.py` / `evaluate_v2.py` | Training (resumable) and the one-time final evaluation |
| `scripts/` | Data preparation, fundus-check calibration, GPU benchmark, ONNX export |
| `splits/` | The committed patient-level split and class counts |
| `results/` | Metrics (`results.json`, `summary.md`), curves, per-class chart, fundus-check reports (Grad-CAM figures are generated locally) |
| `inference.py` / `app.py` | v2 inference API and Gradio demo (local) |
| `web/` | The live in-browser demo (static site: ONNX Runtime Web, JS port of the preprocessing and input check) |
| `deploy/` | Model card, Space READMEs and deployment commands |
| `v1/`, `best_optimized_model.pth` | The original v1 code and weights, kept for reference |

## Acknowledgements

ODIR-5K: Peking University / Shanggong Medical Technology (ODIR-2019 challenge). Backbone:
[`timm`](https://github.com/huggingface/pytorch-image-models) ConvNeXt (Liu et al., 2022).
