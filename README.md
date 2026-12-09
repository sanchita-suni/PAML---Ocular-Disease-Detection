# Dual-Eye Retinal Disease Screening on ODIR-5K

**Author:** Sanchita Sunil · **Live demo:** [Hugging Face Space](https://huggingface.co/spaces/SPACE_OWNER/SPACE_NAME) *(link placeholder)* · **Licence:** MIT

> ⚠️ **Research demo, not a medical device, not for diagnosis.**

A multi-label classifier that looks at a **pair** of fundus photographs (left and right eye of the
same patient) and predicts which of the 8 ODIR-5K categories apply. **v2** retrains the model with a
leak-free patient-level train/val/test split. It compares a plain concatenation baseline with real
spatial cross-attention between the two eyes, and adds an input check that rejects images that are not
fundus photos.

![Demo screenshot](docs/demo.png)
*Screenshot / GIF placeholder: add `docs/demo.png` once the Space is live.*

<!-- RESULTS_HEADLINE -->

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

<!-- METHOD_DETAILS -->

## 4. Results

<!-- RESULTS -->

## 5. What changed from v1, and why

v1 (`v1/`, weights `best_optimized_model.pth`) reported about 0.71 F1-micro and 0.72 F1-macro on validation.
Those numbers are not comparable with v2 and should not be quoted. Problems found in the v1 run:

| v1 problem | Effect | v2 fix |
|---|---|---|
| Early stopping updated `best_f1` *before* checking `f1 > best_f1` | `no_improve` went up every epoch; training always stopped after **epoch 2 of 25** | Correct logic, patience 5 on val macro-F1 |
| `sched.step(epoch + len(pbar))` called every batch with the same value | The warm-restart cosine schedule never ran; the LR was effectively constant | `LambdaLR` warmup + cosine, stepped once per optimizer step |
| "Cross-attention" on one pooled vector per eye | With a single key the softmax weight is always 1, so it was only a gated linear mix of the two eyes | Spatial tokens (12×12 per eye) with bidirectional cross-attention, compared against a concat baseline |
| Thresholds tuned on the same val set the F1 was reported on (and checkpoint chosen on it) | Optimistic score; no untouched test set | 70/15/15 split; thresholds and model selection on val; test used once |
| Random 85/15 split of rows | Not stratified for rare labels | Patient-level iterative multi-label stratification |
| Random horizontal flips | Mixed up left/right laterality cues | Right eye mirrored to left orientation; no random flips |
| No input check | Random noise was classified as Cataract with p ≈ 1.0 | Heuristic fundus check rejects non-fundus inputs |

## 6. Run locally

```bash
git clone https://github.com/sanchita-suni/PAML---Ocular-Disease-Detection
cd PAML---Ocular-Disease-Detection
pip install -r requirements.txt gradio

python inference.py left.jpg right.jpg   # CLI prediction
python app.py                            # Gradio demo at http://127.0.0.1:7860
```

`inference.py` loads `checkpoints/v2/model.pth` + `config.json` if present, otherwise it downloads them
from the Hugging Face model repo named in `HF_MODEL_REPO`.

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

<!-- LIMITATIONS -->

## 8. Repository layout

| Path | Purpose |
|---|---|
| `odir/` | Package: preprocessing, data/split, model (both variants), metrics, Grad-CAM, fundus check |
| `train_v2.py` / `evaluate_v2.py` | Training (resumable) and the one-time final evaluation |
| `scripts/` | Data preparation, fundus-check calibration, GPU benchmark |
| `splits/` | The committed patient-level split and class counts |
| `results/` | Metrics (`results.json`, `summary.md`), curves, per-class chart, Grad-CAM examples |
| `inference.py` / `app.py` | v2 inference API and Gradio demo |
| `deploy/` | Hugging Face Space README, model card, deployment commands |
| `v1/`, `best_optimized_model.pth` | The original v1 code and weights, kept for reference |

## Acknowledgements

ODIR-5K: Peking University / Shanggong Medical Technology (ODIR-2019 challenge). Backbone:
[`timm`](https://github.com/huggingface/pytorch-image-models) ConvNeXt (Liu et al., 2022).
