| Metric | Val | Test |
|---|---|---|
| F1-micro | 0.694 | 0.697 |
| F1-macro | 0.661 | 0.662 |
| mAP | 0.658 | 0.674 |
| AUC (macro) | 0.880 | 0.889 |
| ODIR kappa | 0.640 | 0.644 |
| ODIR F1 | 0.908 | 0.909 |
| ODIR AUC | 0.916 | 0.922 |
| **ODIR score** | 0.821 | 0.825 |
| ODIR score at 0.5 (official binarisation) | 0.814 | 0.823 |

| Class | Threshold | Val F1 | Test F1 | Val AUC | Test AUC | Test AP | Test support |
|---|---|---|---|---|---|---|---|
| N (Normal) | 0.07 | 0.706 | 0.742 | 0.843 | 0.857 | 0.684 | 171 |
| D (Diabetic retinopathy) | 0.16 | 0.768 | 0.716 | 0.865 | 0.869 | 0.802 | 169 |
| G (Glaucoma) | 0.94 | 0.594 | 0.690 | 0.900 | 0.940 | 0.619 | 32 |
| C (Cataract) | 0.14 | 0.794 | 0.833 | 0.970 | 0.950 | 0.843 | 32 |
| A (Age-related macular degeneration) | 0.50 | 0.711 | 0.564 | 0.926 | 0.850 | 0.611 | 24 |
| H (Hypertensive retinopathy) | 0.16 | 0.222 | 0.194 | 0.766 | 0.834 | 0.239 | 15 |
| M (Pathological myopia) | 0.50 | 0.889 | 0.939 | 0.994 | 0.993 | 0.952 | 26 |
| O (Other diseases / abnormalities) | 0.65 | 0.601 | 0.621 | 0.772 | 0.822 | 0.645 | 147 |

| Variant | Val F1-macro | Val F1-micro | Val mAP | Val AUC | Val ODIR | Best epoch | Epochs run | Train time |
|---|---|---|---|---|---|---|---|---|
| concat (shipped) | 0.661 | 0.694 | 0.658 | 0.880 | 0.821 | 18 | 23 | 62 min |
| xattn | 0.644 | 0.663 | 0.650 | 0.860 | 0.804 | 14 | 19 | 64 min |
