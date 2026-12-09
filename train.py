# ======================================================================
# 🔥 Optimized ODIR-5K Dual-Eye CNN with Gated Cross-Attention (COLAB)
# ======================================================================

import kagglehub
path = kagglehub.dataset_download("andrewmvd/ocular-disease-recognition-odir5k")
print("Dataset path:", path)

BASE = f"{path}/ODIR-5K/ODIR-5K"

# =========================================================
# IMPORTS (SAFE)
# =========================================================
import os, warnings, torch, timm
import numpy as np, pandas as pd
from PIL import Image
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

import albumentations as A
from albumentations.pytorch import ToTensorV2

from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

IMG_SIZE = 384
BATCH_SIZE = 6
EPOCHS = 25
LR = 4e-5
CLASSES = ['N','D','G','C','A','H','M','O']
NUM_CLASSES = len(CLASSES)

# =========================================================
# LOAD LABELS
# =========================================================
df = pd.read_excel(os.path.join(BASE,"data.xlsx"))

def build_df(df):
    rows = []
    for _,r in df.iterrows():
        left = os.path.join(BASE,"Training Images",f"{r['ID']}_left.jpg")
        right = os.path.join(BASE,"Training Images",f"{r['ID']}_right.jpg")
        if os.path.exists(left) and os.path.exists(right):
            rows.append({
                "left": left,
                "right": right,
                "labels": [int(r[c]) for c in CLASSES]
            })
    return pd.DataFrame(rows)

df_all = build_df(df)
train_df, val_df = train_test_split(df_all, test_size=0.15, random_state=42)
print("Train size:", len(train_df), "Val size:", len(val_df))

# =========================================================
# DATA AUGMENTATIONS (SAFE)
# =========================================================
train_tf = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.2),
    A.Rotate(limit=15, p=0.7),
    A.GridDistortion(num_steps=5, distort_limit=0.2, p=0.4),
    A.ColorJitter(brightness=0.3, contrast=0.3, p=0.4),
    A.RandomBrightnessContrast(0.2,0.2,p=0.5),
    A.CLAHE(clip_limit=2.0, p=0.3),
    A.Normalize(mean=(0.485,0.456,0.406),
                std=(0.229,0.224,0.225)),
    ToTensorV2(),
])

val_tf = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=(0.485,0.456,0.406),
                std=(0.229,0.224,0.225)),
    ToTensorV2(),
])

# =========================================================
# DATASET
# =========================================================
class EyeDS(Dataset):
    def __init__(self, df, tf):
        self.df = df.reset_index(drop=True)
        self.tf = tf

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        L = np.array(Image.open(r["left"]).convert("RGB"))
        R = np.array(Image.open(r["right"]).convert("RGB"))
        y = torch.tensor(r["labels"], dtype=torch.float32)

        L = self.tf(image=L)["image"]
        R = self.tf(image=R)["image"]
        return L, R, y

train_ds = EyeDS(train_df, train_tf)
val_ds   = EyeDS(val_df,   val_tf)

label_arr = np.stack(train_df["labels"].values)
pos_counts = label_arr.sum(axis=0)
neg_counts = len(label_arr) - pos_counts
pos_weights = torch.tensor(neg_counts/np.maximum(pos_counts,1),
                           dtype=torch.float32, device=DEVICE)

sampler = WeightedRandomSampler(
    weights=1.0/(label_arr.sum(axis=1)+1e-4),
    num_samples=len(label_arr),
    replacement=True
)

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2)
val_dl   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

# =========================================================
# GATED CROSS-ATTENTION BLOCK
# =========================================================
class GatedCrossAttn(nn.Module):
    def __init__(self, dim=512, heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=0.2, batch_first=True)
        self.gate = nn.Parameter(torch.ones(1))
        self.norm = nn.LayerNorm(dim)

    def forward(self, q, k):
        out,_ = self.attn(q, k, k)
        return self.norm(q + self.gate*out)

# =========================================================
# OPTIMIZED DUAL-EYE CNN
# =========================================================
class DualCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.bb = timm.create_model("convnext_base", pretrained=True, num_classes=0)
        self.bb.set_grad_checkpointing(True)

        dim = self.bb.num_features
        self.left_proj  = nn.Linear(dim, 512)
        self.right_proj = nn.Linear(dim, 512)

        self.cross_lr = GatedCrossAttn(512)
        self.cross_rl = GatedCrossAttn(512)

        self.fc = nn.Sequential(
            nn.Linear(512*3, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, NUM_CLASSES)
        )

    def forward(self, L, R):
        Lf = self.bb(L)
        Rf = self.bb(R)

        Lp = self.left_proj(Lf).unsqueeze(1)
        Rp = self.right_proj(Rf).unsqueeze(1)

        Lx = self.cross_lr(Lp, Rp)
        Rx = self.cross_rl(Rp, Lp)

        fused = (Lx + Rx).squeeze(1) / 2
        out = torch.cat([Lx.squeeze(1), Rx.squeeze(1), fused], dim=1)
        return self.fc(out)

model = DualCNN().to(DEVICE)

# =========================================================
# LOSS
# =========================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.5):
        super().__init__()
        self.alpha=alpha; self.gamma=gamma

    def forward(self, logits, y):
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction='none')
        pt = torch.exp(-bce)
        return ((self.alpha*y + (1-self.alpha)*(1-y)) * (1-pt)**self.gamma * bce).mean()

focal = FocalLoss()
bce = nn.BCEWithLogitsLoss(pos_weight=pos_weights)

def hybrid_loss(x,y):
    return 0.8*bce(x,y) + 0.2*focal(x,y)

# =========================================================
# OPTIMIZER + LR SCHEDULER
# =========================================================
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=3, T_mult=2)
scaler = torch.cuda.amp.GradScaler()

# =========================================================
# THRESHOLD TUNING
# =========================================================
def tune_thresholds(true, prob):
    best = []
    for i in range(NUM_CLASSES):
        best_f, best_t = 0,0.5
        for t in np.linspace(0.1,0.9,25):
            p = (prob[:,i]>t).astype(int)
            f = f1_score(true[:,i], p, zero_division=0)
            if f > best_f:
                best_f, best_t = f,t
        best.append(best_t)
    return np.array(best)

# =========================================================
# TEST-TIME AUGMENTATION
# =========================================================
def tta(model,L,R):
    with torch.no_grad():
        orig = torch.sigmoid(model(L,R)).cpu().numpy()
        flip = torch.sigmoid(model(torch.flip(L,[-1]), torch.flip(R,[-1]))).cpu().numpy()
    return (orig + flip) / 2

# =========================================================
# TRAINING LOOP
# =========================================================
best_f1 = 0
no_improve = 0
patience = 2

for epoch in range(1,EPOCHS+1):
    model.train()
    pbar = tqdm(train_dl, desc=f"Epoch {epoch}/{EPOCHS}")

    for L,R,y in pbar:
        L,R,y = L.to(DEVICE), R.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()

        with torch.cuda.amp.autocast():
            out = model(L,R)
            loss = hybrid_loss(out,y)

        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step(epoch + len(pbar))

        pbar.set_postfix({"loss": float(loss)})

    # ------------------ Validation ------------------
    model.eval()
    allp, alll = [], []

    with torch.no_grad():
        for L,R,y in val_dl:
            L,R,y = L.to(DEVICE), R.to(DEVICE), y.to(DEVICE)
            preds = tta(model,L,R)
            allp.append(preds)
            alll.append(y.cpu().numpy())

    allp, alll = np.vstack(allp), np.vstack(alll)

    thresholds = tune_thresholds(alll, allp)
    final_preds = (allp > thresholds).astype(int)

    f1_micro = f1_score(alll, final_preds, average="micro")
    f1_macro = f1_score(alll, final_preds, average="macro")

    print(f"\nVAL F1-MICRO: {f1_micro:.4f} | F1-MACRO: {f1_macro:.4f}")
    print("Thresholds:", thresholds.round(3))

    # ============================
    # 🔥 CHECKPOINT + EARLY STOPPING
    # ============================
    # Fixed: the original code set best_f1 before the improvement check, so the
    # check never passed and no_improve went up every epoch. The shipped
    # checkpoint was trained with that bug (training stopped after 2 epochs).
    if f1_micro > best_f1:
        best_f1 = f1_micro
        no_improve = 0     # reset counter if improved
        torch.save(model.state_dict(),"best_optimized_model.pth")
        np.save("best_thresholds.npy", thresholds)
        print("💾 Saved BEST model!")
    else:
        no_improve += 1
        print(f"⚠️ No improvement for {no_improve} epoch(s).")

    # If patience exceeded → stop training loop gracefully
    if no_improve >= patience:
        print("🛑 Early stopping triggered — stopping training loop.")
        break


print("🔥 BEST F1-MICRO:", best_f1)
