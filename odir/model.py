"""
v2 dual-eye model. Author: Sanchita Sunil

Both variants share one ConvNeXt backbone (the same weights for each eye) and the same head.
They differ only in how the two eyes are fused:

  concat : global-average-pool each eye's feature map -> project -> concat -> head
  xattn  : keep each eye's spatial feature map as tokens -> project (+ positional embedding)
           -> bidirectional cross-attention (left attends to right, right attends to left),
              each with residual + LayerNorm and a feed-forward block
           -> mean-pool tokens per eye -> concat -> head
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn

from . import NUM_CLASSES


class CrossAttnBlock(nn.Module):
    """Pre-norm-free (post-norm) cross-attention block: x attends to y."""

    def __init__(self, dim: int, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x, y, need_weights: bool = False):
        a, w = self.attn(x, y, y, need_weights=need_weights)
        x = self.norm1(x + a)
        x = self.norm2(x + self.ffn(x))
        return x, w


class DualEyeNet(nn.Module):
    def __init__(
        self,
        variant: str = "xattn",
        backbone: str = "convnext_small",
        pretrained: bool = True,
        img_size: int = 384,
        dim: int = 256,
        heads: int = 8,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        assert variant in ("concat", "xattn")
        self.variant = variant
        self.bb = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="")
        if grad_checkpointing:
            self.bb.set_grad_checkpointing(True)
        c = self.bb.num_features
        n_tok = (img_size // 32) ** 2  # ConvNeXt total stride is 32

        self.proj = nn.Sequential(nn.Linear(c, dim), nn.LayerNorm(dim))
        if variant == "xattn":
            self.pos = nn.Parameter(torch.zeros(1, n_tok, dim))
            nn.init.trunc_normal_(self.pos, std=0.02)
            self.l2r = CrossAttnBlock(dim, heads)  # left queries attend to right keys/values
            self.r2l = CrossAttnBlock(dim, heads)  # right queries attend to left keys/values
        self.head = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.GELU(), nn.Dropout(0.3), nn.Linear(dim, NUM_CLASSES)
        )

    def features(self, x):
        """Backbone feature map, (B, C, H, W) after the backbone's final norm."""
        return self.bb.forward_features(x)

    def forward(self, L, R, return_attn: bool = False):
        B = L.shape[0]
        f = self.features(torch.cat([L, R], dim=0))  # one backbone pass for both eyes
        fl, fr = f[:B], f[B:]
        if self.variant == "concat":
            zl = self.proj(fl.mean(dim=(2, 3)))
            zr = self.proj(fr.mean(dim=(2, 3)))
            attn = None
        else:
            tl = self.proj(fl.flatten(2).transpose(1, 2)) + self.pos  # (B, HW, dim)
            tr = self.proj(fr.flatten(2).transpose(1, 2)) + self.pos
            xl, wl = self.l2r(tl, tr, need_weights=return_attn)
            xr, wr = self.r2l(tr, tl, need_weights=return_attn)
            zl, zr = xl.mean(dim=1), xr.mean(dim=1)
            attn = (wl, wr)
        logits = self.head(torch.cat([zl, zr], dim=1))
        return (logits, attn) if return_attn else logits

    def param_groups(self, lr_backbone: float, lr_head: float, weight_decay: float):
        """AdamW groups: lower LR for the backbone; no weight decay on norms, biases, pos-emb."""
        groups = {k: [] for k in ("bb_decay", "bb_no", "hd_decay", "hd_no")}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            no_decay = p.ndim <= 1 or n.endswith(".pos") or n == "pos"
            key = ("bb" if n.startswith("bb.") else "hd") + ("_no" if no_decay else "_decay")
            groups[key].append(p)
        return [
            {"params": groups["bb_decay"], "lr": lr_backbone, "weight_decay": weight_decay},
            {"params": groups["bb_no"], "lr": lr_backbone, "weight_decay": 0.0},
            {"params": groups["hd_decay"], "lr": lr_head, "weight_decay": weight_decay},
            {"params": groups["hd_no"], "lr": lr_head, "weight_decay": 0.0},
        ]
