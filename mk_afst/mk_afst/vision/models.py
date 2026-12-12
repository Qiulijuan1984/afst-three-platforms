# -*- coding: utf-8 -*-
"""
torch 模型层（可选增强，无 torch 时核心管线自动降级为经典CV+ML）

  1) UNetSmall      —— 轻量 U-Net 前景分割（scripts/train_unet.py 在仿真标注上训练）
  2) FungalFM       —— 显微智能基础模型（MAE 自监督预训练骨架）
                       scripts/pretrain_fungalfm.py 在无标注时序图像上自监督预训练，
                       下游少样本微调 → 新菌种/新药物/新成像条件适配
设计要点：小参数量（CPU 可训）、patch 化 MAE、时序帧作为天然增强视图。
"""
from __future__ import annotations

import math

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False
    torch = None
    nn = None


# ---------------------------------------------------------------------------
# 轻量 U-Net
# ---------------------------------------------------------------------------

if HAS_TORCH:

    class ConvBlock(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

        def forward(self, x):
            return self.net(x)

    class UNetSmall(nn.Module):
        """输入 (B,1,H,W) 归一化图像 → (B,1,H,W) 前景概率（logit）"""

        def __init__(self, base: int = 16):
            super().__init__()
            b = base
            self.e1 = ConvBlock(1, b)
            self.e2 = ConvBlock(b, b * 2)
            self.e3 = ConvBlock(b * 2, b * 4)
            self.pool = nn.MaxPool2d(2)
            self.bottleneck = ConvBlock(b * 4, b * 8)
            self.u3 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2)
            self.d3 = ConvBlock(b * 8, b * 4)
            self.u2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
            self.d2 = ConvBlock(b * 4, b * 2)
            self.u1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
            self.d1 = ConvBlock(b * 2, b)
            self.out = nn.Conv2d(b, 1, 1)

        def forward(self, x):
            c1 = self.e1(x)
            c2 = self.e2(self.pool(c1))
            c3 = self.e3(self.pool(c2))
            bt = self.bottleneck(self.pool(c3))
            u3 = self.d3(torch.cat([self.u3(bt), c3], dim=1))
            u2 = self.d2(torch.cat([self.u2(u3), c2], dim=1))
            u1 = self.d1(torch.cat([self.u1(u2), c1], dim=1))
            return self.out(u1)

    # -----------------------------------------------------------------------
    # FungalFM：MAE 式自监督显微基础模型
    # -----------------------------------------------------------------------

    class PatchEmbed(nn.Module):
        def __init__(self, img_size=96, patch=8, dim=128):
            super().__init__()
            self.n = img_size // patch
            self.proj = nn.Conv2d(1, dim, kernel_size=patch, stride=patch)

        def forward(self, x):
            x = self.proj(x)                      # (B, dim, n, n)
            return x.flatten(2).transpose(1, 2)   # (B, n², dim)

    class TransformerBlock(nn.Module):
        def __init__(self, dim=128, heads=4, mlp=4):
            super().__init__()
            self.n1 = nn.LayerNorm(dim)
            self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.n2 = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp), nn.GELU(),
                                     nn.Linear(dim * mlp, dim))

        def forward(self, x):
            h = self.n1(x)
            x = x + self.attn(h, h, h)[0]
            return x + self.mlp(self.n2(x))

    class FungalFM(nn.Module):
        """MAE-lite：随机遮挡 60% patch，编码器重建像素。
        预训练后 encoder 输出作为下游（分割/机制/少样本适配）的通用表征。

        用法：
            fm = FungalFM()
            loss = fm.mae_loss(x)          # x: (B,1,96,96) 归一化明场 patch
            emb = fm.encode(x)             # (B, n², dim) 表征
        """

        def __init__(self, img_size=96, patch=8, dim=128, depth=6, heads=4, mask_ratio=0.6):
            super().__init__()
            self.pe = PatchEmbed(img_size, patch, dim)
            self.mask_ratio = mask_ratio
            self.encoder = nn.ModuleList([TransformerBlock(dim, heads) for _ in range(depth)])
            self.norm = nn.LayerNorm(dim)
            self.pos = nn.Parameter(torch.zeros(1, (img_size // patch) ** 2, dim))
            nn.init.trunc_normal_(self.pos, std=0.02)
            self.decoder = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(),
                                         nn.Linear(dim // 2, patch * patch))

        def _mask_tokens(self, tokens):
            B, N, _ = tokens.shape
            n_mask = int(N * self.mask_ratio)
            noise = torch.rand(B, N, device=tokens.device)
            ids = torch.argsort(noise, dim=1)
            mask = torch.zeros(B, N, device=tokens.device)
            mask.scatter_(1, ids[:, :n_mask], 1.0)
            return mask

        def mae_loss(self, x):
            tokens = self.pe(x) + self.pos
            mask = self._mask_tokens(tokens)             # 1=被遮挡
            keep = 1.0 - mask
            keep_tokens = tokens * keep.unsqueeze(-1)    # 简化：遮挡位置置零（MAE 变体）
            h = keep_tokens
            for blk in self.encoder:
                h = blk(h)
            h = self.norm(h)
            rec = self.decoder(h)                        # (B,N,P²)
            # 重建目标 = 原始像素 patch（与 PatchEmbed 相同的行列展开顺序）
            B, C, H, W = x.shape
            P = self.pe.proj.kernel_size[0]
            xp = x.view(B, C, self.pe.n, P, self.pe.n, P)
            xp = xp.permute(0, 2, 4, 1, 3, 5).reshape(B, self.pe.n * self.pe.n, C * P * P)
            loss = ((rec - xp) ** 2).mean(dim=-1)
            return (loss * mask).sum() / mask.sum().clamp(min=1)

        def encode(self, x):
            h = self.pe(x) + self.pos
            for blk in self.encoder:
                h = blk(h)
            return self.norm(h)


def load_unet(path: str, device: str = "cpu"):
    """加载训练好的 U-Net checkpoint（无 torch / 文件不存在返回 None）"""
    if not HAS_TORCH:
        return None
    import os
    if not os.path.exists(path):
        return None
    model = UNetSmall()
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device).eval()
    return model
