# -*- coding: utf-8 -*-
"""
明场时序成像仿真器

把微室细胞状态渲染为明场显微镜风格的灰度图像栈（uint8），
含：暗环亮心的细胞外观、离焦 ghost、光晕、照度不均、散粒噪声、
随机碎屑/气泡伪影。同时输出真值 mask（用于 U-Net 训练与分割评估）。

成像参数同时是硬件成像模块的规格书（见 SYSTEM_DESIGN.md §3.1）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .cell_sim import Cell


@dataclass
class FrameRender:
    image: np.ndarray      # (H, W) uint8
    mask: np.ndarray       # (H, W) uint16, 值=cell cid（真值，仅训练/评估用）
    alive_mask: np.ndarray # (H, W) uint8, 仅活细胞


class BrightfieldRenderer:
    """把微米坐标细胞渲染到像素平面。"""

    def __init__(self, pixels_per_um: float = 1.2, size_um: float = 320.0,
                 bg_level: float = 200.0, noise_sigma: float = 3.0,
                 debris_prob: float = 0.05, rng: Optional[np.random.Generator] = None):
        self.ppu = pixels_per_um
        self.size_um = size_um
        self.size_px = int(round(size_um * pixels_per_um))
        self.bg = bg_level
        self.sigma = noise_sigma
        self.debris_prob = debris_prob
        self.rng = rng or np.random.default_rng()

        # 照度不均（低频）底场
        yy, xx = np.mgrid[0:self.size_px, 0:self.size_px].astype(np.float32)
        self.flatfield = (1.0 + 0.06 * np.sin(2 * np.pi * xx / self.size_px)
                          + 0.05 * np.cos(2 * np.pi * yy / (self.size_px * 1.4)))

    # ------------------------------------------------------------------

    def _cell_stamp(self, r_major_px: float, r_minor_px: float, ghost: bool,
                    ghost_fade: float = 1.0) -> np.ndarray:
        """渲染单细胞：活细胞=暗环灰芯（明场典型）；死亡 ghost=亮斑（随剩余帧数淡出）"""
        k = int(np.ceil(r_major_px * 2.2))
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1].astype(np.float32)
        a, b = max(r_major_px, 0.6), max(r_minor_px, 0.6)
        e = (xx / a) ** 2 + (yy / b) ** 2
        core = np.exp(-e / 1.35)
        ring = np.exp(-((np.sqrt(e) - 0.92) ** 2) / 0.05)
        if ghost:
            contrast = ghost_fade * (0.45 * core + 0.12 * ring)   # 亮目标（死亡残影）
        else:
            contrast = -0.62 * core - 0.30 * ring                    # 暗目标
        return contrast

    def render(self, cells: List[Cell]) -> FrameRender:
        H = W = self.size_px
        img = np.full((H, W), self.bg, np.float32)
        mask = np.zeros((H, W), np.uint16)
        alive = np.zeros((H, W), np.uint8)

        for c in cells:
            px = int(round(c.x * self.ppu))
            py = int(round(c.y * self.ppu))
            rM = c.r_major * self.ppu
            rm = c.r_minor * self.ppu
            fade = 1.0 if c.alive else (c.ghost / 3.0)
            stamp = self._cell_stamp(rM, rm, ghost=not c.alive, ghost_fade=fade)
            k = stamp.shape[0] // 2
            x0, x1 = max(px - k, 0), min(px + k + 1, W)
            y0, y1 = max(py - k, 0), min(py + k + 1, H)
            if x0 >= x1 or y0 >= y1:
                continue
            sub = stamp[y0 - (py - k):y1 - (py - k), x0 - (px - k):x1 - (px - k)]
            img[y0:y1, x0:x1] += sub * self.bg
            if c.alive:
                mm = mask[y0:y1, x0:x1]
                mm[(sub < -0.05)] = c.cid
                alive[y0:y1, x0:x1][mm > 0] = 1
            # ghost（亮目标）不计入活细胞真值 mask

        # 碎屑伪影（低概率，亮团）
        if self.rng.random() < self.debris_prob:
            for _ in range(int(self.rng.integers(1, 3))):
                dx = int(self.rng.integers(0, W))
                dy = int(self.rng.integers(0, H))
                r = float(self.rng.uniform(2, 5))
                R = 8
                y0, y1 = max(dy - R, 0), min(dy + R + 1, H)
                x0, x1 = max(dx - R, 0), min(dx + R + 1, W)
                yy, xx = np.mgrid[y0:y1, x0:x1]
                d2 = (xx - dx) ** 2 + (yy - dy) ** 2
                img[y0:y1, x0:x1] += 35 * np.exp(-d2 / (2 * r * r))

        # 平场 + 噪声
        img *= self.flatfield
        img += self.rng.normal(0, self.sigma, (H, W))
        out = np.clip(img, 0, 255).astype(np.uint8)
        return FrameRender(image=out, mask=mask, alive_mask=alive)


def render_chamber_stack(cells_per_frame: List[List[Cell]], pixels_per_um: float = 1.2,
                         size_um: float = 320.0, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """整个微室的时序渲染。返回 (T,H,W) uint8 图像栈与 (T,H,W) uint16 真值mask"""
    rng = np.random.default_rng(seed)
    rd = BrightfieldRenderer(pixels_per_um=pixels_per_um, size_um=size_um, rng=rng)
    T = len(cells_per_frame)
    H = W = rd.size_px
    stack = np.zeros((T, H, W), np.uint8)
    masks = np.zeros((T, H, W), np.uint16)
    for t, cells in enumerate(cells_per_frame):
        fr = rd.render(cells)
        stack[t] = fr.image
        masks[t] = fr.mask
    return stack, masks
