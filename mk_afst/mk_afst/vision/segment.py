# -*- coding: utf-8 -*-
"""
细胞实例分割（明场，免标记）

v0 提供两条路径：
  1) classical : 差分高斯 + Otsu + 形态学清理 + 连通域 → 对合成明场图稳健、零训练
  2) unet      : 轻量 U-Net（torch 可选），训练脚本 scripts/train_unet.py
输出统一的 CellObservation 列表，供 track.py 使用。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from scipy import ndimage as ndi


@dataclass
class CellObservation:
    frame: int
    label: int          # 该帧内的连通域编号
    cy: float           # 像素
    cx: float
    area: float         # 像素²
    axis_major: float
    axis_minor: float
    eccentricity: float
    mean_int: float
    solid: float        # 面积/凸包面积（轮廓破损度）
    is_ghost_like: bool # 亮心淡影（死亡候选）
    bbox: tuple


# ---------------------------------------------------------------------------
# 经典分割
# ---------------------------------------------------------------------------

def _otsu(img: np.ndarray) -> float:
    hist, _ = np.histogram(img, bins=256, range=(0, 256))
    p = hist.astype(np.float64); p /= p.sum() + 1e-12
    w0 = np.cumsum(p); mu = np.cumsum(p * np.arange(256))
    muT = mu[-1]
    between = (muT * w0 - mu) ** 2 / (w0 * (1 - w0) + 1e-12)
    return float(np.argmax(between))


def _regionprops(bin_img: np.ndarray, label_img: np.ndarray,
                 gray: np.ndarray, frame: int,
                 min_area: float, max_area: float) -> List[CellObservation]:
    out: List[CellObservation] = []
    labs = np.unique(label_img)
    for lb in labs:
        if lb == 0:
            continue
        ys, xs = np.where(label_img == lb)
        area = float(len(ys))
        if area < min_area or area > max_area:
            continue
        cy, cx = ys.mean(), xs.mean()
        # 二阶矩主轴
        yyc, xxc = ys - cy, xs - cx
        cov = np.array([[ (xxc**2).mean(), (xxc*yyc).mean()],
                        [(xxc*yyc).mean(), (yyc**2).mean()]])
        ev, evec = np.linalg.eigh(cov)
        a2, b2 = ev[1], ev[0]                     # 大/小特征值
        axis_major = 4.0 * math_sqrt(a2) if a2 > 0 else 1.0
        axis_minor = 4.0 * math_sqrt(b2) if b2 > 0 else 1.0
        ecc = float(np.sqrt(max(1 - b2 / (a2 + 1e-9), 0.0)))
        mean_int = float(gray[ys, xs].mean())
        # 凸包近似：外接旋转矩形面积比（用 bbox 近似 solid）
        h, w = ys.max()-ys.min()+1, xs.max()-xs.min()+1
        solid = area / (h * w + 1e-9)
        ghost = mean_int > 185.0                  # 亮心淡影 → 死亡候选
        out.append(CellObservation(frame=frame, label=int(lb), cy=float(cy), cx=float(cx),
                                   area=area, axis_major=float(axis_major),
                                   axis_minor=float(axis_minor), eccentricity=ecc,
                                   mean_int=mean_int, solid=float(solid),
                                   is_ghost_like=bool(ghost),
                                   bbox=(int(xs.min()), int(ys.min()), int(w), int(h))))
    return out


def math_sqrt(x: float) -> float:
    import math
    return math.sqrt(max(x, 0.0))


def _split_and_props(bw: np.ndarray, img: np.ndarray, frame: int,
                     pixels_per_um: float, min_area_um2: float = 3.0,
                     max_area_um2: float = 90.0) -> List[CellObservation]:
    """公共后处理：去边缘 + Voronoi 粘连分离 + 面积过滤。
    经典法与 U-Net 法共用，保证两路径可比。"""
    border = np.zeros_like(bw)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    bw = bw.copy()
    bw[ndi.binary_dilation(border, iterations=2) & bw] = False
    if not bw.any():
        return []
    dist = ndi.distance_transform_edt(bw)
    win = int(round(4.2 * pixels_per_um)) | 1
    seeds = (dist >= ndi.maximum_filter(dist, size=win)) & (dist > 1.17 * pixels_per_um)
    if int(seeds.sum()) >= 2:
        seed_lab, _ = ndi.label(seeds)
        _, inds = ndi.distance_transform_edt(~seeds, return_indices=True)
        lab = seed_lab[inds[0], inds[1]]
        lab[~bw] = 0
    else:
        lab, _ = ndi.label(bw)
    return _regionprops(bw, lab, img, frame,
                        min_area=min_area_um2 * pixels_per_um ** 2,
                        max_area=max_area_um2 * pixels_per_um ** 2)


def segment_frame_classical(img: np.ndarray, frame: int = 0,
                            min_area_um2: float = 3.0, max_area_um2: float = 90.0,
                            pixels_per_um: float = 1.2) -> List[CellObservation]:
    """小尺度 DoG → 自适应阈值 → 距离变换种子 Voronoi 分离粘连 → 连通域。
    设计目标：稠密视野（对照组 4h ~90 细胞/384²）计数不塌缩。"""
    g = img.astype(np.float32)
    s1 = max(0.75 * pixels_per_um, 0.8)
    s2 = max(2.33 * pixels_per_um, 2.6)
    dog = ndi.gaussian_filter(g, s1) - ndi.gaussian_filter(g, s2)
    dark = -dog                                   # 暗目标变亮
    pos = np.clip(dark[dark > 2], 0, 255).astype(np.uint8)
    thr = 0.45 * _otsu(pos) if pos.size > 100 else 6.0
    thr = max(float(thr), 2.5 * float(dark.std()), 3.0)
    bw = dark > thr
    bw = ndi.binary_opening(bw, structure=np.ones((2, 2)), iterations=1)
    bw = ndi.binary_closing(bw, structure=np.ones((2, 2)), iterations=1)
    bw = ndi.binary_fill_holes(bw)
    border = np.zeros_like(bw)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True

    obs = _split_and_props(bw, img, frame, pixels_per_um,
                           min_area_um2, max_area_um2)

    # ---- 第二通道：亮目标（死亡 ghost）检测 ----
    bright = dog  # 正 DoG：亮斑
    posb = np.clip(bright[bright > 4], 0, 255).astype(np.uint8)
    if posb.size > 50:
        thr_b = 0.45 * _otsu(posb)
        thr_b = max(float(thr_b), 2.5 * float(bright.std()), 6.0)
        bwb = bright > thr_b
        bwb = ndi.binary_opening(bwb, np.ones((2, 2)), 1)
        bwb = ndi.binary_fill_holes(bwb)
        bwb[ndi.binary_dilation(border, iterations=2) & bwb] = False
        if bwb.any():
            labb, _ = ndi.label(bwb)
            ghost_obs = _regionprops(bwb, labb, img, frame,
                                     min_area=2.5 * pixels_per_um ** 2,
                                     max_area=40.0 * pixels_per_um ** 2)
            for go in ghost_obs:
                # 活细胞在明场下呈"暗环 + 亮芯"：其亮芯与暗环质心可错开 5–7 px，
                # 用 ±4px 方框判重会漏过 70% 的活细胞，被重复记成"死亡对象"。
                # 改用"等效半径之和"的距离门，同时要求面积量级可比。
                r_go = math_sqrt(go.area / np.pi)
                dup = False
                for o in obs:
                    r_o = math_sqrt(o.area / np.pi)
                    if np.hypot(o.cy - go.cy, o.cx - go.cx) < 1.25 * (r_o + r_go):
                        dup = True
                        break
                if dup:
                    continue                      # 活细胞亮芯 → 不是独立对象
                go.is_ghost_like = True
                go.label += 10_000
                obs.append(go)
    return obs


# ---------------------------------------------------------------------------
# U-Net 路径（torch 可选）
# ---------------------------------------------------------------------------

def segment_frame_unet(img: np.ndarray, model, frame: int = 0,
                       pixels_per_um: float = 1.2, device: str = "cpu",
                       prob_thr: float = 0.5) -> List[CellObservation]:
    """U-Net 前景概率 + 与经典法相同的 Voronoi 后处理（两路径可比）。
    U-Net mask 常比经典法"胖"（含光晕），max_area 放宽到 120µm²。"""
    import torch
    x = torch.from_numpy(img.astype(np.float32) / 255.0)[None, None].to(device)
    with torch.no_grad():
        prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    bw = prob > prob_thr
    bw = ndi.binary_opening(bw, np.ones((2, 2)))
    bw = ndi.binary_fill_holes(bw)
    if not bw.any():
        return []
    return _split_and_props(bw, img, frame, pixels_per_um,
                            min_area_um2=3.0, max_area_um2=120.0)


def segment_stack(stack: np.ndarray, method: str = "classical",
                  pixels_per_um: float = 1.2, unet_model=None) -> List[List[CellObservation]]:
    """整个时序栈分割。method: classical | unet"""
    per_frame: List[List[CellObservation]] = []
    for t in range(stack.shape[0]):
        if method == "unet" and unet_model is not None:
            per_frame.append(segment_frame_unet(stack[t], unet_model, t, pixels_per_um))
        else:
            per_frame.append(segment_frame_classical(stack[t], t, pixels_per_um=pixels_per_um))
    return per_frame


# ---------------------------------------------------------------------------
# 分割 QC（视野质量、气泡/碎片、混合感染预警）
# ---------------------------------------------------------------------------

def segmentation_qc(per_frame: List[List[CellObservation]]) -> dict:
    # 细胞数只统计"非死亡"对象：ghost 是死亡残影/亮芯，混入会让计数虚高一倍以上
    counts = [sum(1 for o in f if not o.is_ghost_like) for f in per_frame]
    detect_total = [len(f) for f in per_frame]
    ghosts = [sum(1 for o in f if o.is_ghost_like) for f in per_frame]
    n0, nT = (counts[0] if counts else 0), (counts[-1] if counts else 0)
    qc = {
        "n_frame0": n0,
        "n_frameT": nT,
        "count_curve": counts,
        "detect_total_curve": detect_total,
        "ghost_curve": ghosts,
        "ghost_frac_last": (ghosts[-1] / max(nT + ghosts[-1], 1)),
        "seed_too_sparse": n0 < 5,
        "growth_failed": nT < n0 * 1.15,      # 对照孔也长不动 → 培养失败
        "excess_ghost": ((ghosts[-1] / max(nT + ghosts[-1], 1)) > 0.5),
        "pass": True,
        "flags": [],
    }
    for k in ("seed_too_sparse", "growth_failed", "excess_ghost"):
        if qc[k]:
            qc["pass"] = False
            qc["flags"].append(k)
    return qc
