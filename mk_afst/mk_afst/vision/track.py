# -*- coding: utf-8 -*-
"""
单细胞跨帧追踪（匈牙利匹配 + 门控）

输出 Track 列表：每条轨迹为同一细胞跨帧的观测序列，
并标记新芽（初始面积显著小于中位者，链接最近母轨迹）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .segment import CellObservation


@dataclass
class Track:
    tid: int
    obs: List[CellObservation] = field(default_factory=list)
    parent: Optional[int] = None      # 新芽的母轨迹 id
    is_new_bud: bool = False

    @property
    def first_frame(self) -> int:
        return self.obs[0].frame

    @property
    def last_frame(self) -> int:
        return self.obs[-1].frame

    @property
    def duration_frames(self) -> int:
        return len(self.obs)

    def area_series(self) -> np.ndarray:
        return np.array([o.area for o in self.obs])

    def centroid_start(self) -> Tuple[float, float]:
        return self.obs[0].cy, self.obs[0].cx


def track_cells(per_frame: List[List[CellObservation]],
                max_jump_px: float = None,
                pixels_per_um: float = 2.0,
                gap_tolerance: int = 2) -> List[Track]:
    """帧间匈牙利匹配（距离+面积相似度代价，gap_tolerance 帧休眠容忍：
    细胞被暂时合并进大 blob 后再拆分时，轨迹可接续而非断裂）。"""
    if max_jump_px is None:
        max_jump_px = max(12.0, 8.5 * pixels_per_um)
    tracks: List[Track] = []
    active: List[int] = []          # tracks 下标
    stale: List[int] = []           # 休眠轨迹（frames_since_seen ≤ gap_tolerance）
    next_tid = 1

    def _cost(a: CellObservation, b: CellObservation) -> float:
        d = np.hypot(a.cy - b.cy, a.cx - b.cx)
        if d > max_jump_px:
            return 1e6
        return d + 4.0 * abs(np.log(max(b.area, 1) / max(a.area, 1)))

    # 首帧
    for o in per_frame[0]:
        tr = Track(tid=next_tid); tr.obs.append(o)
        tracks.append(tr); active.append(len(tracks) - 1); next_tid += 1

    for t in range(1, len(per_frame)):
        obs_cur = per_frame[t]
        if not obs_cur:
            # 无检测：全部转入休眠
            for i in active:
                stale.append((i, t - tracks[i].last_frame))
            active = []
            continue

        # 候选：活跃轨迹最后观测 + 休眠轨迹最后观测
        cand_idx = list(active) + [i for i, _ in stale if t - tracks[i].last_frame <= gap_tolerance]
        if not cand_idx:
            cand_idx = []
        if cand_idx:
            D = np.full((len(cand_idx), len(obs_cur)), 1e6)
            for i, ti in enumerate(cand_idx):
                a = tracks[ti].obs[-1]
                for j, b in enumerate(obs_cur):
                    D[i, j] = _cost(a, b)
            ri, ci = linear_sum_assignment(D)
        else:
            ri = ci = []
        matched_cur, matched_tr = set(), set()
        for i, j in zip(ri, ci):
            if D[i, j] >= 1e6:
                continue
            tracks[cand_idx[i]].obs.append(obs_cur[j])
            matched_cur.add(j)
            matched_tr.add(cand_idx[i])

        # 更新 active / stale
        new_active: List[int] = []
        new_stale: List[int] = []
        for ti in cand_idx:
            if ti in matched_tr:
                new_active.append(ti)
            elif t - tracks[ti].last_frame <= gap_tolerance:
                new_stale.append(ti)
        for ti in active + [i for i, _ in stale]:
            if ti not in matched_tr and ti not in new_stale and ti not in new_active:
                if t - tracks[ti].last_frame <= gap_tolerance:
                    new_stale.append(ti)
        active, stale = new_active, [(i, t - tracks[i].last_frame) for i in new_stale]

        # 新出现 = 新芽或迁入
        for j, o in enumerate(obs_cur):
            if j in matched_cur:
                continue
            tr = Track(tid=next_tid); tr.obs.append(o)
            med = float(np.median([oo.area for oo in obs_cur]))
            if med > 0 and o.area < 0.75 * med:
                tr.is_new_bud = True
                best, bestd = None, 1e9
                for i in active:
                    c = tracks[i].obs[-1]
                    d = np.hypot(c.cy - o.cy, c.cx - o.cx)
                    if d < bestd:
                        best, bestd = i, d
                if best is not None and bestd < 12.5 * pixels_per_um:
                    tr.parent = tracks[best].tid
            tracks.append(tr); active.append(len(tracks) - 1); next_tid += 1

    return tracks


def tracking_qc(tracks: List[Track], n_frames: int) -> dict:
    """追踪质量：以'建群者轨迹连续性'为核心指标（新芽轨迹天然较短，不计入分母）"""
    if not tracks:
        return {"n_tracks": 0, "n_founders": 0, "short_track_frac": 1.0,
                "id_consistency": 0.0, "n_new_buds": 0}
    short = sum(1 for t in tracks if t.duration_frames < 2)
    founders = [t for t in tracks if not t.is_new_bud]
    span_ok = [t for t in founders if t.duration_frames >= max(3, int(0.8 * n_frames))]
    idc = len(span_ok) / max(len(founders), 1)
    return {
        "n_tracks": len(tracks),
        "n_founders": len(founders),
        "n_founders_stable": len(span_ok),
        "short_track_frac": short / len(tracks),
        "id_consistency": float(min(idc, 1.0)),
        "n_new_buds": sum(1 for t in tracks if t.is_new_bud),
    }
