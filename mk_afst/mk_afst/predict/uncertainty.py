# -*- coding: utf-8 -*-
"""
不确定性量化：Bootstrap 细胞轨迹重采样 → 抑制率分布 → MIC 区间 + 复核触发

方法：对单细胞轨迹生长斜率做有放回重采样；每次重采样都用整组轨迹的
平均生长比重构一次群体生长，再重算抑制率。最后以抑制率的 95% 百分位区间
判断 50% 阈值是否骑跨，并据此展开 MIC 的稀释度区间。

注意：不能把每次重采样先压成斜率中位数——中位数的 bootstrap 分布会随
轨迹数增加而塌缩，得到的是"中位数有多稳"，不是"群体生长有多分散"。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from ..features.morphodynamics import ChamberFeatures
from ..vision.track import Track


@dataclass
class UQResult:
    per_drug: Dict[str, dict]     # {drug: {mic_lo, mic_hi, confidence, review}}


def bootstrap_inhibition(per_frame_obs: List[List], tracks: List[Track],
                         control_counts: np.ndarray, n_boot: int = 60,
                         seed: int = 3) -> np.ndarray:
    """对单室抑制率做 bootstrap：重采样轨迹斜率 → 重构群体生长 → 抑制率分布。

    每次抽样的 **每一条轨迹** 都贡献一个生长因子，群体生长取这些生长因子的
    算术平均。这样不同抽样组合会产生不同的群体生长，保留抽样分布宽度；
    若改为对斜率取中位数再 exp，会把分布压缩到近似零宽（本轮修复的缺陷）。
    """
    rng = np.random.default_rng(seed)
    slopes = []
    for tr in tracks:
        if tr.duration_frames < 3:
            continue
        a = np.log(np.clip(tr.area_series(), 1, None))
        t = np.array([o.frame for o in tr.obs], dtype=float)
        A = np.vstack([t, np.ones_like(t)]).T
        slope, _ = np.linalg.lstsq(A, a, rcond=None)[0]
        slopes.append(slope)
    if not slopes:
        return np.array([])  # 无有效轨迹 = 数据不足，不能伪造抑制率 0
    slopes = np.array(sloles_safe(slopes))
    if not len(slopes):
        return np.array([])
    g_ctrl = np.exp(np.log(max(control_counts[-1], 1)) - np.log(max(control_counts[0], 1)))
    span = max(len(per_frame_obs) - 1, 1)
    boots = []
    for _ in range(n_boot):
        samp = rng.choice(slopes, size=len(slopes), replace=True)
        # 逐轨迹重构生长，再汇总为群体生长；clip 防止极端斜率数值溢出
        growth = np.exp(np.clip(samp * span, -20.0, 20.0))
        g_drug = float(np.clip(float(np.mean(growth)), 0.2, 50.0))
        inhib = 1.0 - (g_drug / max(g_ctrl, 1e-3))
        boots.append(np.clip(inhib, -0.2, 1.0))
    return np.array(boots)


def sloles_safe(x):
    return [s for s in x if np.isfinite(s)]


def uq_mic(drug_feats_by_drug: Dict[str, List[ChamberFeatures]],
           tracks_by_chamber: Dict[str, List[Track]],
           obs_by_chamber: Dict[str, List[List]],
           control: ChamberFeatures,
           mic_reported: Dict[str, float],
           n_boot: int = 60) -> UQResult:
    """MIC 相邻浓度的抑制率 95% CI 是否骑跨 50%，并展开 MIC 区间。

    - 区间端点 = 报告 MIC 与所有"阈值骑跨"浓度的最小/最大值；
    - 用 2.5%/97.5% 百分位而非 min/max，避免单次极端抽样决定复核；
    - 报告值本身为删失（None）时不伪造数值区间，标为 censored。
    """
    out: Dict[str, dict] = {}
    ctrl_counts = control.count_curve
    for drug, feats in drug_feats_by_drug.items():
        mic = mic_reported.get(drug)
        if mic is None:
            out[drug] = {"mic_lo": None, "mic_hi": None,
                         "confidence": "censored", "review": False,
                         "n_boot": int(n_boot), "uncertain_concs": [],
                         "inhibition_ci": {}, "interval_status": "censored",
                         "degenerate_concs": [], "data_warnings": []}
            continue

        lo = hi = float(mic)
        review = False
        uncertain_concs: List[float] = []
        ci_record: Dict[str, List[float]] = {}
        degenerate_concs: List[float] = []
        data_warnings: List[str] = []
        # MIC 判定的不确定性只会出现在其相邻浓度；±1 稀释度覆盖判定边界两侧
        near = [cf for cf in feats if cf.conc > 0 and
                abs(np.log2(cf.conc) - np.log2(mic)) <= 1.01]
        for cf in near:
            trs = tracks_by_chamber.get(cf.chamber_id, [])
            obs = obs_by_chamber.get(cf.chamber_id, [])
            boots = bootstrap_inhibition(obs, trs, ctrl_counts, n_boot=n_boot)
            boots = boots[np.isfinite(boots)]
            if not len(boots):
                data_warnings.append(f"{cf.conc:g}:no_valid_tracks")
                review = True
                continue
            ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
            ci_record[f"{cf.conc:g}"] = [float(ci_lo), float(ci_hi)]
            if abs(float(ci_hi) - float(ci_lo)) <= 1e-12:
                degenerate_concs.append(float(cf.conc))
            if ci_lo < 0.5 <= ci_hi:
                review = True
                uncertain_concs.append(float(cf.conc))
        for c in uncertain_concs:
            lo = min(lo, c)
            hi = max(hi, c)
        if not ci_record:
            review = True
            data_warnings.append("no_bootstrap_ci")
        if lo != hi:
            interval_status = "expanded_to_crossing_concentrations"
        elif not ci_record:
            interval_status = "insufficient_track_data"
        elif uncertain_concs:
            interval_status = "mic_only_threshold_crossing"
        else:
            interval_status = "no_adjacent_threshold_crossing"
        conf = "review" if review else "high"
        out[drug] = {"mic_lo": float(lo), "mic_hi": float(hi),
                     "confidence": conf, "review": review,
                     "n_boot": int(n_boot), "uncertain_concs": uncertain_concs,
                     "inhibition_ci": ci_record, "interval_status": interval_status,
                     "degenerate_concs": degenerate_concs, "data_warnings": data_warnings}
    return UQResult(per_drug=out)
