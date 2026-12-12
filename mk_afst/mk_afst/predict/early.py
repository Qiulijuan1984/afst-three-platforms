# -*- coding: utf-8 -*-
"""
早期轨迹外推（Early Extrapolation）

用前 2 h（8 帧）生长曲线拟合指数模型，外推 4 h 终点 → 提前判读 MIC。
输出：early MIC、与全时长 MIC 的一致性标记（仿真模式可评估）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from ..features.morphodynamics import ChamberFeatures, fit_mu


@dataclass
class EarlyResult:
    early_frames: int
    mic_early: Dict[str, Optional[float]]


def early_mic(control: ChamberFeatures,
              drug_feats_by_drug: Dict[str, List[ChamberFeatures]],
              early_h: float = 2.0) -> EarlyResult:
    """early_h 小时内的数据外推全程抑制率 → 早期 MIC"""
    # 对照孔外推生长比
    cc = control.count_curve
    interval = control.interval_min
    n_early = max(int(round(early_h * 60.0 / interval)) + 1, 4)
    n_early = min(n_early, len(cc))
    mu_c = fit_mu(cc[:n_early], interval, frames=np.arange(n_early))
    T_total = (len(cc) - 1) * interval / 60.0
    t_e = (n_early - 1) * interval / 60.0
    g_ctrl = float(np.exp(mu_c * (T_total - 0))) / max(np.exp(mu_c * 0), 1e-9)
    g_ctrl = float(np.exp(mu_c * T_total))

    out: Dict[str, Optional[float]] = {}
    for drug, feats in drug_feats_by_drug.items():
        mic_e = None
        for cf in sorted(feats, key=lambda c: c.conc):
            if cf.conc <= 0:
                continue
            c2 = cf.count_curve[:n_early]
            mu_d = fit_mu(c2, interval, frames=np.arange(len(c2)))
            g_d = float(np.exp(mu_d * T_total))
            inhib = 1.0 - g_d / max(g_ctrl, 1e-3)
            if inhib >= 0.5:
                mic_e = float(cf.conc)
                break
        out[drug] = mic_e
    return EarlyResult(early_frames=n_early, mic_early=out)


def early_vs_full_agreement(early: EarlyResult,
                            mic_reported: Dict[str, Optional[float]]) -> dict:
    agree = {}
    for drug, m_full in mic_reported.items():
        m_e = early.mic_early.get(drug)
        if m_e is None or m_full is None:
            agree[drug] = None
        else:
            agree[drug] = bool(abs(np.log2(m_e) - np.log2(m_full)) <= 1.01)
    return agree
