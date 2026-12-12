# -*- coding: utf-8 -*-
"""
MIC 判定：双通道互校

  1) 规则法：CLSI 肉汤微稀释视觉读法的数字化 —— 抑制率 ≥50% 的最低浓度
  2) 拟合法：抑制率~log2(浓度) 的 4 参数 Hill 回归，IC50 连续估计
两法一致 → 高置信；相差 ≥2 个稀释度 → 触发复核。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from scipy.optimize import curve_fit

from ..features.morphodynamics import ChamberFeatures

# 野生型参考 MIC 中位数（归一化用，也用于浓度阶梯覆盖判断）
WT_MEDIAN_MIC = {"fluconazole": 0.5, "micafungin": 0.03, "amphotericin_b": 0.5}
# 慢生长菌株基线（隐球菌：唑类基线高、对棘白菌素天然不敏感）
WT_MEDIAN_MIC_SLOW = {"fluconazole": 4.0, "micafungin": 8.0, "amphotericin_b": 0.5}


@dataclass
class MICResult:
    drug: str
    mic_rule: Optional[float]      # 规则法 MIC（None=高于阶梯上限 no growth inhibition）
    mic_fit: Optional[float]       # 拟合法 IC50（连续值）
    mic_report: Optional[float]    # 报告值（规则法为准，None=高于上限）
    ladders: List[float]
    inhibitions: List[float]
    concordant: bool               # 两法 ±1.5 dilution
    review_flag: bool
    bound: Optional[str] = None    # None=检出数值；"high"=仅能报">上限"（删失）

    @property
    def is_callable(self) -> bool:
        """是否为"可判读"（有数值）的结果——EA 分母应按此拆分"""
        return self.mic_report is not None

    @property
    def report_text(self) -> str:
        if self.mic_report is not None:
            return f"{self.mic_report:g}"
        top = max(self.ladders) if self.ladders else float("nan")
        return f">{top:g}"

    @property
    def mic_combined(self) -> Optional[float]:
        """规则与拟合的几何均值（机制签名的降噪输入）"""
        if self.mic_rule and self.mic_fit:
            return float(np.sqrt(self.mic_rule * self.mic_fit))
        return self.mic_rule or self.mic_fit


def _hill(x: np.ndarray, top: float, ic50: float, hill: float, bottom: float):
    return bottom + (top - bottom) / (1.0 + (x / max(ic50, 1e-9)) ** hill)


def fit_ic50(concs: np.ndarray, inhibs: np.ndarray) -> Optional[float]:
    """非参数 IC50：抑制率首次跨过 0.5 的浓度（log2 线性插值）。
    无需优化器（curve_fit 在该参数化下易陷入退化解）；不跨越或越界返回 None。"""
    if len(concs) < 4:
        return None
    x = np.asarray(concs, float)
    y = np.clip(np.asarray(inhibs, float), -0.2, 1.0)
    order = np.argsort(x)
    x, y = x[order], y[order]
    if y[0] >= 0.5:
        return None                      # 最低浓度已 ≥50% 抑制 → IC50 低于测试范围
    if y.max() < 0.5:
        return None                      # 未跨 50% → IC50 高于测试范围
    lx = np.log2(x)
    for k in range(1, len(y)):
        if y[k] >= 0.5 > y[k - 1]:
            t = (0.5 - y[k - 1]) / (y[k] - y[k - 1])
            ic50 = float(2.0 ** (lx[k - 1] + t * (lx[k] - lx[k - 1])))
            if x.min() / 8.0 < ic50 < x.max() * 8.0:
                return ic50
            return None
    return None


def call_mic(drug: str, drug_feats: List[ChamberFeatures]) -> MICResult:
    """drug_feats 按浓度降序/升序均可；自动按浓度排序"""
    fs = [cf for cf in drug_feats if cf.conc > 0]
    fs.sort(key=lambda c: c.conc)
    ladder = [cf.conc for cf in fs]
    inh = [float(cf.raw.get("inhibition", 0.0)) for cf in fs]

    # --- 噪声抑制：抑制率沿浓度阶梯 3 点滑动平均（端点保留） ---
    if len(inh) >= 3:
        sm = inh[:]
        sm[0] = (inh[0] + inh[1]) / 2.0
        sm[-1] = (inh[-2] + inh[-1]) / 2.0
        for k in range(1, len(inh) - 1):
            sm[k] = (inh[k - 1] + inh[k] + inh[k + 1]) / 3.0
        inh = sm

    # --- 规则法：≥50% 抑制的最低浓度 ---
    mic_rule = None
    for c, i in zip(ladder, inh):
        if i >= 0.5:
            mic_rule = float(c)
            break
    if mic_rule is None:
        # 全程 <50% 抑制 → MIC 高于最高浓度，报告 > max
        mic_rule = None

    # --- 拟合法（辅助通道：连续 IC50 估计） ---
    ic50 = fit_ic50(np.array(ladder), np.array(inh))
    mic_fit = float(ic50) if ic50 else None

    # --- 报告值：CLSI 规则法为准；无浓度达 50% 抑制 → 报告 "> 最高浓度" ---
    mic_report = mic_rule
    concordant = True
    if mic_rule is not None and mic_fit is not None:
        d = abs(np.log2(mic_rule) - np.log2(mic_fit))
        concordant = d <= 1.51      # 规则与拟合在 1.5 个稀释度内视为一致
    review = (mic_rule is None and mic_fit is not None) or \
             (mic_rule is not None and mic_fit is not None and not concordant)

    return MICResult(drug=drug, mic_rule=mic_rule, mic_fit=mic_fit,
                     mic_report=mic_report, ladders=ladder,
                     inhibitions=inh, concordant=concordant,
                     review_flag=review,
                     bound=None if mic_report is not None else "high")


def evaluate_against_truth(mic: MICResult, truth: float) -> dict:
    """仿真模式评估

    分两类分别记账，避免把"测不出"与"判错"混进同一分母：
      - callable=True   ：有数值 MIC，计算 EA（±1 dilution）/CA/偏差
      - callable=False  ：只能报 ">上限"（删失），只核对"是否确实超量程"
    """
    lo = min(mic.ladders) if mic.ladders else 0.0
    hi = max(mic.ladders) if mic.ladders else 0.0

    if mic.mic_report is None:
        # 删失：真值确实 ≥ 阶梯上限（含恰在上限，CLSI 视 ">X" 与 X 为 1 个稀释度内）→ 判读正确
        consistent = bool(truth >= hi)
        return {"ea": consistent, "ca": False,
                "category": "censored_high" if consistent else "censored_miss",
                "callable": False, "censored": True,
                "log2_dev": None,
                "note": f"仅报 >{hi:g}；真值 {truth:g}"}

    d = np.log2(mic.mic_report) - np.log2(truth)
    # 分类一致：S/R 类别（以 WT 中位×8 为耐药界，仅仿真评估用）
    cat_est = "R" if mic.mic_report >= WT_MEDIAN_MIC[mic.drug] * 8 else "S"
    cat_true = "R" if truth >= WT_MEDIAN_MIC[mic.drug] * 8 else "S"
    return {"ea": bool(abs(d) <= 1.01), "ca": bool(abs(d) < 0.01),
            "category_agree": cat_est == cat_true,
            "callable": True, "censored": False,
            "log2_dev": float(d)}
