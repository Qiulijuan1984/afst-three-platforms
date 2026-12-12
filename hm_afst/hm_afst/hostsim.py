# -*- coding: utf-8 -*-
"""
HM-AFST 宿主模拟引擎（Host-Mimetic Simulation Core）

三个宿主因素模型（对应升级方案模块 A/B/C）：

  A. 血清蛋白结合：游离药物分数 f_u → 表观活性浓度 = f_u × 总浓度
     （棘白菌素 f_u≈0.01 → 血清中 MIC 显著右移；氟康唑 f_u≈0.89 → 几乎不移，
       与 Odabasi 2007 / Földi 2012 的实验观察方向一致）
  B. 动态 PK 剖面：一房室模型多次给药 → c(t) 时变浓度替代恒定浓度假象
  C. PMN 免疫共培养：中性粒细胞吞噬杀伤（依赖 PMN:真菌 比、细胞存活窗、
     药物暴露的 β-葡聚糖暴露增强效应——棘白菌素亚抑菌浓度增强 PMN 识别）

群体级随机分支过程仿真（单细胞分辨率的图像读出由 mk_afst 视觉栈承担，
真实宿主模拟芯片的图像同样走 mk_afst 的 assay 接口，本平台负责暴露-响应建模）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# 药物与宿主参数库（文献标定，湿实验后更新）
# ---------------------------------------------------------------------------

DRUGS = ("fluconazole", "micafungin", "amphotericin_b")

DRUG_LABELS_ZH = {"fluconazole": "氟康唑", "micafungin": "米卡芬净",
                  "amphotericin_b": "两性霉素B"}

# 游离药物分数 f_u（血清条件下）
FREE_FRACTION = {
    "RPMI":       {"fluconazole": 1.0, "micafungin": 1.0, "amphotericin_b": 1.0},
    "serum50":    {"fluconazole": 0.95, "micafungin": 0.50, "amphotericin_b": 0.50},
    "serum100":   {"fluconazole": 0.89, "micafungin": 0.02, "amphotericin_b": 0.06},
}

# 真菌生长与药物响应（与 mk_afst 仿真器同参数系）
MU0_PER_H = 0.42           # 1/h（倍增约 100 min）
IMAX = 0.95
HILL = 1.5

# PK 参数（一房室，成人典型值；CL L/h，Vd L）
PK_PARAMS = {
    "fluconazole":   {"cl": 0.97, "vd": 49.0, "half_life_h": 35.0},
    "micafungin":    {"cl": 0.32, "vd": 20.0, "half_life_h": 14.0},
    "amphotericin_b": {"cl": 0.60, "vd": 60.0, "half_life_h": 24.0},
}


# ---------------------------------------------------------------------------
# 动态 PK 剖面引擎
# ---------------------------------------------------------------------------

@dataclass
class Regimen:
    drug: str
    dose_mg: float
    interval_h: float = 24.0
    n_doses: int = 2
    weight_kg: float = 70.0


def pk_conc_time_fn(reg: Regimen) -> Callable[[float], float]:
    """一房室多次静脉给药 → 总浓度 c(t) µg/mL（简化为瞬时分布）"""
    p = PK_PARAMS[reg.drug]
    ke = np.log(2) / p["half_life_h"]
    events = [k * reg.interval_h for k in range(reg.n_doses)]

    def c_of_t(t_h: float) -> float:
        c = 0.0
        for t0 in events:
            if t_h >= t0:
                c += (reg.dose_mg / p["vd"]) * np.exp(-ke * (t_h - t0))
        return c
    return c_of_t


def pk_auc(reg: Regimen, t_end: float) -> float:
    """0~t_end 总 AUC（mg·h/L）数值积分"""
    c = pk_conc_time_fn(reg)
    ts = np.linspace(0, t_end, 600)
    return float(np.trapezoid([c(t) for t in ts], ts))


# ---------------------------------------------------------------------------
# 宿主模拟微室仿真（群体级随机分支过程）
# ---------------------------------------------------------------------------

@dataclass
class HostCondition:
    """一个微室的暴露条件"""
    matrix: str = "RPMI"                 # RPMI | serum50 | serum100
    conc_fn: Optional[Callable[[float], float]] = None   # 总浓度 c(t)，None=无药
    pmn_ratio: float = 0.0               # PMN:真菌 起始比，0=无免疫
    pmn_window_h: float = 6.0            # PMN 存活窗


@dataclass
class ChamberRunResult:
    condition: HostCondition
    counts: np.ndarray                   # 各时点活菌数
    killed_by_drug: np.ndarray
    killed_by_pmn: np.ndarray
    pmn_alive: np.ndarray


def hill_effect(c_free: float, mic: float) -> float:
    if c_free <= 0:
        return 0.0
    return (c_free ** HILL) / (c_free ** HILL + mic ** HILL)


def run_host_chamber(mic_truth: float, drug: str, cond: HostCondition,
                     n0: int = 24, duration_h: float = 4.0, dt_min: float = 15.0,
                     rng: Optional[np.random.Generator] = None,
                     fungicidal: bool = False) -> ChamberRunResult:
    """
    单微室宿主模拟。
    mic_truth: 表型 MIC（RPMI、总浓度标度）
    杀伤来源：药物（抑菌→生长抑制；杀菌→死亡）+ PMN 吞噬（+药物增强）
    """
    rng = rng or np.random.default_rng()
    dt = dt_min / 60.0
    n_steps = int(round(duration_h / dt))
    fu = FREE_FRACTION.get(cond.matrix, FREE_FRACTION["RPMI"])[drug]

    cells = float(n0)
    pmn = float(n0 * cond.pmn_ratio)
    counts, kdrug, kpmn, pmn_curve = [], [], [], []
    for k in range(n_steps + 1):
        counts.append(cells)
        kdrug.append(0.0)
        kpmn.append(0.0)
        pmn_curve.append(pmn)
        if k == n_steps:
            break
        t_h = k * dt
        c_total = cond.conc_fn(t_h) if cond.conc_fn else 0.0
        c_free = fu * c_total
        eff = hill_effect(c_free, mic_truth)

        # --- PMN 吞噬（存活窗内；棘白菌素亚抑菌暴露增强 β-葡聚糖识别） ---
        pmn_frac = pmn / max(cells, 1.0)
        pmn_viability = float(np.clip(1.0 - t_h / max(cond.pmn_window_h, 1e-6), 0.0, 1.0))
        beta_unmask = 1.0 + (0.8 * eff if drug == "micafungin" else 0.0)
        k_pmn = 0.55 * beta_unmask * (pmn_frac / (1.0 + pmn_frac)) * pmn_viability  # /h

        # --- 药物效应 ---
        if fungicidal and eff >= 0.5:
            p_die_drug = (0.45 * eff) * dt               # 两性霉素B：杀菌
        else:
            p_die_drug = 0.0
        growth_multiplier = 1.0 - IMAX * eff             # 抑菌类：抑制增殖
        mu = MU0_PER_H * max(growth_multiplier, 0.02)

        # --- 分支过程 ---
        p_div = 1.0 - np.exp(-mu * dt)
        p_pmn = 1.0 - np.exp(-k_pmn * dt)
        n = int(round(cells))
        div = rng.binomial(n, min(p_div, 1.0))
        d_pmn = rng.binomial(max(n - 0, 0), min(p_pmn, 1.0))
        d_drug = rng.binomial(max(n - d_pmn, 0), min(p_die_drug, 1.0))
        cells = max(n + div - d_pmn - d_drug, 0.0)
        kdrug[-1] = d_drug
        kpmn[-1] = d_pmn
        # PMN 自然衰减
        pmn *= float(np.exp(-0.15 * dt)) if pmn_viability <= 0 else 1.0

    return ChamberRunResult(condition=cond, counts=np.array(counts),
                            killed_by_drug=np.array(kdrug),
                            killed_by_pmn=np.array(kpmn),
                            pmn_alive=np.array(pmn_curve))


# ---------------------------------------------------------------------------
# 模块 A：血清基质双 MIC
# ---------------------------------------------------------------------------

def serum_mic_panel(drug: str, mic_truth: float, ladder: List[float],
                    duration_h: float = 4.0, seed: int = 0,
                    n0: int = 24) -> Dict[str, Optional[float]]:
    """RPMI / 50%血清 / 100%血清 三条件下的 MIC（≥50% 抑制最低浓度）"""
    rng = np.random.default_rng(seed)
    fungicidal = (drug == "amphotericin_b")
    out = {}
    for matrix in ("RPMI", "serum50", "serum100"):
        ctrl = run_host_chamber(mic_truth, drug,
                                HostCondition(matrix=matrix, conc_fn=None),
                                n0=n0, duration_h=duration_h, rng=rng,
                                fungicidal=fungicidal)
        g_ctrl = ctrl.counts[-1] / max(ctrl.counts[0], 1)
        mic = None
        for c in ladder:
            fn = (lambda t, c=c: c)
            r = run_host_chamber(mic_truth, drug,
                                 HostCondition(matrix=matrix, conc_fn=fn),
                                 n0=n0, duration_h=duration_h, rng=rng,
                                 fungicidal=fungicidal)
            g = r.counts[-1] / max(r.counts[0], 1)
            inhib = 1.0 - (g / max(g_ctrl, 1e-6))
            if inhib >= 0.5:
                mic = float(c)
                break
        out[matrix] = mic
    return out


# ---------------------------------------------------------------------------
# 模块 C：免疫协同（Bliss 独立性）
# ---------------------------------------------------------------------------

def immune_synergy_panel(drug: str, mic_truth: float, conc: float,
                         duration_h: float = 6.0, pmn_ratio: float = 5.0,
                         seed: int = 0) -> Dict[str, float]:
    """2×2 析因：{无药, 亚抑菌药} × {无PMN, PMN} → Bliss 协同指数"""
    rng = np.random.default_rng(seed)
    fungicidal = (drug == "amphotericin_b")
    burdens = {}
    for with_drug in (False, True):
        for with_pmn in (False, True):
            cond = HostCondition(
                matrix="serum100",
                conc_fn=(lambda t: conc) if with_drug else None,
                pmn_ratio=pmn_ratio if with_pmn else 0.0)
            r = run_host_chamber(mic_truth, drug, cond, duration_h=duration_h,
                                 rng=rng, fungicidal=fungicidal)
            burdens[f"drug={with_drug},pmn={with_pmn}"] = float(
                np.log10(max(r.counts[-1], 1) / max(r.counts[0], 1)))
    b00 = burdens["drug=False,pmn=False"]        # 基线生长
    b10 = burdens["drug=True,pmn=False"]         # 药物单独
    b01 = burdens["drug=False,pmn=True"]         # PMN单独
    b11 = burdens["drug=True,pmn=True"]          # 联合
    # Bliss：期望联合效应（相对基线的 log 下降）= 单药下降之和
    exp_combined = b00 + (b10 - b00) + (b01 - b00)
    observed = b11
    synergy = float(np.clip((exp_combined - observed) / 1.0, -5, 5))
    return {"burdens": burdens, "bliss_synergy": synergy,
            "interpretation": ("协同(>0.3)" if synergy > 0.3 else
                               ("拮抗(<-0.3)" if synergy < -0.3 else "相加"))}
