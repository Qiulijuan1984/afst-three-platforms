# -*- coding: utf-8 -*-
"""
HM-AFST 分析层：宿主模拟药敏判读

  A. 双 MIC + 血清偏移指数（Serum Shift Index, SSI = 血清MIC / RPMI-MIC）
  B. 动态 PK 时杀曲线 + fAUC/MIC 对接（PK-PD 响应谱）
  C. Bliss 免疫协同指数
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .hostsim import (DRUGS, DRUG_LABELS_ZH, FREE_FRACTION, HostCondition,
                      Regimen, immune_synergy_panel, pk_auc, pk_conc_time_fn,
                      run_host_chamber, serum_mic_panel)

LADDERS = {
    "fluconazole":   [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128],
    "micafungin":    [0.008, 0.015, 0.03, 0.06, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16],
    "amphotericin_b": [0.03, 0.06, 0.125, 0.25, 0.5, 1, 2, 4, 8],
}


@dataclass
class HostPanelResult:
    sample_id: str
    species: str
    mechanism: str
    truth_mic: Dict[str, float]
    # 模块 A
    serum: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)
    shift_index: Dict[str, Optional[float]] = field(default_factory=dict)
    risk_flags: List[str] = field(default_factory=list)
    # 模块 B
    pk: Dict[str, dict] = field(default_factory=dict)
    # 模块 C
    immune: Dict[str, dict] = field(default_factory=dict)
    ea_check: Dict[str, bool] = field(default_factory=dict)


def serum_shift_analysis(truth_mic: Dict[str, float], seed: int = 0) -> (dict, dict, list):
    """模块 A：三药 × 三基质 MIC 面板 + 偏移指数 + 风险标记"""
    serum, ssi, flags = {}, {}, []
    for drug in DRUGS:
        panel = serum_mic_panel(drug, truth_mic[drug], LADDERS[drug], seed=seed + 1)
        serum[drug] = panel
        rpmi_mic = panel.get("RPMI")
        s100 = panel.get("serum100")
        if rpmi_mic and s100:
            ssi[drug] = s100 / rpmi_mic
            if ssi[drug] >= 8:
                flags.append(f"{DRUG_LABELS_ZH[drug]}：血清 MIC 偏移 {ssi[drug]:.0f} 倍 "
                             f"（RPMI {rpmi_mic:g} → 血清 {s100:g}），"
                             f"体外敏感但体内暴露不足风险高，建议按游离分数校正剂量/换药")
        elif s100 and not rpmi_mic:
            flags.append(f"{DRUG_LABELS_ZH[drug]}：RPMI 全程敏感但血清中出现耐药，"
                         f"建议结合 PK 模块复核")
        else:
            ssi[drug] = None
    return serum, ssi, flags


def pk_dynamic_analysis(truth_mic: Dict[str, float], regimens: Dict[str, Regimen],
                        duration_h: float = 48.0, seed: int = 0) -> Dict[str, dict]:
    """模块 B：动态 PK 剖面下的时杀曲线与 24/48h 净效应"""
    out = {}
    rng = np.random.default_rng(seed)
    t_grid = np.arange(0, duration_h + 1e-9, 0.5)
    for drug, reg in regimens.items():
        c_fn = pk_conc_time_fn(reg)
        fungicidal = (drug == "amphotericin_b")
        cond = HostCondition(matrix="serum100", conc_fn=c_fn)
        r = run_host_chamber(truth_mic[drug], drug, cond,
                             duration_h=duration_h, dt_min=30.0, rng=rng,
                             fungicidal=fungicidal)
        ctrl = run_host_chamber(truth_mic[drug], drug,
                                HostCondition(matrix="serum100", conc_fn=None),
                                duration_h=duration_h, dt_min=30.0, rng=rng,
                                fungicidal=fungicidal)
        n0 = r.counts[0]
        log_kill_24 = float(np.log10(max(r.counts[int(24/0.5)], 1) / n0))
        log_kill_48 = float(np.log10(max(r.counts[-1], 1) / n0))
        auc = pk_auc(reg, duration_h)
        fu = FREE_FRACTION["serum100"][drug]
        fauc_mic = (auc * fu) / truth_mic[drug]
        out[drug] = {
            "regimen": f"{reg.dose_mg:g} mg q{reg.interval_h:g}h × {reg.n_doses}",
            "conc_curve": [float(c_fn(t)) for t in t_grid],
            "t_grid": t_grid.tolist(),
            "kill_curve": r.counts.tolist(),
            "control_curve": ctrl.counts.tolist(),
            "log_change_24h": log_kill_24,
            "log_change_48h": log_kill_48,
            "auc_total": round(auc, 1),
            "fAUC_MIC": round(fauc_mic, 1),
            "verdict": ("净杀菌(≥-1 log)" if log_kill_48 <= -1 else
                        ("净抑制(±1 log)" if log_kill_48 < 1 else "净生长(失败风险)")),
        }
    return out


def immune_analysis(truth_mic: Dict[str, float], seed: int = 0) -> Dict[str, dict]:
    """模块 C：亚抑菌暴露下的免疫协同面板"""
    out = {}
    for drug in DRUGS:
        conc = truth_mic[drug] / 2.0        # 亚抑菌浓度（0.5×MIC）
        out[drug] = immune_synergy_panel(drug, truth_mic[drug], conc,
                                         duration_h=6.0, seed=seed + 1)
    return out


def run_full_panel(sample_id: str, species: str, mechanism: str,
                   truth_mic: Dict[str, float], weight_kg: float = 70.0,
                   seed: int = 0) -> HostPanelResult:
    from mk_afst.sim.cell_sim import MECHANISM_MIC
    truth = truth_mic or MECHANISM_MIC.get(mechanism, MECHANISM_MIC["WT"])
    serum, ssi, flags = serum_shift_analysis(truth, seed=seed)
    regimens = {
        "fluconazole": Regimen("fluconazole", 800 if truth["fluconazole"] >= 16 else 400,
                               interval_h=24, n_doses=2, weight_kg=weight_kg),
        "micafungin": Regimen("micafungin", 100, interval_h=24, n_doses=2,
                              weight_kg=weight_kg),
        "amphotericin_b": Regimen("amphotericin_b", 3.0 * weight_kg, interval_h=24,
                                  n_doses=2, weight_kg=weight_kg),
    }
    pk = pk_dynamic_analysis(truth, regimens, seed=seed)
    immune = immune_analysis(truth, seed=seed)
    return HostPanelResult(sample_id=sample_id, species=species, mechanism=mechanism,
                           truth_mic=truth, serum=serum, shift_index=ssi,
                           risk_flags=flags, pk=pk, immune=immune)
