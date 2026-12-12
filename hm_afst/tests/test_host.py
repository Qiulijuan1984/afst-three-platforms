# -*- coding: utf-8 -*-
"""HM-AFST 单元测试：运行 cd hm_afst && python -X utf8 -m pytest tests/ -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MK = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "mk_afst")
if MK not in sys.path:
    sys.path.insert(0, MK)

from hm_afst.hostsim import (HostCondition, Regimen, FREE_FRACTION,
                             hill_effect, immune_synergy_panel, pk_auc,
                             pk_conc_time_fn, run_host_chamber, serum_mic_panel)
from hm_afst.analyze import (immune_analysis, pk_dynamic_analysis,
                             run_full_panel, serum_shift_analysis)
from hm_afst.report import render_markdown, save_report


def test_control_grows():
    r = run_host_chamber(0.5, "fluconazole", HostCondition(matrix="RPMI"),
                         rng=np.random.default_rng(11))
    assert r.counts[-1] > r.counts[0] * 2, "RPMI 对照应显著生长"


def test_drug_inhibits_in_rpmi():
    r = run_host_chamber(0.5, "fluconazole",
                         HostCondition(matrix="RPMI", conc_fn=lambda t: 4.0),
                         rng=np.random.default_rng(12))
    assert r.counts[-1] <= r.counts[0] * 2, "8×MIC 应显著抑制"


def test_ampho_kills():
    r = run_host_chamber(0.5, "amphotericin_b",
                         HostCondition(matrix="RPMI", conc_fn=lambda t: 4.0),
                         fungicidal=True, rng=np.random.default_rng(13))
    assert r.counts[-1] <= r.counts[0] * 0.5, "两性霉素高浓度应净杀"


def test_serum_shift_direction():
    """文献一致性：米卡芬净血清 MIC 显著右移；氟康唑基本不动"""
    panel_mica = serum_mic_panel("micafungin", 0.06,
                                 [0.008, 0.015, 0.03, 0.06, 0.125, 0.25, 0.5, 1, 2, 4],
                                 seed=1)
    panel_flu = serum_mic_panel("fluconazole", 0.5,
                                [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128], seed=1)
    assert panel_mica["serum100"] >= 8 * 0.06, "米卡芬净血清 MIC 应 ≥8× RPMI 量级"
    assert panel_flu["serum100"] in (None, 0.25, 0.5, 1.0), "氟康唑血清 MIC 不应显著右移"


def test_pk_engine():
    reg = Regimen("micafungin", 100, interval_h=24, n_doses=2)
    c = pk_conc_time_fn(reg)
    cmax = c(0.0)
    assert 3 < cmax < 8, f"米卡芬净 100mg Cmax 应约 5 mg/L，得 {cmax:.1f}"
    assert c(23.9) < c(0.5), "同一给药间期内浓度应持续下降"
    assert c(24.1) > c(23.9), "第二次给药处浓度应跳升"
    auc = pk_auc(reg, 48)
    assert auc > 50, "48h AUC 应显著大于 0"


def test_pk_dynamic_endpoints():
    truth = {"fluconazole": 0.5, "micafungin": 0.06, "amphotericin_b": 0.5}
    pk = pk_dynamic_analysis(
        truth, {"micafungin": Regimen("micafungin", 100)}, duration_h=24)
    k = pk["micafungin"]
    assert "log_change_24h" in k and "fAUC_MIC" in k and "verdict" in k
    # 血清 f_u=0.02 → 标准剂量游离暴露低 → 24h 大概率净生长（体外-体内不一致演示）
    assert k["log_change_24h"] > -1, "低游离暴露下不应出现深度净杀"


def test_immune_module_runs():
    out = immune_synergy_panel("micafungin", 0.06, 0.03, duration_h=6, seed=3)
    assert "bliss_synergy" in out and "interpretation" in out
    assert -5 <= out["bliss_synergy"] <= 5


def test_pmn_reduces_burden():
    r0 = run_host_chamber(0.06, "micafungin", HostCondition(matrix="RPMI"),
                          duration_h=6, rng=np.random.default_rng(5))
    r5 = run_host_chamber(0.06, "micafungin",
                          HostCondition(matrix="RPMI", pmn_ratio=5.0),
                          duration_h=6, rng=np.random.default_rng(5))
    assert r5.counts[-1] < r0.counts[-1], "PMN 共培养应降低真菌负荷"


def test_full_panel_and_report(tmp_path):
    truth = {"fluconazole": 0.5, "micafungin": 0.06, "amphotericin_b": 0.5}
    r = run_full_panel("TEST-HM", "C_albicans", "WT", truth, seed=1)
    md = save_report(r, str(tmp_path))
    assert os.path.exists(md)
    content = open(md, encoding="utf-8").read()
    assert "血清偏移" in content and "Bliss" in content and "fAUC/MIC" in content
    assert r.shift_index["micafungin"] >= 8 or r.shift_index["micafungin"] is None
