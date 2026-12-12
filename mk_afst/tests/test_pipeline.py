# -*- coding: utf-8 -*-
"""MK-AFST v0 单元测试（快速模式：小芯片、少量机制）

运行：cd mk_afst && python -X utf8 -m pytest tests/ -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mk_afst.sim.cell_sim import ChamberSimulator, Strain
from mk_afst.sim.chip import ChipLayout
from mk_afst.sim.imager import render_chamber_stack
from mk_afst.vision.segment import segment_frame_classical, segmentation_qc
from mk_afst.vision.track import track_cells, tracking_qc
from mk_afst.features.morphodynamics import chamber_features, inhibition_curve
from mk_afst.predict.mic import call_mic, fit_ic50
from mk_afst.predict.mechanism import MechanismClassifier, apply_rules
from mk_afst.clinical.pkpd import fluconazole_advice, micafungin_advice, PatientParams
from mk_afst.clinical.breakpoints import interpret
from mk_afst.data.lake import DataLake

PPU = 1.2


def _one_chamber(mech="WT", drug="control", conc=0.0, seed=42):
    strain = Strain("t", "C_albicans", mech, seed=seed)
    rng = np.random.default_rng(seed)
    sim = ChamberSimulator(phenotype_mic=strain.mic_profile(), rng=rng, n_cells=14)
    tm = strain.mic_profile().get(drug, 0.0) if drug != "control" else 0.0
    res = sim.run(drug, conc, 10, 15.0, mech, tm)
    stack, masks = render_chamber_stack(res.cells_per_frame, PPU, 320, seed=seed)
    return strain, res, stack, masks


# ---------------------------------------------------------------------------
# 仿真与成像
# ---------------------------------------------------------------------------

def test_control_grows():
    strain, res, stack, masks = _one_chamber("WT", "control")
    n0 = len(res.cells_per_frame[0])
    nT = len(res.cells_per_frame[-1])
    assert nT > n0 * 1.5, "对照孔应显著生长"
    assert stack.shape == (10, 384, 384)
    assert stack.dtype == np.uint8


def test_drug_inhibits_growth():
    strain, res, stack, masks = _one_chamber("WT", "fluconazole", conc=8.0)  # WT MIC 0.5
    n0 = len(res.cells_per_frame[0])
    nT = len(res.cells_per_frame[-1])
    assert nT <= n0 * 1.6, "高浓度药物孔应抑制生长"


def test_ampho_kills():
    strain, res, stack, masks = _one_chamber("WT", "amphotericin_b", conc=4.0)
    alive_last = sum(1 for c in res.cells_per_frame[-1] if c.alive)
    assert alive_last <= 2, "两性霉素高浓度应基本杀菌（≤2 幸存）"


# ---------------------------------------------------------------------------
# 分割与追踪
# ---------------------------------------------------------------------------

def test_segmentation_matches_gt():
    strain, res, stack, masks = _one_chamber("WT", "control")
    for t in [0, 5, 9]:
        obs = segment_frame_classical(stack[t], t, pixels_per_um=PPU)
        gt_ids = [i for i in np.unique(masks[t]) if i > 0 and (masks[t] == i).sum() >= 5]
        hits = 0
        for i in gt_ids:
            ys, xs = np.where(masks[t] == i)
            cy, cx = ys.mean(), xs.mean()
            if any(abs(o.cy - cy) < 5 and abs(o.cx - cx) < 5 for o in obs):
                hits += 1
        assert hits / max(len(gt_ids), 1) >= 0.85, f"frame{t}: {hits}/{len(gt_ids)}"


def test_tracking_stability():
    strain, res, stack, masks = _one_chamber("WT", "control")
    obs = [segment_frame_classical(stack[t], t, pixels_per_um=PPU) for t in range(10)]
    tracks = track_cells(obs, pixels_per_um=PPU)
    tqc = tracking_qc(tracks, 10)
    assert tqc["n_tracks"] >= 10
    assert tqc["id_consistency"] >= 0.5


def test_qc_detects_failed_growth():
    qc = segmentation_qc([[], [], []])
    assert qc["seed_too_sparse"] and not qc["pass"]


# ---------------------------------------------------------------------------
# MIC 判定
# ---------------------------------------------------------------------------

def test_mic_within_one_dilution():
    for mech in ["WT", "ERG11_mut", "FKS_mut"]:
        strain = Strain("t", "C_albicans", mech, seed=7)
        truth = strain.mic_profile()
        rng = np.random.default_rng(7)
        sim = ChamberSimulator(phenotype_mic=truth, rng=rng, n_cells=14)
        # 直接用真值响应曲线验证 call_mic 的数学层（跳过成像，纯特征流）
        from mk_afst.features.morphodynamics import ChamberFeatures
        feats = []
        ctrl = None
        for conc in [0.0, 0.06, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256]:
            d = "fluconazole" if conc > 0 else "control"
            r = sim.run(d, conc if conc > 0 else 0.0, 12, 15.0, mech,
                        truth["fluconazole"] if conc > 0 else 0.0)
            counts = np.array([sum(1 for c in cs if c.alive) for cs in r.cells_per_frame], float)
            cf = ChamberFeatures(chamber_id=f"c{conc}", drug=d, conc=conc, interval_min=15.0)
            cf.count_curve = counts
            cf.growth_ratio = counts[-1] / max(counts[0], 1)
            from mk_afst.features.morphodynamics import fit_mu
            cf.mu_per_h = fit_mu(counts, 15.0)
            if conc == 0:
                ctrl = cf
            else:
                feats.append(cf)
        inhibition_curve(feats, ctrl)
        mr = call_mic("fluconazole", feats)
        est = mr.mic_report or 128.0
        dev = abs(np.log2(est) - np.log2(truth["fluconazole"]))
        assert dev <= 1.01, f"{mech}: est={est} truth={truth['fluconazole']} dev={dev}"


def test_fit_ic50_monotone():
    concs = np.array([0.25, 0.5, 1, 2, 4, 8, 16, 32.0])
    ic50_true = 2.0
    inh = 1 / (1 + (ic50_true / concs) ** 1.5)
    est = fit_ic50(concs, inh)
    assert est is not None and 0.5 < est < 8


# ---------------------------------------------------------------------------
# 机制识别
# ---------------------------------------------------------------------------

def test_rules_separate_mechanisms():
    base = dict(fluco_mic_norm=1, mica_mic_norm=1, ambo_mic_norm=1,
                fluco_recovery=0.0, fluco_smoothness=3, mica_swelling=0.4, ambo_death=0.7)
    _, m = apply_rules(dict(base))
    assert m == "WT"
    _, m = apply_rules({**base, "fluco_mic_norm": 64, "fluco_smoothness": 90})
    assert m == "ERG11_mut"
    _, m = apply_rules({**base, "fluco_mic_norm": 32, "fluco_recovery": 0.5})
    assert m == "efflux_CDR"
    _, m = apply_rules({**base, "mica_mic_norm": 128, "mica_swelling": 0.05})
    assert m == "FKS_mut"
    _, m = apply_rules({**base, "fluco_mic_norm": 128, "mica_mic_norm": 256})
    assert m == "MDR"


def test_classifier_on_priors():
    clf = MechanismClassifier()
    cases = {
        "WT": dict(fluco_mic_norm=1, mica_mic_norm=1, ambo_mic_norm=1,
                   fluco_recovery=0.0, fluco_smoothness=3, mica_swelling=0.4, ambo_death=0.7),
        "ERG11_mut": dict(fluco_mic_norm=64, mica_mic_norm=1, ambo_mic_norm=1,
                          fluco_recovery=0.0, fluco_smoothness=99, mica_swelling=0.4, ambo_death=0.7),
        "efflux_CDR": dict(fluco_mic_norm=32, mica_mic_norm=2, ambo_mic_norm=1,
                           fluco_recovery=0.5, fluco_smoothness=4, mica_swelling=0.4, ambo_death=0.7),
        "FKS_mut": dict(fluco_mic_norm=2, mica_mic_norm=128, ambo_mic_norm=1,
                        fluco_recovery=0.0, fluco_smoothness=5, mica_swelling=0.02, ambo_death=0.7),
    }
    for truth, sig in cases.items():
        res = clf.predict(sig)
        assert res.mechanism == truth, f"{truth} -> {res.mechanism}"


# ---------------------------------------------------------------------------
# 临床层
# ---------------------------------------------------------------------------

def test_fluconazole_auc_math():
    p = PatientParams(weight_kg=70.0, crcl_ml_min=90.0)
    r = fluconazole_advice(mic=2.0, p=p)
    # CL = 0.0138*70 = 0.966 L/h; 800mg → AUC≈828; ratio = 828/2 ≈ 414
    ok = [o for o in r.options if o.attained]
    assert ok, "MIC=2 时 800mg 应达标"
    v = max(o.pk_value for o in r.options)
    assert 300 < v < 500


def test_fluconazole_resistant_switch():
    r = fluconazole_advice(mic=32.0, p=PatientParams(weight_kg=70.0))
    assert any("换药" in c or "棘白" in c for c in r.cautions)


def test_micafungin_cmax():
    r = micafungin_advice(mic=0.03, p=PatientParams(weight_kg=70.0))
    v = [o for o in r.options if o.regimen.startswith("100")][0].pk_value
    # Cmax≈7*100/70=10 → ratio ≈ 333
    assert 250 < v < 450


def test_breakpoints():
    assert interpret("fluconazole", 2.0, "C_albicans") == "S"
    assert interpret("fluconazole", 8.0, "C_albicans") == "R"
    assert interpret("fluconazole", 4.0, "C_albicans") == "SDD"
    assert interpret("fluconazole", 64.0, "C_auris") == "R"
    assert interpret("amphotericin_b", 0.5, "C_albicans") == "NoBP"


# ---------------------------------------------------------------------------
# 数据湖
# ---------------------------------------------------------------------------

def test_data_lake_roundtrip(tmp_path):
    lake = DataLake(str(tmp_path / "lake.db"))
    lake.insert_sample("S1", "C_albicans", "WT", 1)
    lake.insert_chamber("S1", "CTRL-1", "control", 0.0, 16, 15.0)
    lake.insert_chamber_features("S1", "CTRL-1", {"mu_per_h": 0.4, "growth_ratio": 4.0})
    lake.insert_mic("S1", "fluconazole", {"mic_report": 0.5, "interpretation": "S", "ea": 1})
    lake.insert_mechanism("S1", {"prediction": "WT", "confidence": "high", "truth": "WT", "correct": 1})
    rows = lake.query("SELECT drug, mic_report FROM mic_results WHERE sample_id='S1'")
    assert rows == [("fluconazole", 0.5)]
    mech = lake.query("SELECT mechanism, correct FROM mechanism_results")
    assert mech == [("WT", 1)]
    lake.close()


# ---------------------------------------------------------------------------
# 端到端（小样本冒烟）
# ---------------------------------------------------------------------------

def test_end_to_end_smoke(tmp_path):
    from mk_afst.pipeline import run_assay
    r = run_assay("TEST-SMOKE", "C_albicans", "FKS_mut", seed=7,
                  out_root=str(tmp_path / "out"), verbose=False)
    rep = r["report"]
    assert os.path.exists(r["md_path"])
    assert rep["mechanism"]["prediction"] == "FKS_mut"
    assert rep["drugs"]["micafungin"]["mic"] is not None
    dev = abs(np.log2(rep["drugs"]["micafungin"]["mic"]) -
              np.log2(r["truth"]["mic_truth"]["micafungin"]))
    assert dev <= 1.01
