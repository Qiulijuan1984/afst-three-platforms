# -*- coding: utf-8 -*-
"""审计回归测试（对应 A 档三项修复）

  R1  种子派生跨进程稳定（不再依赖 Python 字符串 hash 随机化）
  R2  明场"暗环 + 亮芯"不会被重复计成两个对象
  R3  超出梯度量程的判读标记为"删失"，不进 EA 分母
"""
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)


# ---------------------------------------------------------------------------
# R1：种子稳定性
# ---------------------------------------------------------------------------

def test_stable_seed_is_process_independent():
    """同一输入在两个不同 PYTHONHASHSEED 的子进程中必须得到同一种子"""
    code = ("import sys; sys.path.insert(0, r'%s');"
            "from mk_afst.pipeline import stable_seed;"
            "print(stable_seed('chamber','FLU-128'))") % PKG
    outs = []
    for hs in ("0", "12345"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hs
        r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, env=env, timeout=60)
        assert r.returncode == 0, r.stderr
        outs.append(r.stdout.strip())
    assert outs[0] == outs[1], f"种子随 PYTHONHASHSEED 变化：{outs}"


def test_stable_seed_matches_crc32():
    import zlib
    from mk_afst.pipeline import stable_seed
    assert stable_seed("a", "b") == (zlib.crc32(b"a|b") & 0xFFFFFFFF)


# ---------------------------------------------------------------------------
# R2：ghost 重复计数
# ---------------------------------------------------------------------------

def test_no_ghost_double_count():
    """24 个活细胞首帧应检出 ~24 个"细胞"，而不是 80+ 个"""
    from mk_afst.sim.cell_sim import ChamberSimulator, Strain, GROWTH_PRESETS
    from mk_afst.sim.imager import render_chamber_stack
    from mk_afst.vision.segment import segment_frame_classical
    from mk_afst.sim.chip import ChipLayout

    layout = ChipLayout()
    preset = GROWTH_PRESETS["candida"]
    strain = Strain("reg", "C_albicans", "WT", seed=7)
    sim = ChamberSimulator(phenotype_mic=strain.mic_profile(),
                           rng=np.random.default_rng(7),
                           cycle_min=preset["cycle_min"],
                           cell_r_um=preset["cell_r_um"])
    res = sim.run("control", 0.0, layout.n_frames, layout.interval_min, "WT", 0.0,
                  width_um=layout.chamber_size_um, height_um=layout.chamber_size_um)
    stack, _ = render_chamber_stack(res.cells_per_frame, pixels_per_um=layout.pixels_per_um,
                                    size_um=layout.chamber_size_um, seed=7)
    obs = segment_frame_classical(stack[0], 0, pixels_per_um=layout.pixels_per_um)
    alive = [o for o in obs if not o.is_ghost_like]
    ghosts = [o for o in obs if o.is_ghost_like]
    n_true = len(res.cells_per_frame[0])
    assert abs(len(alive) - n_true) <= 2, f"活细胞检出 {len(alive)} vs 真值 {n_true}"
    assert len(ghosts) <= 8, f"重复 ghost 过多：{len(ghosts)}"


# ---------------------------------------------------------------------------
# R4：UQ 保留真实抽样分布 + 平票强制复核
# ---------------------------------------------------------------------------

def test_bootstrap_preserves_growth_distribution():
    """不同斜率的轨迹被重采样后，抑制率应保留可辨认的分布宽度。

    旧实现对每次抽样先取斜率中位数，会把分布压成近似零宽。
    """
    from mk_afst.predict.uncertainty import bootstrap_inhibition
    from mk_afst.vision.segment import CellObservation
    from mk_afst.vision.track import Track

    tracks = []
    for i, slope in enumerate((-0.03, -0.01, 0.0, 0.01, 0.03)):
        obs = []
        for t in range(5):
            obs.append(CellObservation(
                frame=t, label=1, cy=10.0, cx=10.0,
                area=float(np.exp(slope * t) * 20.0), axis_major=5.0,
                axis_minor=5.0, eccentricity=0.0, mean_int=100.0,
                solid=1.0, is_ghost_like=False, bbox=(0, 0, 10, 10)))
        tracks.append(Track(tid=i, obs=obs))
    per_frame = [[] for _ in range(5)]
    boots = bootstrap_inhibition(per_frame, tracks, np.array([20.0, 80.0]),
                                 n_boot=200, seed=3)
    assert len(boots) == 200
    assert len(np.unique(np.round(boots, 6))) > 20
    assert float(np.ptp(boots)) > 0.02  # 构造斜率 ±0.03 下，群体生长分布不应塌缩
    # 结果可复现
    again = bootstrap_inhibition(per_frame, tracks, np.array([20.0, 80.0]),
                                 n_boot=200, seed=3)
    assert np.array_equal(boots, again)


def test_uq_interval_expands_on_95pct_threshold_crossing(monkeypatch):
    """相邻浓度的 95% CI 骑跨 0.5 时，MIC 区间必须展开并触发复核。"""
    from types import SimpleNamespace
    import mk_afst.predict.uncertainty as uq

    def fake_boot(obs, tracks, control_counts, n_boot=60, seed=3):
        cid = tracks[0].tid
        return {
            "low": np.array([0.20, 0.80]),     # 骑跨 → 纳入区间
            "mid": np.array([0.60, 0.70]),     # 不骑跨
            "high": np.array([0.80, 0.90]),
        }[cid]

    monkeypatch.setattr(uq, "bootstrap_inhibition", fake_boot)
    feats = [SimpleNamespace(conc=c, chamber_id=cid)
             for c, cid in ((0.25, "low"), (0.5, "mid"), (1.0, "high"))]
    tracks = {cid: [SimpleNamespace(tid=cid)] for cid in ("low", "mid", "high")}
    obs = {cid: [[]] for cid in tracks}
    control = SimpleNamespace(count_curve=np.array([20.0, 80.0]))
    out = uq.uq_mic({"fluconazole": feats}, tracks, obs, control,
                    {"fluconazole": 0.5}, n_boot=40).per_drug["fluconazole"]
    assert out["review"] is True
    assert out["mic_lo"] == 0.25 and out["mic_hi"] == 0.5
    assert out["uncertain_concs"] == [0.25]
    assert out["n_boot"] == 40
    assert out["interval_status"] == "expanded_to_crossing_concentrations"
    assert "0.25" in out["inhibition_ci"]


def test_uq_no_valid_tracks_is_data_insufficiency_not_zero_inhibition():
    from types import SimpleNamespace
    from mk_afst.predict.uncertainty import bootstrap_inhibition, uq_mic
    boots = bootstrap_inhibition([[]], [], np.array([20.0, 80.0]), n_boot=20)
    assert boots.size == 0
    feat = SimpleNamespace(conc=1.0, chamber_id="empty")
    control = SimpleNamespace(count_curve=np.array([20.0, 80.0]))
    out = uq_mic({"fluconazole": [feat]}, {"empty": []}, {"empty": [[]]},
                 control, {"fluconazole": 1.0}, n_boot=20).per_drug["fluconazole"]
    assert out["mic_lo"] == out["mic_hi"] == 1.0
    assert out["review"] is True
    assert out["interval_status"] == "insufficient_track_data"
    assert "no_bootstrap_ci" in out["data_warnings"]
    assert out["inhibition_ci"] == {}


def test_uq_zero_width_without_crossing_is_explicitly_classified(monkeypatch):
    from types import SimpleNamespace
    import mk_afst.predict.uncertainty as uq
    monkeypatch.setattr(uq, "bootstrap_inhibition",
                        lambda *args, **kwargs: np.array([0.75, 0.80, 0.85]))
    feat = SimpleNamespace(conc=1.0, chamber_id="stable")
    tracks = {"stable": [SimpleNamespace(tid="stable")]}
    control = SimpleNamespace(count_curve=np.array([20.0, 80.0]))
    out = uq.uq_mic({"fluconazole": [feat]}, tracks, {"stable": [[]]}, control,
                    {"fluconazole": 1.0}).per_drug["fluconazole"]
    assert out["mic_lo"] == out["mic_hi"] == 1.0
    assert out["review"] is False
    assert out["interval_status"] == "no_adjacent_threshold_crossing"


def test_uq_censored_mic_has_no_fake_zero_interval():
    from types import SimpleNamespace
    from mk_afst.predict.uncertainty import uq_mic
    control = SimpleNamespace(count_curve=np.array([20.0, 80.0]))
    out = uq_mic({"micafungin": []}, {}, {}, control,
                 {"micafungin": None}).per_drug["micafungin"]
    assert out["mic_lo"] is None and out["mic_hi"] is None
    assert out["confidence"] == "censored"


def test_mechanism_vote_tie_forces_review(monkeypatch):
    """模型与规则各占 0.5 时，不得再按 max() 顺序自动放行。"""
    from types import SimpleNamespace
    import mk_afst.predict.mechanism as mm

    clf = SimpleNamespace(
        classes_=np.array(mm.MECHANISMS),
        predict_proba=lambda x: np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]))
    obj = mm.MechanismClassifier.__new__(mm.MechanismClassifier)
    obj.clf, obj.trained = clf, True
    monkeypatch.setattr(mm, "apply_rules", lambda sig: ([], "MDR"))
    sig = {k: 1.0 for k in mm.SIG_KEYS}
    res = obj.predict(sig)
    assert res.proba["WT"] == pytest.approx(0.5)
    assert res.proba["MDR"] == pytest.approx(0.5)
    assert res.vote_tie is True
    assert res.needs_review is True
    assert res.confidence == "low"
    assert any("平票" in r for r in res.rules_fired)


def test_mechanism_displayed_tie_forces_review(monkeypatch):
    """0.5004/0.4996 在报告中同为 0.500，不得由微小尾差自动放行。"""
    from types import SimpleNamespace
    import mk_afst.predict.mechanism as mm
    clf = SimpleNamespace(
        classes_=np.array(mm.MECHANISMS),
        predict_proba=lambda x: np.array([[0.5004, 0.4996, 0.0, 0.0, 0.0, 0.0]]))
    obj = mm.MechanismClassifier.__new__(mm.MechanismClassifier)
    obj.clf, obj.trained = clf, True
    monkeypatch.setattr(mm, "apply_rules", lambda sig: ([], None))
    res = obj.predict({k: 1.0 for k in mm.SIG_KEYS})
    assert round(res.proba["WT"], 3) == round(res.proba["ERG11_mut"], 3) == 0.5
    assert res.vote_tie is True
    assert res.needs_review is True
    assert res.confidence == "low"


def test_mechanism_non_tie_not_marked_as_tie(monkeypatch):
    from types import SimpleNamespace
    import mk_afst.predict.mechanism as mm
    clf = SimpleNamespace(
        classes_=np.array(mm.MECHANISMS),
        predict_proba=lambda x: np.array([[0.9, 0.1, 0.0, 0.0, 0.0, 0.0]]))
    obj = mm.MechanismClassifier.__new__(mm.MechanismClassifier)
    obj.clf, obj.trained = clf, True
    monkeypatch.setattr(mm, "apply_rules", lambda sig: ([], None))
    res = obj.predict({k: 1.0 for k in mm.SIG_KEYS})
    assert res.vote_tie is False
    assert res.needs_review is False
    assert res.confidence == "high"
def _mock_mdr_classifier(mm, monkeypatch):
    """构造一个高置信 MDR 模型，用耐药谱检验复核保护。"""
    from types import SimpleNamespace
    proba = [0.2, 0.0, 0.0, 0.0, 0.0, 0.8]
    clf = SimpleNamespace(classes_=np.array(mm.MECHANISMS),
                          predict_proba=lambda x: np.array([proba]))
    obj = mm.MechanismClassifier.__new__(mm.MechanismClassifier)
    obj.clf, obj.trained = clf, True
    monkeypatch.setattr(mm, "apply_rules", lambda sig: ([], None))
    return obj


def test_mdr_without_dual_drug_resistance_forces_review(monkeypatch):
    import mk_afst.predict.mechanism as mm
    obj = _mock_mdr_classifier(mm, monkeypatch)
    sig = {k: 1.0 for k in mm.SIG_KEYS}
    sig.update(fluco_mic_norm=4.0, mica_mic_norm=1.0, ambo_mic_norm=4.0)
    res = obj.predict(sig)
    assert res.mechanism == "MDR"       # 保留模型预测，只禁止静默放行
    assert res.needs_review is True
    assert res.confidence == "low"
    assert any("耐药谱冲突" in r for r in res.rules_fired)


def test_mdr_with_dual_drug_resistance_not_false_flagged(monkeypatch):
    import mk_afst.predict.mechanism as mm
    obj = _mock_mdr_classifier(mm, monkeypatch)
    sig = {k: 1.0 for k in mm.SIG_KEYS}
    sig.update(fluco_mic_norm=64.0, mica_mic_norm=32.0, ambo_mic_norm=4.0)
    res = obj.predict(sig)
    assert res.mechanism == "MDR"
    assert res.needs_review is False
    assert res.confidence == "high"



def test_censored_mic_marks_not_callable():
    from mk_afst.predict.mic import MICResult, evaluate_against_truth
    mr = MICResult(drug="micafungin", mic_rule=None, mic_fit=None, mic_report=None,
                   ladders=[4.0, 2.0, 1.0, 0.5], inhibitions=[0.02, 0.03, 0.01, 0.05],
                   concordant=True, review_flag=True, bound="high")
    assert mr.is_callable is False
    assert mr.report_text == ">4"

    ev = evaluate_against_truth(mr, truth=8.0)      # 真值超量程 → 判读正确
    assert ev["ea"] is True and ev["callable"] is False
    assert ev["category"] == "censored_high"

    ev2 = evaluate_against_truth(mr, truth=0.03)    # 真值在量程内 → 漏判
    assert ev2["ea"] is False and ev2["callable"] is False


def test_numeric_mic_stays_callable():
    from mk_afst.predict.mic import MICResult, evaluate_against_truth
    mr = MICResult(drug="fluconazole", mic_rule=1.0, mic_fit=1.1, mic_report=1.0,
                   ladders=[8, 4, 2, 1, 0.5], inhibitions=[0.9, 0.8, 0.6, 0.5, 0.2],
                   concordant=True, review_flag=False, bound=None)
    assert mr.is_callable is True
    ev = evaluate_against_truth(mr, truth=2.0)
    assert ev["ea"] is True and ev["callable"] is True
    assert ev["log2_dev"] == pytest.approx(-1.0)


def test_report_renders_censored_text():
    from mk_afst.clinical.report import build_report_json
    from mk_afst.predict.mic import MICResult
    mr = MICResult(drug="micafungin", mic_rule=None, mic_fit=None, mic_report=None,
                   ladders=[4.0, 2.0, 1.0], inhibitions=[0.01, 0.02, 0.03],
                   concordant=True, review_flag=True, bound="high")
    rep = build_report_json("T1", "C_albicans", None, {"micafungin": mr},
                            {"micafungin": {"mic_lo": None, "mic_hi": None,
                                            "confidence": "review", "review": True}},
                            {}, None,
                            {"count_curve": [1, 2], "flags": []}, {}, {})
    d = rep["drugs"]["micafungin"]
    assert d["mic_text"] == ">4"
    assert d["callable"] is False
    assert d["bound"] == "high"
