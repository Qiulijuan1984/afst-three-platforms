# -*- coding: utf-8 -*-
"""
耐药机制识别（可解释：规则引擎 + 梯度提升概率融合）

机制空间（v0）：
  WT            野生型
  ERG11_mut     唯唑类 ERG11 点突变（氟康唑 R，棘白/两性 S）
  ERG11_overexp ERG11 过表达（唑类中度 R）
  efflux_CDR    外排泵过表达（唑类 R，亚MIC"先抑后扬"签名）
  FKS_mut       FKS 热点突变（仅棘白菌素 R）
  MDR           多药耐药（唑类+棘白 R，两性中介）

训练数据：仿真菌株库（不同机制 × 种子 × 生物学变异）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

try:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_SK = True
except Exception:
    HAS_SK = False

MECHANISMS = ("WT", "ERG11_mut", "ERG11_overexp", "efflux_CDR", "FKS_mut", "MDR")
SIG_KEYS = ("fluco_mic_norm", "mica_mic_norm", "ambo_mic_norm",
            "fluco_recovery", "fluco_smoothness", "mica_swelling", "ambo_death")


@dataclass
class MechanismResult:
    mechanism: str
    proba: Dict[str, float]
    confidence: str                # high / medium / low
    rules_fired: List[str]
    needs_review: bool
    vote_tie: bool = False         # 前两名概率相同：不得自动采信任一结论


# ---------------------------------------------------------------------------
# 规则引擎（可解释层）
# ---------------------------------------------------------------------------

def apply_rules(sig: Dict[str, float]) -> (List[str], Optional[str]):
    """返回 (命中的规则描述, 若唯一则给出结论)。
    阈值按 MIC 读取噪声 ±1 稀释度设计：
      WT fluco ≤2×WT中位（读噪后 ≤4）；overexp ~8×（5~31）；明确耐药 ≥32×；
      MDR 需要唑类 ≥32× 且 棘白 ≥16×；孤立棘白耐药 → FKS。"""
    rules: List[str] = []
    fluco = sig["fluco_mic_norm"]
    mica = sig["mica_mic_norm"]
    ambo = sig["ambo_mic_norm"]
    fluco_r = fluco >= 32
    mica_r = mica >= 16
    ambo_r = ambo >= 4
    recovery = sig["fluco_recovery"] >= 0.25
    smooth = sig["fluco_smoothness"] >= 40
    swelling = sig["mica_swelling"] >= 0.2

    if mica_r and fluco_r:
        rules.append("唑类+棘白菌素同时耐药（多重耐药谱）")
        return rules, "MDR"
    if mica_r:
        rules.append("孤立性棘白菌素耐药（唑类未达耐药量级）→ FKS 热点突变特征谱")
        if swelling:
            rules.append("棘白抑制孔存在野生型肿胀应答（FKS 机制读出一致）")
        return rules, "FKS_mut"
    if fluco_r:
        if recovery:
            rules.append("氟康唑亚MIC浓度出现'先抑后扬'生长轨迹 → 外排泵诱导签名")
            return rules, "efflux_CDR"
        if smooth:
            rules.append("氟康唑亚MIC浓度全程无应激形态（平滑右移）→ 靶酶突变特征")
            return rules, "ERG11_mut"
        rules.append("氟康唑耐药（右移明显，签名介于靶酶突变与外排泵之间）")
        return rules, "ERG11_mut"
    if fluco >= 5:
        rules.append("氟康唑中度右移（4~16×WT 中位）→ 低水平耐药（ERG11 过表达/渐进选择）")
        return rules, "ERG11_overexp"
    if not fluco_r and not mica_r and not ambo_r:
        rules.append("三种药物 MIC 均在野生型分布范围内")
        return rules, "WT"
    if ambo_r:
        rules.append("两性霉素B MIC 右移（罕见，需人工复核）")
    return rules, None


# ---------------------------------------------------------------------------
# 仿真训练集 + 分类器
# ---------------------------------------------------------------------------

def synthesize_signatures(n_per_mech: int = 24, seed: int = 7) -> "np.ndarray":
    """从机制先验直接生成签名训练集（含噪声），用于训练 GBM 头。
    真实数据接入后替换为 features.mechanism_signature 的实测向量。"""
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for mech, prior in {
        "WT":            dict(fluco=1, mica=1, ambo=1, recovery=0.0, smooth=3, swell=0.42, death=0.7),
        "ERG11_mut":     dict(fluco=128, mica=1, ambo=1, recovery=0.0, smooth=99, swell=0.42, death=0.7),
        "ERG11_overexp": dict(fluco=8, mica=1, ambo=2, recovery=0.05, smooth=10, swell=0.42, death=0.65),
        "efflux_CDR":    dict(fluco=32, mica=2, ambo=1, recovery=0.5, smooth=4, swell=0.40, death=0.7),
        "FKS_mut":       dict(fluco=2, mica=128, ambo=1, recovery=0.0, smooth=5, swell=0.02, death=0.7),
        "MDR":           dict(fluco=128, mica=256, ambo=4, recovery=0.2, smooth=8, swell=0.01, death=0.3),
    }.items():
        for _ in range(n_per_mech):
            rows.append([
                np.log2(prior["fluco"]) + rng.normal(0, 0.5),
                np.log2(prior["mica"]) + rng.normal(0, 0.5),
                np.log2(prior["ambo"]) + rng.normal(0, 0.4),
                prior["recovery"] + rng.normal(0, 0.12),
                min(prior["smooth"] + rng.normal(0, 1.5), 99),
                prior["swell"] + rng.normal(0, 0.1),
                prior["death"] + rng.normal(0, 0.12),
            ])
            labels.append(mech)
    X = np.array(rows, dtype=float)
    # 实测签名是线性 MIC 比值 → 训练用 log2 域一致
    y = np.array(labels)
    return X, y


class MechanismClassifier:
    def __init__(self, seed: int = 7):
        self.clf = None
        self.trained = False
        if HAS_SK:
            X, y = synthesize_signatures(seed=seed)
            self.clf = HistGradientBoostingClassifier(max_depth=4, random_state=seed)
            self.clf.fit(X, y)
            self.trained = True

    def _sig_to_x(self, sig: Dict[str, float]) -> np.ndarray:
        v = [
            np.log2(max(sig["fluco_mic_norm"], 1e-3)),
            np.log2(max(sig["mica_mic_norm"], 1e-3)),
            np.log2(max(sig["ambo_mic_norm"], 1e-3)),
            sig["fluco_recovery"],
            min(sig["fluco_smoothness"], 99),
            sig["mica_swelling"],
            sig["ambo_death"],
        ]
        return np.array(v, dtype=float).reshape(1, -1)

    def predict(self, sig: Dict[str, float]) -> MechanismResult:
        rules, rule_mech = apply_rules(sig)
        if self.trained:
            proba = dict(zip(self.clf.classes_,
                             self.clf.predict_proba(self._sig_to_x(sig))[0]))
        else:
            proba = {m: (1.0 / len(MECHANISMS)) for m in MECHANISMS}
        # 规则结论与模型融合：规则层基于可解释判据，命中类别获得 0.5 权重
        if rule_mech is not None:
            proba = {k: v * 0.5 for k, v in proba.items()}
            proba[rule_mech] = proba.get(rule_mech, 0.0) + 0.5
        s = sum(proba.values())
        proba = {k: v / s for k, v in proba.items()}
        mech = max(proba, key=proba.get)
        ranked = sorted(proba.items(), key=lambda kv: -kv[1])
        p = ranked[0][1]
        # 报告按三位小数展示概率；展示为 0.500/0.500 时，底层仍可能有微小差值。
        # 以同一显示口径识别平票，避免 max() 的遍历顺序或浮点尾数替代人工判断。
        vote_tie = bool(len(ranked) > 1 and
                        round(ranked[0][1], 3) == round(ranked[1][1], 3))
        conf = "low" if vote_tie else ("high" if p >= 0.75 else ("medium" if p >= 0.5 else "low"))
        if vote_tie:
            rules = rules + [f"模型与规则层概率在报告三位小数口径下平票（{ranked[0][0]} / "
                             f"{ranked[1][0]} 均为 {p:.3f}），不自动采信任一结论"]
        # MDR 的预设定义要求唑类与棘白菌素同时达到耐药量级。模型可能因孤立
        # 两性霉素B右移而给出 MDR；这不改变预测，但不得作为自动结论放行。
        mdr_spectrum_conflict = bool(
            mech == "MDR" and not (sig["fluco_mic_norm"] >= 32 and sig["mica_mic_norm"] >= 16))
        if mdr_spectrum_conflict:
            rules.append("MDR 预测缺乏唑类+棘白菌素同时耐药证据，与预设耐药谱冲突，必须人工复核")
            conf = "low"
        needs_review = bool(vote_tie or mdr_spectrum_conflict or (conf == "low") or
                            (rule_mech is not None and rule_mech != mech))
        return MechanismResult(mechanism=mech, proba=proba, confidence=conf,
                               rules_fired=rules, needs_review=needs_review,
                               vote_tie=vote_tie)
