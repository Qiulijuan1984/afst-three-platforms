# -*- coding: utf-8 -*-
"""结构化报告生成（Markdown + JSON）"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Dict, Optional

from .breakpoints import DRUG_LABELS_ZH, interpret


def build_report_json(sample_id: str, species: str, strain: Optional[dict],
                      mic_results: dict, uq: dict, early: dict,
                      mechanism, qc: dict, tracking_qc: dict,
                      pkpd: dict, truth: Optional[dict] = None) -> dict:
    """汇总全流程输出为可入库/可渲染的 JSON 结构"""
    drugs = {}
    for drug, mr in mic_results.items():
        drugs[drug] = {
            "mic": mr.mic_report,
            "mic_text": mr.report_text,
            "callable": mr.is_callable,
            "bound": mr.bound,
            "mic_rule": mr.mic_rule,
            "mic_fit": mr.mic_fit,
            "interpretation": interpret(drug, mr.mic_report, species),
            "ladder": mr.ladders,
            "inhibition": [round(x, 3) for x in mr.inhibitions],
            "concordant": mr.concordant,
            "review": mr.review_flag,
            "uq": uq.get(drug),
            "mic_early_2h": early.get(drug),
        }
    rep = {
        "report_version": "v0.1-research",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_id": sample_id,
        "species": species,
        "strain": strain or {},
        "chip_qc": qc,
        "tracking_qc": tracking_qc,
        "drugs": drugs,
        "mechanism": {
            "prediction": mechanism.mechanism,
            "confidence": mechanism.confidence,
            "proba": {k: round(v, 3) for k, v in sorted(mechanism.proba.items(),
                                                        key=lambda kv: -kv[1])},
            "proba_full": dict(mechanism.proba),
            "rules": mechanism.rules_fired,
            "needs_review": mechanism.needs_review,
            "vote_tie": getattr(mechanism, "vote_tie", False),
        } if mechanism else None,
        "pkpd": {d: {
            "primary": r.primary_suggestion,
            "options": [{"regimen": o.regimen, "metric": o.pk_metric,
                         "value": o.pk_value, "target": o.target,
                         "attained": o.attained, "note": o.note} for o in r.options],
            "cautions": r.cautions,
        } for d, r in pkpd.items()},
        "disclaimer": "科研原型仿真输出，不可用于临床决策",
    }
    if truth:
        rep["ground_truth"] = truth
    return rep


def render_markdown(rep: dict) -> str:
    L = []
    L.append(f"# MK-AFST 单细胞形态动力学药敏报告（科研原型）")
    L.append("")
    L.append(f"- 样本号：**{rep['sample_id']}**　|　菌种：**{rep['species']}**")
    L.append(f"- 报告时间：{rep['generated_at']}　|　检测时长：4 h（时序形态动力学，免标记明场）")
    L.append(f"- ⚠️ {rep['disclaimer']}")
    L.append("")
    L.append("## 一、药敏结果（MIC, µg/mL）")
    L.append("")
    L.append("| 药物 | MIC（2h早期） | MIC（4h） | 解释 | 置信 | 复核 |")
    L.append("|---|---|---|---|---|---|")
    for drug, d in rep["drugs"].items():
        mic_e = d.get("mic_early_2h")
        early_s = f"{mic_e:g}" if mic_e else "—"
        mic_s = d.get("mic_text") or (f"{d['mic']:g}" if d["mic"] else ">上限")
        uq = d.get("uq") or {}
        L.append(f"| {DRUG_LABELS_ZH.get(drug, drug)} | {early_s} | {mic_s} "
                 f"| {d['interpretation']} | {uq.get('confidence', '-')} "
                 f"| {'**是**' if d['review'] or uq.get('review') else '否'} |")
    L.append("")
    if rep.get("mechanism"):
        m = rep["mechanism"]
        L.append("## 二、耐药机制识别")
        L.append("")
        L.append(f"- 预测：**{m['prediction']}**（置信度 {m['confidence']}）")
        if m["rules"]:
            L.append("- 判读依据：")
            for r in m["rules"]:
                L.append(f"  - {r}")
        top3 = list(m["proba"].items())[:3]
        L.append("- 概率（Top3）：" + "，".join(f"{k} {v:.0%}" for k, v in top3))
        if m.get("vote_tie"):
            L.append("- ⚠️ **模型与规则层平票：上述预测仅为并列候选之一，不自动采信，必须人工复核**")
        elif m["needs_review"]:
            L.append("- ⚠️ 触发人工复核（签名不典型或与规则层分歧）")
        L.append("")
    L.append("## 三、PK/PD 给药建议（研究演示）")
    L.append("")
    for d, r in rep["pkpd"].items():
        L.append(f"**{DRUG_LABELS_ZH.get(d, d)}**：{r['primary']}")
        for o in r["options"]:
            flag = "✓达标" if o["attained"] else "✗未达标"
            L.append(f"  - {o['regimen']}：{o['metric']}={o['value']}（靶 {o['target']}）{flag}")
        for c in r["cautions"]:
            L.append(f"  - 注：{c}")
        L.append("")
    qc = rep.get("chip_qc", {})
    if qc.get("flags"):
        L.append("## 四、质控警示")
        L.append("")
        for f in qc["flags"]:
            L.append(f"- ⚠️ {f}")
        L.append("")
    if rep.get("ground_truth"):
        gt = rep["ground_truth"]
        L.append("## 附：仿真真值比对（仅仿真模式）")
        L.append("")
        L.append(f"- 真实机制：{gt.get('mechanism')}")
        for drug, info in gt.get("mic_eval", {}).items():
            dev = info.get("log2_dev")
            dev_s = f"{dev:+.2f}" if isinstance(dev, (int, float)) else "—（删失）"
            L.append(f"- {DRUG_LABELS_ZH.get(drug, drug)}：真值 MIC {gt['mic_truth'][drug]:g}，"
                     f"EA={info.get('ea')}，log2 偏差={dev_s}"
                     + (f"（{info.get('note')}）" if info.get("note") else ""))
        L.append("")
    return "\n".join(L)


def save_report(rep: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    md = render_markdown(rep)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2, default=str)
    return os.path.join(out_dir, "report.md")
