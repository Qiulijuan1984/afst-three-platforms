# -*- coding: utf-8 -*-
"""HM-AFST 报告生成（Markdown + JSON）"""
from __future__ import annotations

import json
import os
from typing import Optional

from .hostsim import DRUG_LABELS_ZH, DRUGS


def result_to_json(r) -> dict:
    return {
        "sample_id": r.sample_id, "species": r.species,
        "mechanism": r.mechanism, "truth_mic": r.truth_mic,
        "module_A_serum": r.serum,
        "module_A_shift_index": r.shift_index,
        "module_A_risk_flags": r.risk_flags,
        "module_B_pk": r.pk,
        "module_C_immune": r.immune,
        "disclaimer": "宿主模拟药敏·科研原型（仿真数据），不可用于临床决策",
    }


def render_markdown(r) -> str:
    L = []
    L.append("# HM-AFST 宿主模拟药敏报告（科研原型）")
    L.append("")
    L.append(f"- 样本：**{r.sample_id}** | {r.species} | 耐药背景：{r.mechanism}")
    L.append("- 原则：同一菌株在 RPMI（标准）与血清基质/动态 PK/免疫共培养下并行测定，"
             "量化体外-体内不一致")
    L.append(f"- ⚠️ {result_to_json(r)['disclaimer']}")
    L.append("")
    L.append("## 一、血清基质双 MIC（模块A）")
    L.append("")
    L.append("| 药物 | RPMI-MIC | 50%血清 | 100%血清 | 血清偏移指数 |")
    L.append("|---|---|---|---|---|")
    for d in DRUGS:
        p = r.serum.get(d, {})
        f = lambda v: (f"{v:g}" if v else ">上限")
        ssi = r.shift_index.get(d)
        ssi_s = f"{ssi:.0f}×" if ssi else "—"
        L.append(f"| {DRUG_LABELS_ZH[d]} | {f(p.get('RPMI'))} | {f(p.get('serum50'))} "
                 f"| {f(p.get('serum100'))} | {ssi_s} |")
    L.append("")
    if r.risk_flags:
        L.append("**宿主校正风险提示：**")
        for fl in r.risk_flags:
            L.append(f"- ⚠️ {fl}")
        L.append("")
    L.append("## 二、动态 PK 暴露响应（模块B）")
    L.append("")
    L.append("| 药物 | 方案 | 24h log变化 | 48h log变化 | fAUC/MIC | 判读 |")
    L.append("|---|---|---|---|---|---|")
    for d in DRUGS:
        k = r.pk.get(d) or {}
        if not k:
            continue
        L.append(f"| {DRUG_LABELS_ZH[d]} | {k['regimen']} | {k['log_change_24h']:+.2f} "
                 f"| {k['log_change_48h']:+.2f} | {k['fAUC_MIC']} | {k['verdict']} |")
    L.append("")
    L.append("> 注：恒定浓度 MIC 假设下敏感的药物，在模拟人体波动暴露下可能出现"
             "24–48h 净生长——这正是体外-体内不一致的直接可视化。")
    L.append("")
    L.append("## 三、免疫共培养协同（模块C，亚抑菌 0.5×MIC）")
    L.append("")
    L.append("| 药物 | Bliss 协同指数 | 判读 |")
    L.append("|---|---|---|")
    for d in DRUGS:
        k = r.immune.get(d) or {}
        L.append(f"| {DRUG_LABELS_ZH[d]} | {k.get('bliss_synergy', 0):+.2f} "
                 f"| {k.get('interpretation', '—')} |")
    L.append("")
    L.append("> 正值=药物与中性粒细胞协同杀伤（免疫健全者获益更大）；"
             "负值=拮抗（免疫抑制者需重新评估）。")
    L.append("")
    L.append("## 附：真值 MIC（仿真）")
    L.append("")
    L.append("- " + "，".join(f"{DRUG_LABELS_ZH[d]}={v:g}" for d, v in r.truth_mic.items()))
    return "\n".join(L)


def save_report(r, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(render_markdown(r))
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(result_to_json(r), f, ensure_ascii=False, indent=2)
    return os.path.join(out_dir, "report.md")
