# -*- coding: utf-8 -*-
"""
折点解释（Breakpoints）CLSI M60/M27 + CDC 耳念珠菌暂定折点

!!! 科研原型参考值，临床使用前必须与现行 CLSI/CDC 版本核对 !!!
"""
from __future__ import annotations

from typing import Optional

# CLSI M60 (C. albicans / C. tropicalis 等) S/R 界值 µg/mL
# amphotericin_b：CLSI 未建立正式折点（Etest/MEC 注释）
BREAKPOINTS_CLSI = {
    "C_albicans": {
        "fluconazole":   {"S": 2.0, "R": 8.0, "mid": "SDD"},   # SDD=4
        "voriconazole":  {"S": 0.12, "R": 1.0, "mid": "I"},    # CLSI M60
        "micafungin":    {"S": 0.25, "R": 0.5},
        "amphotericin_b": None,
    },
    "C_auris": {  # CDC 暂定（tentative）折点
        "fluconazole":   {"S": 8.0, "R": 32.0, "mid": "SDD"},
        "micafungin":    {"S": 2.0, "R": 4.0, "mid": "SDD"},
        "amphotericin_b": {"S": 1.0, "R": 2.0},   # 部分指南采用 AMB B 断点 1/2
    },
}

DRUG_LABELS_ZH = {
    "fluconazole": "氟康唑",
    "voriconazole": "伏立康唑",
    "micafungin": "米卡芬净",
    "amphotericin_b": "两性霉素B",
}


def interpret(drug: str, mic: Optional[float], species: str) -> str:
    """返回 S / SDD / R / NoBP（无折点）/ NoCall"""
    if mic is None:
        return "NoCall"
    table = BREAKPOINTS_CLSI.get(species, {}).get(drug)
    if table is None:
        return "NoBP"
    s, r = table["S"], table["R"]
    if mic <= s:
        return "S"
    if mic >= r:
        return "R"
    return table.get("mid", "I")
