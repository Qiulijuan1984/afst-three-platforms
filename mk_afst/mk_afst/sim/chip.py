# -*- coding: utf-8 -*-
"""
微流控药敏卡匣布局（layout.json = 硬件规范）

一张卡匣 = 药物 × 浓度阶梯的微室阵列 + 2 个生长对照孔。
软件按 layout 仿真/分析；硬件团队按同一 layout 实现卡匣。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from typing import Dict, List

# 默认浓度阶梯（µg/mL，2 倍稀释），覆盖各机制 MIC 范围
DEFAULT_LADDER: Dict[str, List[float]] = {
    "fluconazole":   [128.0, 64.0, 32.0, 16.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.25],
    "micafungin":    [4.0, 2.0, 1.0, 0.5, 0.25, 0.125, 0.06, 0.03, 0.015, 0.008],
    "amphotericin_b": [8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.125, 0.06, 0.03],
}


@dataclass
class ChamberSpec:
    chamber_id: str      # 如 "FLU-128"
    drug: str            # 'fluconazole' | 'micafungin' | 'amphotericin_b' | 'control'
    conc: float          # µg/mL; 0 = 生长对照
    row: int
    col: int


@dataclass
class ChipLayout:
    """卡匣规范：硬件实现的最小信息集"""
    chip_type: str = "MK-AFST-v0"
    drugs: tuple = ("fluconazole", "micafungin", "amphotericin_b")
    n_control: int = 2
    chamber_capacity_cells: int = 40
    chamber_size_um: float = 320.0
    n_frames: int = 16          # 时序帧数
    interval_min: float = 15.0  # 采样间隔 → 16×15min = 4h
    pixels_per_um: float = 1.2  # 成像分辨率规格（384px 视野）
    incubation_c: float = 35.0

    def chambers(self) -> List[ChamberSpec]:
        specs: List[ChamberSpec] = []
        row = 0
        for d in self.drugs:
            for col, c in enumerate(DEFAULT_LADDER[d]):
                tag = {"fluconazole": "FLU", "micafungin": "MICA", "amphotericin_b": "AMB"}[d]
                specs.append(ChamberSpec(f"{tag}-{c:g}", d, float(c), row, col))
            row += 1
        for k in range(self.n_control):
            specs.append(ChamberSpec(f"CTRL-{k+1}", "control", 0.0, row, k))
        return specs

    def to_json(self) -> str:
        d = {
            "chip_type": self.chip_type,
            "drugs": list(self.drugs),
            "n_chambers": len(self.chambers()),
            "imaging": {"n_frames": self.n_frames, "interval_min": self.interval_min,
                        "pixels_per_um": self.pixels_per_um},
            "incubation_c": self.incubation_c,
            "chambers": [asdict(s) for s in self.chambers()],
        }
        return json.dumps(d, ensure_ascii=False, indent=2)


def load_layout(path: str) -> ChipLayout:
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    lay = ChipLayout(drugs=tuple(d["drugs"]))
    lay.n_frames = d["imaging"]["n_frames"]
    lay.interval_min = d["imaging"]["interval_min"]
    lay.pixels_per_um = d["imaging"]["pixels_per_um"]
    return lay
