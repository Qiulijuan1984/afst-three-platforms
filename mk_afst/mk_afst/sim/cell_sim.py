# -*- coding: utf-8 -*-
"""
单细胞真菌药物响应仿真器（数字孪生核心）

建模对象：念珠菌属（C. albicans / C. auris）出芽酵母，在微室中受抗真菌药物
浓度作用下的单细胞生长、出芽、分裂、应激形态学与死亡过程。

药物作用模型（对数生长期比生长速率）：
    mu(c) = mu0 * (1 - Imax * c^h / (c^h + MIC50^h))
    - 唑类/棘白菌素：fungistatic（抑制分裂与体积增长，细胞存活）
    - 两性霉素B：fungicidal（c >= MIC 后按帧概率死亡 → ghost → 消失）

机制特异性形态动力学签名（mechanism 分类器的物理依据）：
    WT            : 亚MIC轻度应激，>=MIC 出芽停滞
    ERG11_mut     : 全曲线右移，亚MIC无应激（平滑）
    ERG11_overexp : 中度右移，轻度应激形态
    efflux_CDR    : 亚MIC先抑后扬（泵诱导 60min 后恢复）→ recovery 信号
    FKS_mut       : 棘白菌素右移；WT 在棘白 >=MIC 出芽失败+母细胞肿胀
    MDR           : 多药右移（唑+棘白）
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

# ----------------------------------------------------------------------------
# 菌株与药物定义
# ----------------------------------------------------------------------------

DRUGS = ("fluconazole", "micafungin", "amphotericin_b")

DRUG_CLASS = {
    "fluconazole": "azole",          # 抑菌：麦角固醇合成抑制
    "micafungin": "echinocandin",    # 抑菌：β-葡聚糖合成抑制 → 出芽失败/肿胀
    "amphotericin_b": "polyene",     # 杀菌：膜穿孔 → ghost
}

# 各机制的表型 MIC 谱 (µg/mL)，参考 CLSI 流行病学 cutoff 附近量级设定
MECHANISM_MIC = {
    "WT":            {"fluconazole": 0.5,   "micafungin": 0.03, "amphotericin_b": 0.5},
    "ERG11_mut":     {"fluconazole": 64.0,  "micafungin": 0.03, "amphotericin_b": 0.5},
    "ERG11_overexp": {"fluconazole": 4.0,   "micafungin": 0.03, "amphotericin_b": 1.0},
    "efflux_CDR":    {"fluconazole": 16.0,  "micafungin": 0.06, "amphotericin_b": 0.5},
    "FKS_mut":       {"fluconazole": 1.0,   "micafungin": 4.0,  "amphotericin_b": 0.5},
    "MDR":           {"fluconazole": 64.0,  "micafungin": 8.0,  "amphotericin_b": 2.0},
}

SPECIES = ("C_albicans", "C_auris")

# ---------------------------------------------------------------------------
# 菌株生长预设（快生长念珠菌 vs 慢生长隐球菌；曲霉菌丝模式见路线图）
# ---------------------------------------------------------------------------
GROWTH_PRESETS = {
    # 倍增 ~100 min：4h ≈ 2.4 代
    "candida": {"cycle_min": 100.0, "interval_min": 15.0, "n_frames": 16,
                "incubation_c": 35.0, "cell_r_um": 2.6,
                "note": "白念/耳念：快生长，4h 检测窗"},
    # 新生隐球菌：倍增 ~180-240 min（37°C 更快），16h ≈ 4-5 代；
    # 荚膜使明场轮廓更厚（渲染 halo 加强）
    "cryptococcus": {"cycle_min": 200.0, "interval_min": 30.0, "n_frames": 32,
                     "incubation_c": 37.0, "cell_r_um": 3.2,
                     "note": "隐球菌：慢生长，16h 检测窗 vs 传统 48-72h"},
}
# 隐球菌典型 MIC 偏高（氟康唑 ECV 8-16），机制体系沿用唑类/两性模型
SLOW_GROWTH_MIC = {
    "WT":            {"fluconazole": 4.0, "micafungin": 4.0, "amphotericin_b": 0.5},
    "ERG11_mut":     {"fluconazole": 64.0, "micafungin": 4.0, "amphotericin_b": 1.0},
    "ERG11_overexp": {"fluconazole": 8.0, "micafungin": 4.0, "amphotericin_b": 0.5},
    "efflux_CDR":    {"fluconazole": 32.0, "micafungin": 8.0, "amphotericin_b": 0.5},
    "FKS_mut":       {"fluconazole": 4.0, "micafungin": 16.0, "amphotericin_b": 1.0},
    "MDR":           {"fluconazole": 64.0, "micafungin": 32.0, "amphotericin_b": 2.0},
}


@dataclass
class Strain:
    """一个临床分离株 = 物种 + 耐药机制（真值 MIC 由机制决定 + 对数正态抖动）"""
    strain_id: str
    species: str
    mechanism: str = "WT"
    seed: int = 0
    growth: str = "candida"          # candida | cryptococcus

    def mic_profile(self) -> Dict[str, float]:
        rng = np.random.default_rng(self.seed)
        base = dict(MECHANISM_MIC[self.mechanism] if self.growth == "candida"
                    else SLOW_GROWTH_MIC[self.mechanism])
        # 同机制株间 1 个稀释度内的生物学变异
        for k in base:
            base[k] = float(base[k] * 2.0 ** rng.integers(-1, 2))
        return base

    def preset(self) -> Dict:
        return GROWTH_PRESETS[self.growth]


# ----------------------------------------------------------------------------
# 单细胞状态与微室仿真
# ----------------------------------------------------------------------------

@dataclass
class Cell:
    cid: int
    x: float
    y: float
    r_major: float          # µm, 长轴半径
    r_minor: float          # µm, 短轴半径
    angle: float            # 弧度
    cycle_progress: float   # 当前分裂周期进度 [0,1)
    alive: bool = True
    ghost: int = 0          # 死后残影剩余帧数
    mother: Optional[int] = None
    abnormal: bool = False  # 应激畸形（供成像渲染）

    @property
    def area(self) -> float:
        return math.pi * self.r_major * self.r_minor

    @property
    def aspect(self) -> float:
        return self.r_major / max(self.r_minor, 1e-6)


@dataclass
class ChamberResult:
    """一个微室（药物×浓度）的仿真输出"""
    drug: str
    conc: float                       # µg/mL, 0 = 生长对照
    n_frames: int
    interval_min: int
    cells_per_frame: List[List[Cell]] = field(default_factory=list)
    true_mic: float = 0.0             # 该菌株对该药的真值 MIC（仅仿真模式）


class ChamberSimulator:
    """微室级仿真：给定菌株表型 MIC 与药物浓度，演化单细胞群体"""

    def __init__(self, phenotype_mic: Dict[str, float], rng: np.random.Generator,
                 n_cells: int = 24, cycle_min: float = 100.0,
                 mu0_per_h: float = None, imax: float = 0.95, hill: float = 1.5,
                 cell_r_um: float = 2.6):
        self.mic = phenotype_mic
        self.rng = rng
        self.n_cells = n_cells
        self.cycle_min = cycle_min
        # 控制组 4h 约 2.4 次倍增：mu0 = ln2 / (cycle/60)
        self.mu0 = mu0_per_h or (math.log(2.0) / (cycle_min / 60.0))
        self.imax = imax
        self.hill = hill
        self.cell_r_um = cell_r_um
        self._next_cid = 0
        self._frame = 0

    # ---------- 药物响应 ----------

    def effect(self, drug: str, conc: float) -> float:
        """0~1 抑制效应，c=MIC50 时 =0.5"""
        if conc <= 0 or drug not in self.mic:
            return 0.0
        m = self.mic[drug]
        return (conc ** self.hill) / (conc ** self.hill + m ** self.hill)

    # ---------- 微室初始化 ----------

    def init_chamber(self, width_um: float = 320.0, height_um: float = 320.0) -> List[Cell]:
        cells: List[Cell] = []
        for _ in range(self.n_cells):
            r_major = float(self.rng.normal(self.cell_r_um, self.cell_r_um * 0.1))
            r_minor = r_major / self.rng.uniform(1.05, 1.35)
            placed = False
            for _try in range(200):
                x = self.rng.uniform(r_major * 2, width_um - r_major * 2)
                y = self.rng.uniform(r_major * 2, height_um - r_major * 2)
                if all(math.hypot(x - c.x, y - c.y) > 1.15 * (r_major + c.r_major) for c in cells):
                    placed = True
                    break
            if not placed:
                continue
            self._next_cid += 1
            cells.append(Cell(cid=self._next_cid, x=x, y=y, r_major=r_major,
                              r_minor=r_minor, angle=float(self.rng.uniform(0, math.pi)),
                              cycle_progress=float(self.rng.uniform(0, 1))))
        return cells

    # ---------- 每帧演化 ----------

    def step(self, cells: List[Cell], drug: str, conc: float, dt_min: float,
             mech: str = "WT") -> List[Cell]:
        """推进一帧（dt_min 分钟），返回新细胞列表（含分裂后代）"""
        self._frame += 1
        eff = self.effect(drug, conc)
        dcls = DRUG_CLASS.get(drug, "azole")
        new_cells: List[Cell] = []
        survivors: List[Cell] = []

        for c in cells:
            if not c.alive:
                if c.ghost > 0:
                    c.ghost -= 1
                    if c.ghost > 0:
                        survivors.append(c)
                continue

            # --- 死亡过程（两性霉素，杀菌） ---
            if dcls == "polyene" and eff >= 0.5:
                if self.rng.random() < 0.25 * eff:
                    c.alive, c.ghost = False, 3
                    survivors.append(c)
                    continue

            # --- 比生长速率（含外排泵先抑后扬签名） ---
            mu = self.mu0 * (1.0 - self.imax * eff)
            if mech == "efflux_CDR" and drug == "fluconazole" and 0.0 < eff < 0.6:
                # 泵诱导：前 60 分钟深度抑制（泵未诱导），之后恢复近全速（泵外排起效）
                t_h = self._frame * dt_min / 60.0
                if t_h < 1.0:
                    mu *= 0.30
                else:
                    mu = min(mu, self.mu0 * 0.97)

            # --- 应激畸形（亚MIC唑类应激 / WT 特征） ---
            if 0.25 <= eff < 0.5 and self.rng.random() < 0.05:
                c.abnormal = True

            # --- 体积增长 vs 停滞 ---
            ech_stalled = (dcls == "echinocandin" and eff >= 0.5)
            if ech_stalled and mech != "FKS_mut":
                # β-葡聚糖合成抑制：出芽失败 + 母细胞缓慢肿胀（FKS 突变株不出现）
                c.r_major *= 1.0 + 0.015 * dt_min / 15.0
                c.r_minor *= 1.0 + 0.009 * dt_min / 15.0
                c.abnormal = True
            else:
                grow = math.exp(mu * dt_min / 60.0 * 0.5)   # 体积增长与周期进度耦合
                c.r_major *= grow
                c.r_minor *= grow

            # --- 分裂周期 ---
            cycle_eff = self.cycle_min * (self.mu0 / max(mu, 1e-6))
            c.cycle_progress += dt_min / cycle_eff
            if c.cycle_progress >= 1.0 and not ech_stalled and eff < 0.6:
                c.cycle_progress = 0.0
                # 母女分离：母 62% 面积 + 新芽 38%
                k_m = math.sqrt(0.62)
                k_b = math.sqrt(0.38)
                bud_angle = self.rng.uniform(0, 2 * math.pi)
                bx = c.x + (c.r_major + c.r_major * k_b * 0.8) * math.cos(bud_angle)
                by = c.y + (c.r_major + c.r_major * k_b * 0.8) * math.sin(bud_angle)
                self._next_cid += 1
                bud = Cell(cid=self._next_cid, x=bx, y=by,
                           r_major=c.r_major * k_b, r_minor=c.r_minor * k_b,
                           angle=c.angle, cycle_progress=0.0, mother=c.cid)
                c.r_major *= k_m
                c.r_minor *= k_m
                new_cells.append(bud)

            # --- 轻微随机漂移 + 互斥 ---
            c.x += self.rng.normal(0, 0.15)
            c.y += self.rng.normal(0, 0.15)
            survivors.append(c)

        allc = survivors + new_cells
        self._repulse(allc)
        return allc

    @staticmethod
    def _repulse(cells: List[Cell], width_um: float = 320.0, height_um: float = 320.0):
        """软球互斥，避免重叠；限制在微室内"""
        n = len(cells)
        for i in range(n):
            a = cells[i]
            for j in range(i + 1, n):
                b = cells[j]
                dx, dy = b.x - a.x, b.y - a.y
                d = math.hypot(dx, dy)
                rmin = 0.92 * (a.r_major + b.r_major)
                if 0 < d < rmin:
                    push = (rmin - d) * 0.5
                    ux, uy = dx / d, dy / d
                    a.x -= push * ux; a.y -= push * uy
                    b.x += push * ux; b.y += push * uy
            a.x = min(max(a.x, a.r_major), width_um - a.r_major)
            a.y = min(max(a.y, a.r_minor), height_um - a.r_minor)

    # ---------- 完整微室时序 ----------

    def run(self, drug: str, conc: float, n_frames: int, interval_min: float,
            mech: str, true_mic: float, width_um: float = 320.0,
            height_um: float = 320.0) -> ChamberResult:
        self._frame = 0
        cells = self.init_chamber(width_um, height_um)
        res = ChamberResult(drug=drug, conc=conc, n_frames=n_frames,
                            interval_min=int(interval_min), true_mic=true_mic)
        res.cells_per_frame.append([c for c in cells])
        for _ in range(n_frames - 1):
            cells = self.step(cells, drug, conc, interval_min, mech)
            res.cells_per_frame.append([c for c in cells])
        return res
