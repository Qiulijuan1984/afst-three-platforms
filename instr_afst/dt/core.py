# -*- coding: utf-8 -*-
"""
INSTR-DT 仪器数字样机核心（配套仪器的数字孪生）

  1. fluidics   气路/液滴物理计算：矩形通道流阻→压力流量换算、
                阶梯乳化/流动聚焦液滴尺寸模型、泊松接种计算
  2. chipdesign 芯片布局生成：锚定阵列排布、储库容积、掩模参数草案（代工前需硬件审核）
  3. workflow   整机时序仿真：上机→液滴生成→阵列捕获→16轮扫描→报告

物理模型为工程近似（已标注标定项），P1 实验数据到位后逐一标定。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Dict, List

# ---------------------------------------------------------------------------
# 1. 流体物理
# ---------------------------------------------------------------------------

# 典型物性（35°C）
VISCOSITY = {
    "RPMI": 0.00075,        # Pa·s（水近似）
    "serum50": 0.0011,
    "serum100": 0.0016,
    "HFE7500": 0.00124,     # Pa·s
}
INTERFACIAL_TENSION = {
    "RPMI-HFE": 0.052,      # N/m（含水相+1.5%表面活性剂的典型值）
    "serum100-HFE": 0.026,  # 血清蛋白显著降低界面张力
}


def _finite(name: str, value: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是有限数值") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} 必须是有限数值")
    return value


def _positive(name: str, value: float) -> float:
    value = _finite(name, value)
    if value <= 0:
        raise ValueError(f"{name} 必须 > 0")
    return value


def channel_resistance(mu: float, L_m: float, w_m: float, h_m: float) -> float:
    """矩形微通道流阻（w>=h，Whitehouse 近似）Pa·s/m³。"""
    mu = _positive("mu", mu)
    L = _positive("L_m", L_m)
    w = _positive("w_m", w_m)
    h = _positive("h_m", h_m)
    if w < h:
        raise ValueError("该 Whitehouse 近似要求 w_m >= h_m；请先确认通道几何定义")
    denominator = 1.0 - 0.63 * (h / w)
    if denominator <= 0:
        raise ValueError("通道几何导致经验公式分母非正")
    return 12.0 * mu * L / (w * h ** 3 * denominator)


def pressure_to_flow(dp_Pa: float, mu: float, L_m: float, w_m: float, h_m: float) -> float:
    """压差→体积流量 m³/s；允许负压差表示反向流动。"""
    dp_Pa = _finite("dp_Pa", dp_Pa)
    return dp_Pa / channel_resistance(mu, L_m, w_m, h_m)


def ulh_from_m3s(q: float) -> float:
    return _finite("q", q) * 1e9 * 3600.0


@dataclass
class DropletEstimate:
    diameter_um: float
    volume_nL: float
    regime: str
    notes: List[str] = field(default_factory=list)


def droplet_step_emulsification(nozzle_depth_um: float = 60.0,
                                size_factor: float = 2.2) -> DropletEstimate:
    """阶梯乳化：液滴直径 ≈ (1.6–3)× 阶梯深度，对流量/压力波动不敏感（仪器化友好）。
    size_factor 需 P1 实测标定（文献典型 2.0–2.5）。"""
    nozzle_depth_um = _positive("nozzle_depth_um", nozzle_depth_um)
    size_factor = _positive("size_factor", size_factor)
    d = size_factor * nozzle_depth_um
    vol_nL = math.pi / 6.0 * (d / 1000.0) ** 3 * 1e3  # µm³→nL
    return DropletEstimate(d, vol_nL, "阶梯乳化",
                           [f"D ≈ {size_factor}×阶梯深度（待实测标定 factor）",
                            "单分散性设计目标 CV<5%（尚无随包实测数据）"])


def droplet_flow_focusing(orifice_w_um: float = 60.0, depth_um: float = 60.0,
                          q_disp_ulh: float = 40.0, q_cont_ulh: float = 160.0,
                          phase: str = "RPMI") -> DropletEstimate:
    """流动聚焦（挤压/滴落区工程近似，Garstecki 型标度）：
    液滴长度 ≈ 出口宽 ×(1 + 2·Qd/Qc)，按通道深换算等效球径。需标定。"""
    orifice_w_um = _positive("orifice_w_um", orifice_w_um)
    depth_um = _positive("depth_um", depth_um)
    q_disp_ulh = _positive("q_disp_ulh", q_disp_ulh)
    q_cont_ulh = _positive("q_cont_ulh", q_cont_ulh)
    phase_key = f"{phase}-HFE"
    if phase_key not in INTERFACIAL_TENSION:
        supported = sorted(k.removesuffix("-HFE") for k in INTERFACIAL_TENSION)
        raise ValueError(f"phase 必须是 {supported}")
    ratio = q_disp_ulh / q_cont_ulh
    L_um = orifice_w_um * (1.0 + 2.0 * ratio)
    # 等体积球：V = L × w × h（塞状）→ 球径
    vol_um3 = L_um * orifice_w_um * depth_um
    d = (6.0 * vol_um3 / math.pi) ** (1 / 3.0)
    vol_nL = vol_um3 * 1e-9 * 1e3
    gamma = INTERFACIAL_TENSION[phase_key]
    mu_c = VISCOSITY["HFE7500"]
    U = (q_cont_ulh / 3600.0 / 1e9) / ((orifice_w_um * 1e-6) * (depth_um * 1e-6))
    Ca = mu_c * U / gamma
    return DropletEstimate(d, vol_nL, "流动聚焦",
                           [f"Qd/Qc={ratio:.2f}，毛细管数 Ca={Ca:.4f}",
                            "挤压区近似 L=w(1+2·Qd/Qc)，需标定"])


def poisson_loading(target_cells: float = 20.0, droplet_vol_nL: float = 0.5):
    """给定目标每滴细胞数 → 需要的菌液浓度；并给出泊松分布（k=0..kmax）"""
    lam = _finite("target_cells", target_cells)
    if lam < 0:
        raise ValueError("target_cells 必须 >= 0")
    droplet_vol_nL = _positive("droplet_vol_nL", droplet_vol_nL)
    conc_cfuml = lam / (droplet_vol_nL * 1e-6)      # nL→mL
    dist = {str(k): math.exp(-lam) * lam ** k / math.factorial(k)
            for k in range(0, min(int(lam * 3), 60) + 1)}
    return {"lambda": lam, "required_conc_CFU_per_mL": conc_cfuml,
            "p_empty": math.exp(-lam), "distribution": dist,
            "distribution_sum": math.fsum(dist.values()),
            "distribution_note": "分布列仅显示 k=0..min(int(3λ),60)，不是对缺失尾部的归一化"}


# ---------------------------------------------------------------------------
# 2. 芯片布局与掩模参数
# ---------------------------------------------------------------------------

@dataclass
class ChipDesign:
    # 通道/结构（µm）
    main_channel_w: float = 120.0
    main_channel_h: float = 60.0
    nozzle_depth: float = 60.0
    anchor_d: float = 160.0     # 锚坑口径（≥ 液滴直径）
    anchor_depth: float = 135.0
    anchor_pitch: float = 420.0
    n_anchors: int = 62          # 31 微室 × 2 复孔
    # 储库（µL）
    reservoir_drug_ul: float = 12.0
    reservoir_sample_ul: float = 200.0
    reservoir_oil_ul: float = 1200.0

    def array_layout(self) -> Dict:
        cols = 8
        rows = math.ceil(self.n_anchors / cols)
        w_mm = cols * self.anchor_pitch / 1000.0 + 2.0
        h_mm = rows * self.anchor_pitch / 1000.0 + 2.0
        anchors = [{"id": f"A{i+1:02d}", "row": i // cols, "col": i % cols,
                    "x_mm": 1.0 + (i % cols) * self.anchor_pitch / 1000.0,
                    "y_mm": 1.0 + (i // cols) * self.anchor_pitch / 1000.0}
                   for i in range(self.n_anchors)]
        return {"rows": rows, "cols": cols, "array_w_mm": w_mm, "array_h_mm": h_mm,
                "anchors": anchors}

    def mask_parameters(self) -> List[Dict]:
        """两层 SU8 掩模参数草案（代工前需硬件审核）"""
        lay = self.array_layout()
        return [
            {"层": "L1 通道层", "厚度_um": self.main_channel_h,
             "结构": f"主通道 {self.main_channel_w:g}×{self.main_channel_h:g}µm；"
                     f"阶梯乳化喷口 深{self.nozzle_depth:g}µm；连接储库汇流网络"},
            {"层": "L2 锚坑层", "厚度_um": self.anchor_depth,
             "结构": f"锚坑 口径Ø{self.anchor_d:g}µm 深{self.anchor_depth:g}µm，"
                     f"间距 {self.anchor_pitch:g}µm，{lay['rows']}×{lay['cols']} 阵列"
                     f"（共{self.n_anchors}位）"},
            {"层": "储库层（键合后）", "厚度_um": "—",
             "结构": f"药物储库 {self.reservoir_drug_ul:g}µL×30、样本池 "
                     f"{self.reservoir_sample_ul:g}µL、油库 {self.reservoir_oil_ul:g}µL，"
                     f"阳极键合玻璃盖片 0.7mm"},
            {"层": "总尺度", "厚度_um": "—",
             "结构": f"阵列区 {lay['array_w_mm']:.1f}×{lay['array_h_mm']:.1f}mm，"
                     f"整芯片约 25×35mm（载玻片级）"},
        ]

    def fill_time_min(self, q_oil_ulh: float = 120.0) -> float:
        """阵列灌注时间估算：阵列+管路死体积/总流量"""
        lay = self.array_layout()
        anchor_vol_ul = self.n_anchors * (math.pi / 6.0) * ((self.anchor_d / 1000.0) ** 3) * 1e3 / 1e3
        channel_ul = 4.0   # 管路汇流网络近似 4µL
        return (anchor_vol_ul + channel_ul) / q_oil_ulh * 60.0

    def layout_json_v2(self, drugs=("fluconazole", "micafungin", "amphotericin_b")) -> str:
        """生成 DATA_SPEC v2 骨架；未决硬件设计差异必须随文件显式披露。"""
        chambers = []
        idx = 0
        for d in drugs:
            for c in [128 / (2 ** k) for k in range(10)]:
                tag = {"fluconazole": "FLU", "micafungin": "MICA",
                       "amphotericin_b": "AMB"}[d]
                chambers.append({"chamber_id": f"{tag}-{c:g}", "drug": d, "conc": c,
                                 "anchor_id": f"A{idx+1:02d}"})
                idx += 1
        chambers.append({"chamber_id": "CTRL-1", "drug": "control", "conc": 0,
                         "anchor_id": f"A{idx+1:02d}"})
        chambers.append({"chamber_id": "CTRL-2", "drug": "control", "conc": 0,
                         "anchor_id": f"A{idx+2:02d}"})
        step_volume_pL = droplet_step_emulsification(self.nozzle_depth).volume_nL * 1000.0
        warnings = [
            "默认药物阶梯、微室数量和复孔映射尚未与 MK 默认卡匣统一，需硬件/科研负责人确认",
            "16 帧×15min 的首帧与末帧定义待确认；本文件不改变现有时序参数",
        ]
        if not math.isclose(step_volume_pL, 500.0, rel_tol=1e-9):
            warnings.append(
                f"布局 droplet_volume_pL=500，但默认阶梯乳化估算为 {step_volume_pL:.4f} pL；两者待统一")
        return json.dumps({
            "chip_type": "MK-AFST-cartridge-v1",
            "droplet_volume_pL": 500,
            "oil_phase": "HFE-7500 + 1.5% PEG-PFPE",
            "imaging": {"n_frames": 16, "interval_min": 15, "pixels_per_um": 1.2,
                        "modality": "brightfield"},
            "compatibility": {
                "status": "pending_scientific_confirmation",
                "schema": "DATA_SPEC external-layout skeleton",
                "nominal_step_volume_pL": round(step_volume_pL, 4),
                "warnings": warnings,
            },
            "chambers": chambers}, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# 3. 整机时序仿真
# ---------------------------------------------------------------------------

def instrument_workflow(sample_id: str = "CARTRIDGE-001") -> List[Dict]:
    """整机工作流时序（分钟）"""
    steps = [
        {"phase": "扫码识别/自检", "start_min": 0.0, "dur_min": 1.0, "auto": True},
        {"phase": "储库水化+样本充填", "start_min": 1.0, "dur_min": 3.0, "auto": True},
        {"phase": "阶梯乳化液滴生成", "start_min": 4.0, "dur_min": 2.0, "auto": True},
        {"phase": "阵列捕获+静止稳定", "start_min": 6.0, "dur_min": 4.0, "auto": True},
        {"phase": "16轮×15min 扫描成像", "start_min": 10.0, "dur_min": 240.0, "auto": True},
        {"phase": "2h 早期预读报告", "start_min": 130.0, "dur_min": 0.5, "auto": True},
        {"phase": "4h 终读+机制识别", "start_min": 250.0, "dur_min": 1.0, "auto": True},
        {"phase": "报告/打印/LIS", "start_min": 251.0, "dur_min": 1.0, "auto": True},
    ]
    return steps
