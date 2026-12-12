# -*- coding: utf-8 -*-
"""
INSTR-DT 仪器数字样机平台后端（端口 8002）

启动：cd instr_afst && python -X utf8 webapp/app.py → http://127.0.0.1:8002
API：
  GET /api/droplet/step?nozzle_depth=60&factor=2.2        阶梯乳化液滴估算
  GET /api/droplet/ff?orifice=60&depth=60&qd=40&qc=160    流动聚焦估算
  GET /api/droplet/curve?type=step|ff                     参数扫描曲线
  POST /api/flow       压力→流量换算
  GET /api/poisson?cells=20&vol=0.5                       接种浓度计算+分布
  GET /api/chip/layout   锚定阵列布局
  GET /api/chip/mask     掩模参数草案（代工前需硬件审核）
  GET /api/chip/layoutv2 layout.json v2 骨架下载
  GET /api/workflow      整机时序
  GET /api/bom           P1 采购追踪
"""
from __future__ import annotations

import json
import os
import sys

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from dt.core import (ChipDesign, DropletEstimate, INTERFACIAL_TENSION,  # noqa: E402
                     VISCOSITY, channel_resistance, droplet_flow_focusing,
                     droplet_step_emulsification, instrument_workflow,
                     poisson_loading, pressure_to_flow, ulh_from_m3s)

app = FastAPI(title="INSTR-DT 仪器数字样机平台", version="v0.1",
              description="配套仪器的数字样机：液滴/压力计算、芯片布局与掩模参数、整机时序")


@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    """核心模型参数错误统一映射为 422，而不是服务器 500 或非物理 200。"""
    return JSONResponse(status_code=422, content={"detail": str(exc)})


def _de(d: DropletEstimate):
    return {"diameter_um": round(d.diameter_um, 1), "volume_nL": round(d.volume_nL, 4),
            "regime": d.regime, "notes": d.notes}


@app.get("/api/droplet/step")
def droplet_step(nozzle_depth: float = 60.0, factor: float = 2.2):
    return _de(droplet_step_emulsification(nozzle_depth, factor))


@app.get("/api/droplet/ff")
def droplet_ff(orifice: float = 60.0, depth: float = 60.0,
               qd: float = 40.0, qc: float = 160.0, phase: str = "RPMI"):
    return _de(droplet_flow_focusing(orifice, depth, qd, qc, phase))


@app.get("/api/droplet/curve")
def droplet_curve(type: str = "ff", phase: str = "RPMI"):
    """阶梯尺寸系数扫描或流动聚焦流量比扫描。"""
    xs, ys = [], []
    if type == "step":
        for i in range(20):
            factor = 1.6 + i * (3.0 - 1.6) / 19.0
            d = droplet_step_emulsification(60.0, factor)
            xs.append(round(factor, 3))
            ys.append(round(d.diameter_um, 1))
        return {"type": "step_emulsification", "size_factor": xs, "diameter_um": ys}
    if type != "ff":
        raise ValueError("type 必须是 'step' 或 'ff'")
    for i in range(20):
        ratio = 0.05 + i * 0.05
        qc = 160.0
        d = droplet_flow_focusing(60.0, 60.0, ratio * qc, qc, phase)
        xs.append(round(ratio, 2))
        ys.append(round(d.diameter_um, 1))
    return {"type": "flow_focusing", "Qd/Qc": xs, "diameter_um": ys}


class FlowRequest(BaseModel):
    """压力→流量（矩形通道 Hagen-Poiseuille）"""
    pressure_mbar: float = 50.0
    channel_L_mm: float = 30.0
    channel_w_um: float = 120.0
    channel_h_um: float = 60.0
    phase: str = "RPMI"


@app.post("/api/flow")
def flow(req: FlowRequest):
    if req.phase not in VISCOSITY:
        raise ValueError(f"phase 必须是 {sorted(VISCOSITY)}")
    mu = VISCOSITY[req.phase]
    w_m = req.channel_w_um * 1e-6
    h_m = req.channel_h_um * 1e-6
    q = pressure_to_flow(req.pressure_mbar * 100.0, mu,
                         req.channel_L_mm / 1000.0, w_m, h_m)
    r = channel_resistance(mu, req.channel_L_mm / 1000.0, w_m, h_m)
    velocity_m_s = q / (w_m * h_m)
    hydraulic_diameter_m = 2.0 * w_m * h_m / (w_m + h_m)
    reynolds = 1000.0 * abs(velocity_m_s) * hydraulic_diameter_m / mu
    if reynolds < 1:
        regime_note = f"层流工程估算（Re≈{reynolds:.3g}，按水近似密度 1000 kg/m³）"
    elif reynolds < 100:
        regime_note = f"层流工程估算（Re≈{reynolds:.3g}，不属于 Re<<1；按水近似密度 1000 kg/m³）"
    else:
        regime_note = f"流态需结合通道与实测复核（Re≈{reynolds:.3g}，按水近似密度 1000 kg/m³）"
    return {"flow_uL_per_h": round(ulh_from_m3s(q), 2),
            "resistance_Pa_s_per_m3": f"{r:.3e}",
            "velocity_mm_per_s": round(velocity_m_s * 1000, 3),
            "reynolds_number": round(reynolds, 6),
            "regime_note": regime_note}


@app.get("/api/poisson")
def poisson(cells: float = 20.0, vol: float = 0.5):
    return poisson_loading(cells, vol)


@app.get("/api/chip/layout")
def chip_layout():
    cd = ChipDesign()
    lay = cd.array_layout()
    return {**lay, "fill_time_min": round(cd.fill_time_min(), 1),
            "anchor_d_um": cd.anchor_d, "anchor_depth_um": cd.anchor_depth,
            "pitch_um": cd.anchor_pitch}


@app.get("/api/chip/mask")
def chip_mask():
    return {"mask_parameters": ChipDesign().mask_parameters()}


@app.get("/api/chip/layoutv2")
def chip_layoutv2():
    return PlainTextResponse(ChipDesign().layout_json_v2(), media_type="application/json")


@app.get("/api/workflow")
def workflow():
    return {"steps": instrument_workflow(),
            "total_min": max(s["start_min"] + s["dur_min"] for s in instrument_workflow()),
            "timing_status": "pending_scientific_confirmation",
            "timing_note": "16 帧×15min 的首帧/末帧定义待确认；若首帧为 t=0，首尾跨度为 225min，而当前 240min 为名义流程时长"}


# P1 采购追踪（对应 P1采购清单.md 核减版）
BOM = {
    "batches": [
        {"batch": "第1批·液滴验证", "status": "待采购", "items": [
            {"name": "现成通用液滴芯片×6", "cost": "¥3k–9k", "channel": "含光微纳/华熔"},
            {"name": "兰格双通道注射泵×2", "cost": "¥3k–8k", "channel": "淘宝官方店"},
            {"name": "HFE-7500氟化油 250mL", "cost": "¥1k–3k", "channel": "现货渠道"},
            {"name": "RAN 008氟表面活性剂 5mL", "cost": "¥2k–4k", "channel": "进口代理"},
            {"name": "白念菌株", "cost": "¥0", "channel": "✅校内菌种库"}]},
        {"batch": "第2批·定制芯片+模块", "status": "待采购", "items": [
            {"name": "定制掩模+SU8模具+PDMS×30", "cost": "¥8k–15k", "channel": "含光微纳"},
            {"name": "米卡芬净标准品", "cost": "¥1k–3k", "channel": "中检院/MCE"},
            {"name": "人AB血清 100mL", "cost": "¥0.5k–1.5k", "channel": "康乃格/慧嘉"},
            {"name": "Polymorphprep PMN分离液", "cost": "¥1k–2k", "channel": "达科为"},
            {"name": "血培养瓶+阳性瓶样本", "cost": "¥0", "channel": "⚠️附属医院合作"}]},
        {"batch": "视数据决定", "status": "暂缓", "items": [
            {"name": "载物台加热器", "cost": "¥3k–8k", "channel": "国产"}]}],
    "budget_note": "核减后合计 ≈ ¥2.5–4 万",
}


@app.get("/api/bom")
def bom():
    return BOM


STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", __import__("fastapi.staticfiles", fromlist=["StaticFiles"]).StaticFiles(
    directory=STATIC_DIR), name="static")

if __name__ == "__main__":
    import uvicorn
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("INSTR-DT 仪器数字样机平台: http://127.0.0.1:8002 （Ctrl+C 退出）")
    uvicorn.run(app, host="127.0.0.1", port=8002, log_level="warning")
