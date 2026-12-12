# -*- coding: utf-8 -*-
"""
HM-AFST 宿主模拟药敏平台后端

启动：cd hm_afst && python -X utf8 webapp/app.py → http://127.0.0.1:8001
API：POST /api/panel（提交检测）| GET /api/panel/{sid} | GET /api/panels | GET /docs
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
from datetime import datetime
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MK_ROOT = os.path.join(os.path.dirname(REPO_ROOT), "mk_afst")
for p in (REPO_ROOT, MK_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

RUNS_DIR = os.path.join(REPO_ROOT, "runs")
os.makedirs(RUNS_DIR, exist_ok=True)
MECHANISMS = ["WT", "ERG11_mut", "ERG11_overexp", "efflux_CDR", "FKS_mut", "MDR"]


class PanelRequest(BaseModel):
    """模块级 Pydantic 模型（FastAPI 要求）"""
    mechanism: str = Field("WT")
    seed: int = Field(42)
    weight_kg: float = Field(70.0, gt=0)
    module: Literal["all", "serum", "pk", "immune"] = "all"


TASKS: dict = {}
LOCK = threading.Lock()


def _run_panel_task(sid: str, req: PanelRequest):
    try:
        from mk_afst.sim.cell_sim import Strain
        from hm_afst.analyze import (HostPanelResult, immune_analysis,
                                     pk_dynamic_analysis, serum_shift_analysis)
        from hm_afst.hostsim import Regimen
        from hm_afst.report import save_report
        strain = Strain("HM", "C_albicans", req.mechanism, seed=req.seed)
        truth = strain.mic_profile()
        serum, ssi, flags = {}, {}, []
        pk, immune = {}, {}
        if req.module in ("all", "serum"):
            serum, ssi, flags = serum_shift_analysis(truth, seed=req.seed)
        if req.module in ("all", "pk"):
            regimens = {
                "fluconazole": Regimen("fluconazole",
                                       400 if truth["fluconazole"] < 16 else 800,
                                       weight_kg=req.weight_kg),
                "micafungin": Regimen("micafungin", 100, weight_kg=req.weight_kg),
                "amphotericin_b": Regimen("amphotericin_b", 3.0 * req.weight_kg,
                                          weight_kg=req.weight_kg),
            }
            pk = pk_dynamic_analysis(truth, regimens, seed=req.seed)
        if req.module in ("all", "immune"):
            immune = immune_analysis(truth, seed=req.seed)
        r = HostPanelResult(sample_id=sid, species="C_albicans",
                            mechanism=req.mechanism, truth_mic=truth,
                            serum=serum, shift_index=ssi, risk_flags=flags,
                            pk=pk, immune=immune)
        save_report(r, os.path.join(RUNS_DIR, sid))
        with LOCK:
            TASKS[sid]["status"] = "done"
    except Exception as e:
        with LOCK:
            TASKS[sid].update(status="error", error=f"{type(e).__name__}: {e}")


app = FastAPI(title="HM-AFST 宿主模拟药敏平台", version="v0.1",
              description="血清基质/动态PK/免疫共培养三模块宿主模拟药敏（科研原型，仿真数据）")


@app.post("/api/panel")
def create_panel(req: PanelRequest):
    if req.mechanism not in MECHANISMS:
        raise HTTPException(400, f"mechanism 必须是 {MECHANISMS}")
    sid = f"HMW-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{req.mechanism}-{uuid.uuid4().hex[:8]}"
    with LOCK:
        TASKS[sid] = {"status": "running", "started": time.time(), "error": None}
    threading.Thread(target=_run_panel_task, args=(sid, req), daemon=True).start()
    return {"panel_id": sid, "status": "running"}


@app.get("/api/panel/{sid}/status")
def panel_status(sid: str):
    with LOCK:
        t = TASKS.get(sid)
    if t:
        return {"panel_id": sid, **t, "elapsed": round(time.time() - t["started"], 1)}
    done = os.path.exists(os.path.join(RUNS_DIR, sid, "report.json"))
    return {"panel_id": sid, "status": "done" if done else "unknown", "elapsed": 0}


@app.get("/api/panels")
def list_panels(limit: int = 50):
    items = []
    for name in sorted(os.listdir(RUNS_DIR), reverse=True):
        rj = os.path.join(RUNS_DIR, name, "report.json")
        if not os.path.isfile(rj):
            continue
        rep = json.load(open(rj, encoding="utf-8"))
        items.append({"panel_id": name, "mechanism": rep.get("mechanism"),
                      "truth_mic": rep.get("truth_mic")})
        if len(items) >= limit:
            break
    return {"items": items}


@app.get("/api/panel/{sid}")
def get_panel(sid: str):
    rj = os.path.join(RUNS_DIR, sid, "report.json")
    if not os.path.isfile(rj):
        raise HTTPException(404, "报告不存在或尚未完成")
    return json.load(open(rj, encoding="utf-8"))


STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

if __name__ == "__main__":
    import uvicorn
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("HM-AFST 宿主模拟药敏平台: http://127.0.0.1:8001 （Ctrl+C 退出）")
    uvicorn.run(app, host="127.0.0.1", port=8001, log_level="warning")
