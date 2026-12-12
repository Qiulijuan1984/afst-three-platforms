# -*- coding: utf-8 -*-
"""
MK-AFST 平台后端（FastAPI）

开发运行：
    cd mk_afst
    python -X utf8 webapp/app.py          # http://127.0.0.1:8000

打包（PyInstaller，见 webapp/launcher.py + scripts/build_exe.bat）

API：
    POST /api/assays            提交检测（后台线程运行，返回 sample_id）
    GET  /api/assays            历史样本列表
    GET  /api/assays/{sid}      报告 + 曲线数据
    GET  /api/assays/{sid}/status  运行状态
    GET  /api/stats             stewardship 看板统计（数据湖聚合）
    GET  /docs                  Swagger 自文档
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import threading
import time
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PLATFORM_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPO_ROOT = os.path.dirname(PLATFORM_DIR)
MECHANISMS = ["WT", "ERG11_mut", "ERG11_overexp", "efflux_CDR", "FKS_mut", "MDR"]


class AssayRequest(BaseModel):
    """必须定义在模块级：FastAPI 从模块全局命名空间解析参数注解，
    函数内局部类会导致被误判为 query 参数（422）"""
    mechanism: str = Field("ERG11_mut")
    species: str = Field("C_albicans")
    seed: int = Field(42)
    weight_kg: float = Field(70.0)
    crcl: float = Field(90.0)
    critically_ill: bool = Field(False)


# ---------------------------------------------------------------------------
# 应用工厂（支持打包/开发两种资源布局）
# ---------------------------------------------------------------------------


def create_app(static_dir: str = None, runs_dir: str = None, lake_path: str = None,
               repo_root: str = None, lit_dir: str = None) -> FastAPI:
    repo_root = repo_root or DEFAULT_REPO_ROOT
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    runs_dir = runs_dir or os.path.join(repo_root, "runs")
    lake_path = lake_path or os.path.join(runs_dir, "afst_lake.db")
    static_dir = static_dir or os.path.join(PLATFORM_DIR, "static")
    os.makedirs(runs_dir, exist_ok=True)

    app = FastAPI(title="MK-AFST 平台", version="v0.1",
                  description="单细胞形态动力学快速真菌药敏检测平台（科研原型，仿真数据）")

    # ---------------- 任务管理 ----------------
    tasks: dict = {}
    lock = threading.Lock()

    def _run_task(sid: str, req: AssayRequest):
        try:
            from mk_afst.pipeline import run_assay
            from mk_afst.clinical.pkpd import PatientParams
            from mk_afst.data.lake import DataLake
            lake = DataLake(lake_path)
            try:
                run_assay(sid, req.species, req.mechanism, req.seed,
                          patient=PatientParams(weight_kg=req.weight_kg,
                                                crcl_ml_min=req.crcl,
                                                critically_ill=req.critically_ill),
                          out_root=os.path.join(runs_dir, sid),
                          lake=lake, verbose=False)
            finally:
                lake.close()
            with lock:
                tasks[sid]["status"] = "done"
        except Exception as e:
            with lock:
                tasks[sid].update(status="error", error=f"{type(e).__name__}: {e}")

    @app.post("/api/assays")
    def create_assay(req: AssayRequest):
        if req.mechanism not in MECHANISMS:
            raise HTTPException(400, f"mechanism 必须是 {MECHANISMS}")
        sid = f"PLAT-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{req.mechanism}"
        with lock:
            tasks[sid] = {"status": "running", "started": time.time(), "error": None}
        threading.Thread(target=_run_task, args=(sid, req), daemon=True).start()
        return {"sample_id": sid, "status": "running"}

    @app.get("/api/assays/{sid}/status")
    def assay_status(sid: str):
        with lock:
            t = tasks.get(sid)
        if t:
            return {"sample_id": sid, **t, "elapsed": round(time.time() - t["started"], 1)}
        done = os.path.exists(os.path.join(runs_dir, sid, "report.json"))
        return {"sample_id": sid, "status": "done" if done else "unknown", "elapsed": 0}

    @app.get("/api/assays")
    def list_assays(limit: int = 50):
        items = []
        if os.path.isdir(runs_dir):
            for name in sorted(os.listdir(runs_dir), reverse=True):
                rj = os.path.join(runs_dir, name, "report.json")
                if not os.path.isfile(rj):
                    continue
                try:
                    rep = json.load(open(rj, encoding="utf-8"))
                except Exception:
                    continue
                mech = rep.get("mechanism") or {}
                items.append({
                    "sample_id": name,
                    "time": rep.get("generated_at"),
                    "species": rep.get("species"),
                    "mechanism_pred": mech.get("prediction"),
                    "confidence": mech.get("confidence"),
                    "drugs": {d: (v.get("mic") and f"{v['mic']:g}") or ">上限"
                              for d, v in rep.get("drugs", {}).items()},
                })
                if len(items) >= limit:
                    break
        return {"items": items, "total": len(items)}

    @app.get("/api/assays/{sid}")
    def get_assay(sid: str):
        base = os.path.join(runs_dir, sid)
        rj = os.path.join(base, "report.json")
        if not os.path.isfile(rj):
            raise HTTPException(404, "样本不存在或尚未完成")
        rep = json.load(open(rj, encoding="utf-8"))
        curves = []
        cj = os.path.join(base, "curves.json")
        if os.path.isfile(cj):
            curves = json.load(open(cj, encoding="utf-8"))
        qc_images = []
        qc_dir = os.path.join(base, "qc_images")
        if os.path.isdir(qc_dir):
            qc_images = sorted(os.listdir(qc_dir))[:12]
        return {"report": rep, "curves": curves, "qc_images": qc_images}

    # ---------------- 看板统计 ----------------
    @app.get("/api/stats")
    def stats():
        if not os.path.exists(lake_path):
            return {"n_samples": 0}
        conn = sqlite3.connect(lake_path)
        try:
            n_samples = conn.execute(
                "SELECT COUNT(DISTINCT sample_id) FROM samples").fetchone()[0]
            mech_rows = conn.execute(
                "SELECT truth, mechanism, COUNT(*) FROM mechanism_results "
                "GROUP BY truth, mechanism").fetchall()
            interp_rows = conn.execute(
                "SELECT drug, interpretation, COUNT(*) FROM mic_results "
                "WHERE interpretation IS NOT NULL GROUP BY drug, interpretation").fetchall()
            ea_rows = conn.execute(
                "SELECT drug, AVG(ea) FROM mic_results "
                "WHERE ea IS NOT NULL GROUP BY drug").fetchall()
        finally:
            conn.close()
        mech_matrix, n_correct, n_total = {}, 0, 0
        for truth, pred, n in mech_rows:
            mech_matrix.setdefault(truth, {})[pred] = n
            n_total += n
            if truth == pred:
                n_correct += n
        interp = {}
        for drug, it, n in interp_rows:
            interp.setdefault(drug, {})[it] = n
        return {
            "n_samples": n_samples,
            "mechanism_accuracy": round(n_correct / n_total, 3) if n_total else None,
            "mechanism_matrix": mech_matrix,
            "interpretation": interp,
            "mic_ea_by_drug": {drug: round(v, 3) for drug, v in ea_rows},
            "r_rate": {drug: round(d.get("R", 0) / max(sum(d.values()), 1), 3)
                       for drug, d in interp.items()},
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        }

    # ---------------- 文献图像库 ----------------
    lit_dir = lit_dir or os.path.join(os.path.dirname(repo_root), "文献库")

    @app.get("/api/litlib")
    def litlib():
        """文献图像库：分类统计 + 索引元数据（以文件系统为准）"""
        import csv
        items = {}
        for idx in ("index.csv", "index_pmc.csv"):
            p = os.path.join(lit_dir, idx)
            if os.path.isfile(p):
                for r in csv.DictReader(open(p, encoding="utf-8-sig")):
                    key = r.get("file", "")
                    if key:
                        items[key] = r
        cats = {}
        img_root = os.path.join(lit_dir, "images")
        if os.path.isdir(img_root):
            for d in sorted(os.listdir(img_root)):
                dp = os.path.join(img_root, d)
                if os.path.isdir(dp):
                    files = sorted(f for f in os.listdir(dp)
                                   if f.lower().endswith((".png", ".jpg", ".jpeg", ".gif")))
                    if files:
                        cats[d] = files
        meta = []
        for cat, files in cats.items():
            for f in files:
                rel = f"images/{cat}/{f}"
                m = items.get(rel, {})
                meta.append({
                    "path": f"/litimg/{cat}/{f}", "category": cat,
                    "caption": (m.get("caption") or "")[:180],
                    "drugs": m.get("drugs", ""), "tags": m.get("tags", ""),
                    "source": m.get("source_pdf", ""), "doi": m.get("doi", ""),
                    "journal": m.get("journal", ""),
                })
        return {"categories": {k: len(v) for k, v in cats.items()},
                "total": sum(len(v) for v in cats.values()), "items": meta}

    lit_img_root = os.path.join(lit_dir, "images")
    if os.path.isdir(lit_img_root):
        app.mount("/litimg", StaticFiles(directory=lit_img_root), name="litimg")

    # ---------------- 静态前端 ----------------
    @app.get("/")
    def index():
        return FileResponse(os.path.join(static_dir, "index.html"))

    app.mount("/static", StaticFiles(directory=static_dir), name="static")
    return app


# 开发运行入口
if __name__ == "__main__":
    import uvicorn
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("MK-AFST 平台启动: http://127.0.0.1:8000  （Ctrl+C 退出）")
    uvicorn.run(create_app(), host="127.0.0.1", port=8000, log_level="warning")
