# -*- coding: utf-8 -*-
"""
MK-AFST 端到端管线编排

  python -m mk_afst.pipeline demo [--mechanism ERG11_mut] [--species C_albicans] ...
                                  [--seed 42] [--save-images]
  python -m mk_afst.pipeline batch            # 多机制批量验证（EA/CA/机制准确率）
  python -m mk_afst.pipeline assay --data <样本数据目录> [--species ...]
                                  # 真实/外部图像数据接入（规范见 DATA_SPEC.md）

流程（demo/仿真）：菌株 → 芯片微室阵列 → 明场时序成像 → 分割 → 追踪 →
      形态动力学特征 → MIC(双通道) + 早期外推 + 不确定性 → 机制识别 →
      PK/PD 给药建议 → 报告(MD/JSON) + 数据湖入库
流程（assay/外部）：读取 <data>/images/<chamber>/*.png + layout.json →
      从"分割"起走同一管线（不经过仿真器）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from datetime import datetime

import numpy as np

from .sim.cell_sim import (GROWTH_PRESETS, ChamberSimulator, Strain)
from .sim.chip import ChipLayout
from .sim.imager import render_chamber_stack
from .vision.segment import segment_stack, segmentation_qc
from .vision.track import track_cells, tracking_qc
from .features.morphodynamics import (chamber_features, inhibition_curve,
                                      mechanism_signature)
from .predict.mic import call_mic, evaluate_against_truth, WT_MEDIAN_MIC, WT_MEDIAN_MIC_SLOW
from .predict.mechanism import MechanismClassifier
from .predict.uncertainty import uq_mic
from .predict.early import early_mic, early_vs_full_agreement
from .clinical.pkpd import PatientParams, pkpd_advice
from .clinical.report import build_report_json, save_report
from .data.lake import DataLake

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_EXTS = (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp")


def stable_seed(*parts) -> int:
    """跨进程稳定的派生种子。

    原先用内置 hash() 派生每孔种子，但 Python 字符串哈希默认按进程随机化
    （PYTHONHASHSEED），同一 --seed 在不同进程得到不同结果，破坏"单命令可复现"。
    改用 CRC32：与进程、平台、Python 版本无关。
    """
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return zlib.crc32(key) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# 仿真路径：一个微室的 仿真→成像→分割→追踪→特征
# ---------------------------------------------------------------------------

def analyze_chamber(sim: ChamberSimulator, drug: str, conc: float, mech: str,
                    true_mic: float, layout: ChipLayout, seed: int,
                    chamber_id: str, save_images_dir: str = None):
    n_frames = layout.n_frames
    interval = layout.interval_min
    res = sim.run(drug, conc, n_frames, interval, mech, true_mic,
                  width_um=layout.chamber_size_um, height_um=layout.chamber_size_um)
    stack, gt_masks = render_chamber_stack(
        res.cells_per_frame, pixels_per_um=layout.pixels_per_um,
        size_um=layout.chamber_size_um, seed=seed)
    obs = segment_stack(stack, method="classical", pixels_per_um=layout.pixels_per_um)
    tracks = track_cells(obs, pixels_per_um=layout.pixels_per_um)
    feat = chamber_features(chamber_id, drug, conc, obs, tracks, interval)
    out = {"chamber_id": chamber_id, "drug": drug, "conc": conc, "feat": feat,
           "obs": obs, "tracks": tracks, "stack": stack, "gt_masks": gt_masks,
           "true_mic": true_mic, "qc_frames": segmentation_qc(obs)}
    if save_images_dir:
        try:
            from PIL import Image
            os.makedirs(save_images_dir, exist_ok=True)
            sel = [0, n_frames // 2, n_frames - 1]
            imgs = [Image.fromarray(stack[i]) for i in sel]
            w = sum(i.width for i in imgs); h = imgs[0].height
            montage = Image.new("L", (w, h))
            xoff = 0
            for im in imgs:
                montage.paste(im, (xoff, 0)); xoff += im.width
            montage.save(os.path.join(save_images_dir, f"{chamber_id}.png"))
        except Exception:
            pass
    out["stack"] = None
    out["gt_masks"] = None
    return out


# ---------------------------------------------------------------------------
# 外部数据路径：图像目录 → 分割→追踪→特征
# ---------------------------------------------------------------------------

def load_image_stack(chamber_img_dir: str) -> np.ndarray:
    """读一个微室的时序图像栈（按文件名排序）。支持 PNG/TIFF/JPG/BMP。"""
    from PIL import Image
    files = sorted(f for f in os.listdir(chamber_img_dir)
                   if f.lower().endswith(IMG_EXTS))
    if not files:
        raise FileNotFoundError(f"{chamber_img_dir} 中没有图像文件")
    stack = []
    for f in files:
        im = Image.open(os.path.join(chamber_img_dir, f))
        if im.mode != "L":
            im = im.convert("L")
        stack.append(np.asarray(im, dtype=np.uint8))
    return np.stack(stack)


def load_external_layout(data_dir: str):
    """读取外部数据集的 layout.json / meta.json（规范见 DATA_SPEC.md）"""
    lj = os.path.join(data_dir, "layout.json")
    if not os.path.isfile(lj):
        raise FileNotFoundError(f"缺少 layout.json: {lj}")
    spec = json.load(open(lj, encoding="utf-8"))
    chambers = spec["chambers"]           # [{chamber_id, drug, conc}, ...]
    img_cfg = spec.get("imaging", {})
    class L:                              # 轻量布局对象（duck-typing 兼容下游）
        pass
    lay = L()
    lay.n_frames = int(img_cfg.get("n_frames", 0)) or None
    lay.interval_min = float(img_cfg.get("interval_min", 15.0))
    lay.pixels_per_um = float(img_cfg.get("pixels_per_um", 1.2))
    lay.drugs = sorted({c["drug"] for c in chambers if c["drug"] != "control"})
    lay.chambers_list = chambers
    meta = {}
    mj = os.path.join(data_dir, "meta.json")
    if os.path.isfile(mj):
        meta = json.load(open(mj, encoding="utf-8"))
    return lay, meta


def analyze_external_chamber(chamber_id: str, drug: str, conc: float,
                             stack: np.ndarray, layout, save_images_dir=None):
    obs = segment_stack(stack, method="classical", pixels_per_um=layout.pixels_per_um)
    tracks = track_cells(obs, pixels_per_um=layout.pixels_per_um)
    feat = chamber_features(chamber_id, drug, conc, obs, tracks, layout.interval_min)
    out = {"chamber_id": chamber_id, "drug": drug, "conc": conc, "feat": feat,
           "obs": obs, "tracks": tracks, "true_mic": None,
           "qc_frames": segmentation_qc(obs)}
    if save_images_dir:
        try:
            from PIL import Image
            os.makedirs(save_images_dir, exist_ok=True)
            sel = [0, stack.shape[0] // 2, stack.shape[0] - 1]
            imgs = [Image.fromarray(stack[i]) for i in sel]
            w = sum(i.width for i in imgs); h = imgs[0].height
            montage = Image.new("L", (w, h))
            xoff = 0
            for im in imgs:
                montage.paste(im, (xoff, 0)); xoff += im.width
            montage.save(os.path.join(save_images_dir, f"{chamber_id}.png"))
        except Exception:
            pass
    return out


# ---------------------------------------------------------------------------
# 共享分析下游：特征汇总 → MIC → 机制 → 不确定性 → PK/PD → 报告 → 入库
# ---------------------------------------------------------------------------

def _analyze_results(sample_id, species, results, layout, patient, out_root,
                     lake, verbose, truth_mic=None, mech_truth=None,
                     strain_meta=None, wt_base=None):
    import copy as _copy
    t0 = time.time()
    log = print if verbose else (lambda *a, **k: None)

    # ---- 特征汇总 ----
    drug_feats = {d: [] for d in layout.drugs}
    controls = []
    for cid, r in results.items():
        if r["drug"] == "control":
            controls.append(r["feat"])
        else:
            drug_feats[r["drug"]].append(r["feat"])
    if not controls:
        raise ValueError("数据中缺少生长对照孔（drug=control）")
    control = max(controls, key=lambda c: c.growth_ratio)
    control_avg = _copy.deepcopy(control)
    control_avg.mu_per_h = float(np.mean([c.mu_per_h for c in controls]))
    control_avg.growth_ratio = float(np.mean([c.growth_ratio for c in controls]))
    for d in drug_feats:
        inhibition_curve(drug_feats[d], control_avg)

    # ---- MIC 双通道（+ 真值评估，若有） ----
    mic_results, mic_eval = {}, {}
    for d, fs in drug_feats.items():
        mr = call_mic(d, fs)
        mic_results[d] = mr
        if truth_mic:
            mic_eval[d] = evaluate_against_truth(mr, truth_mic[d])

    # ---- 早期外推 / 不确定性 / 机制 ----
    er = early_mic(control, drug_feats, early_h=2.0)
    uq = uq_mic(drug_feats,
                {cid: r["tracks"] for cid, r in results.items()},
                {cid: r["obs"] for cid, r in results.items()},
                control,
                {d: mr.mic_report for d, mr in mic_results.items() if mr.mic_report},
                n_boot=40)
    mic_est = {d: (mic_results[d].mic_combined or truth_mic.get(d, WT_MEDIAN_MIC[d])
                   if truth_mic else (mic_results[d].mic_combined or WT_MEDIAN_MIC[d]))
               for d in drug_feats}
    sig = mechanism_signature(drug_feats, control, mic_est, wt_base=wt_base)
    mech_res = MechanismClassifier().predict(sig)

    # ---- PK/PD ----
    patient = patient or PatientParams()
    pk = pkpd_advice({d: (mic_results[d].mic_report if mic_results[d].mic_report else None)
                      for d in drug_feats}, patient)

    # ---- QC ----
    qc = results[control.chamber_id]["qc_frames"]
    tqc = tracking_qc(results[control.chamber_id]["tracks"],
                      layout.n_frames or max(len(r["feat"].count_curve)
                                             for r in results.values()))

    # ---- 曲线 ----
    os.makedirs(out_root, exist_ok=True)
    curves = [{"chamber": cid, "drug": r["drug"], "conc": r["conc"],
               "counts": [float(x) for x in r["feat"].count_curve],
               "inhibition": r["feat"].raw.get("inhibition"),
               "interval_min": layout.interval_min}
              for cid, r in results.items()]
    with open(os.path.join(out_root, "curves.json"), "w", encoding="utf-8") as fj:
        json.dump(curves, fj, ensure_ascii=False)

    # ---- 报告 ----
    truth_block = None
    if truth_mic or mech_truth:
        truth_block = {
            "mechanism": mech_truth,
            "mic_truth": truth_mic or {},
            "mic_eval": mic_eval,
            "mechanism_correct": (mech_res.mechanism == mech_truth) if mech_truth else None,
            "early_agree": early_vs_full_agreement(
                er, {d: mr.mic_report for d, mr in mic_results.items()}),
        }
    rep = build_report_json(
        sample_id=sample_id, species=species, strain=strain_meta,
        mic_results=mic_results, uq=uq.per_drug,
        early={d: er.mic_early.get(d) for d in drug_feats},
        mechanism=mech_res, qc=qc, tracking_qc=tqc, pkpd=pk, truth=truth_block)
    md_path = save_report(rep, out_root)
    log(f"[MK-AFST] 报告: {md_path}")

    # ---- 数据湖 ----
    if lake is not None:
        lake.insert_sample(sample_id, species, mech_truth or "", 0,
                           data_mode="external" if strain_meta is None else "sim")
        for cid, r in results.items():
            lake.insert_chamber(sample_id, cid, r["drug"], r["conc"],
                                layout.n_frames or 0, layout.interval_min)
            f = r["feat"]
            lake.insert_chamber_features(sample_id, cid, {
                "mu_per_h": f.mu_per_h, "growth_ratio": f.growth_ratio,
                "budding_rate_per_h": f.budding_rate_per_h,
                "swelling_index": f.swelling_index, "ghost_frac": f.ghost_frac,
                "raw": f.raw, "stress_onset_frame": f.stress_onset_frame})
        for d, mr in mic_results.items():
            lake.insert_mic(sample_id, d, {
                "mic_rule": mr.mic_rule, "mic_fit": mr.mic_fit,
                "mic_report": mr.mic_report,
                "interpretation": rep["drugs"][d]["interpretation"],
                "review": mr.review_flag, "uq": uq.per_drug.get(d),
                "mic_early": er.mic_early.get(d),
                "truth_mic": (truth_mic or {}).get(d),
                "ea": mic_eval.get(d, {}).get("ea") if mic_eval else None})
        lake.insert_mechanism(sample_id, {
            "prediction": mech_res.mechanism, "confidence": mech_res.confidence,
            "proba": mech_res.proba, "rules": mech_res.rules_fired,
            "truth": mech_truth, "correct": int(mech_res.mechanism == mech_truth)
            if mech_truth else None})

    log(f"[MK-AFST] 分析完成 ({time.time()-t0:.1f}s)")
    return {"report": rep, "md_path": md_path, "truth": truth_block or {}}


# ---------------------------------------------------------------------------
# 入口 1：仿真检测（demo）
# ---------------------------------------------------------------------------

def run_assay(sample_id: str, species: str, mechanism: str, seed: int,
              patient: PatientParams = None, out_root: str = None,
              save_images: bool = False, lake: DataLake = None,
              verbose: bool = True, note: str = "",
              growth: str = "candida") -> dict:
    t0 = time.time()
    if out_root is None:
        out_root = os.path.join(REPO_ROOT, "runs", sample_id)
    layout = ChipLayout()
    preset = GROWTH_PRESETS[growth]                  # 慢生长株：帧数/间隔/温度按预设
    layout.n_frames = preset["n_frames"]
    layout.interval_min = preset["interval_min"]
    layout.incubation_c = preset["incubation_c"]
    strain = Strain(strain_id=sample_id, species=species, mechanism=mechanism,
                    seed=seed, growth=growth)
    truth_mic = strain.mic_profile()
    rng = np.random.default_rng(seed)
    sim = ChamberSimulator(phenotype_mic=truth_mic, rng=rng,
                           cycle_min=preset["cycle_min"],
                           cell_r_um=preset["cell_r_um"])

    log = print if verbose else (lambda *a, **k: None)
    log(f"[MK-AFST] 样本 {sample_id} | {species} | 机制(真值): {mechanism} "
        f"| 生长模式: {growth}（{preset['note']}）")
    log(f"[MK-AFST] 真值 MIC: " + ", ".join(f"{k}={v:g}" for k, v in truth_mic.items()))

    img_dir = os.path.join(out_root, "qc_images") if save_images else None
    results = {}
    for sp in layout.chambers():
        tm = truth_mic.get(sp.drug, 0.0) if sp.drug != "control" else 0.0
        results[sp.chamber_id] = analyze_chamber(
            sim, sp.drug, sp.conc, mechanism, tm, layout,
            seed=seed + stable_seed("chamber", sp.chamber_id) % 1000,
            chamber_id=sp.chamber_id, save_images_dir=img_dir)
    log(f"[MK-AFST] {len(results)} 微室仿真+成像+分割+追踪完成 ({time.time()-t0:.1f}s)")

    r = _analyze_results(sample_id, species, results, layout, patient, out_root,
                         lake, verbose, truth_mic=truth_mic, mech_truth=mechanism,
                         strain_meta={"mechanism": mechanism, "seed": seed,
                                      "note": note} if note else
                         {"mechanism": mechanism, "seed": seed},
                         wt_base=WT_MEDIAN_MIC_SLOW if growth != "candida" else None)
    log(f"[MK-AFST] 总耗时 {time.time()-t0:.1f}s")
    return r


# ---------------------------------------------------------------------------
# 入口 2：外部图像数据接入（真实芯片/真实显微镜数据）
# ---------------------------------------------------------------------------

def run_external_assay(data_dir: str, sample_id: str = None,
                       species: str = None, patient: PatientParams = None,
                       out_root: str = None, save_images: bool = True,
                       lake: DataLake = None, verbose: bool = True) -> dict:
    """
    data_dir 结构（详见 DATA_SPEC.md）：
        layout.json   必需：chambers=[{chamber_id, drug, conc}...] + imaging 参数
        meta.json     可选：species / sample_id / truth（金标准 MIC、机制）
        images/<chamber_id>/t000.png ...  必需：各微室时序图像
    """
    t0 = time.time()
    layout, meta = load_external_layout(data_dir)
    sample_id = sample_id or meta.get("sample_id") or \
        os.path.basename(os.path.abspath(data_dir))
    species = species or meta.get("species", "C_albicans")
    truth_mic = (meta.get("truth") or {}).get("mic") or None
    mech_truth = (meta.get("truth") or {}).get("mechanism") or None
    if out_root is None:
        out_root = os.path.join(REPO_ROOT, "runs", sample_id)

    log = print if verbose else (lambda *a, **k: None)
    log(f"[MK-AFST-ASSAY] 外部数据: {data_dir}")
    log(f"[MK-AFST-ASSAY] 样本 {sample_id} | {species} | "
        f"{len(layout.chambers_list)} 微室")

    img_root = os.path.join(data_dir, "images")
    if not os.path.isdir(img_root):
        raise FileNotFoundError(f"缺少图像目录: {img_root}")
    qc_dir = os.path.join(out_root, "qc_images") if save_images else None
    results = {}
    for cs in layout.chambers_list:
        cid = cs["chamber_id"]
        cdir = os.path.join(img_root, cid)
        stack = load_image_stack(cdir)
        if layout.n_frames is None:
            layout.n_frames = stack.shape[0]
        results[cid] = analyze_external_chamber(cid, cs["drug"], cs["conc"],
                                                stack, layout, qc_dir)
        log(f"  {cid:12s} drug={cs['drug']:14s} conc={cs['conc']:g} "
            f"frames={stack.shape[0]} cells_f0={results[cid]['feat'].count_curve[0]:.0f}")
    log(f"[MK-AFST-ASSAY] {len(results)} 微室图像分析完成 ({time.time()-t0:.1f}s)")

    r = _analyze_results(sample_id, species, results, layout, patient, out_root,
                         lake, verbose, truth_mic=truth_mic, mech_truth=mech_truth,
                         strain_meta=meta.get("strain"))
    log(f"[MK-AFST-ASSAY] 总耗时 {time.time()-t0:.1f}s")
    return r


# ---------------------------------------------------------------------------
# 入口 3：批量验证（仿真模式内部质控）
# ---------------------------------------------------------------------------

def run_batch(n_per_mech: int = 2, out_root: str = None, verbose: bool = True):
    from .sim.cell_sim import MECHANISM_MIC
    base = out_root or os.path.join(REPO_ROOT, "runs")
    os.makedirs(base, exist_ok=True)
    lake = DataLake(os.path.join(base, "afst_lake.db"))
    rows = []
    for mech in MECHANISM_MIC:
        for k in range(n_per_mech):
            sid = f"BATCH-{mech}-{k+1}"
            r = run_assay(sid, "C_albicans", mech,
                          seed=100 + k * 17 + stable_seed("mech", mech) % 97,
                          out_root=os.path.join(base, sid),
                          lake=lake, verbose=verbose)
            rows.append({"mech": mech, "truth": r["truth"],
                         "pred": r["report"]["mechanism"]["prediction"],
                         "mics": {d: r["report"]["drugs"][d]["mic"] for d in
                                  r["report"]["drugs"]}})
    n = len(rows)
    mech_ok = sum(1 for x in rows if x["truth"].get("mechanism_correct"))
    ea_all, ca_all = [], []
    for x in rows:
        for d, ev in (x["truth"].get("mic_eval") or {}).items():
            ea_all.append(bool(ev.get("ea")))
            ca_all.append(bool(ev.get("ca")))
    summary = {
        "n_samples": n,
        "mechanism_accuracy": mech_ok / n,
        "mic_ea": (sum(ea_all) / len(ea_all)) if ea_all else 0,
        "mic_ca": (sum(ca_all) / len(ca_all)) if ca_all else 0,
    }
    with open(os.path.join(base, "batch_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump({"summary": summary,
                   "rows": [{k: v for k, v in x.items() if k != "truth"} for x in rows]},
                  f, ensure_ascii=False, indent=2, default=str)
    lake.close()
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser("MK-AFST pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--mechanism", default="ERG11_mut",
                   choices=["WT", "ERG11_mut", "ERG11_overexp", "efflux_CDR", "FKS_mut", "MDR"])
    d.add_argument("--species", default="C_albicans", choices=["C_albicans", "C_auris"])
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--weight-kg", type=float, default=70.0)
    d.add_argument("--crcl", type=float, default=90.0)
    d.add_argument("--critically-ill", action="store_true")
    d.add_argument("--save-images", action="store_true")
    d.add_argument("--quiet", action="store_true")
    d.add_argument("--note", default="", help="实验备注（写入报告JSON）")
    d.add_argument("--growth", default="candida", choices=["candida", "cryptococcus"],
                   help="生长模式：candida=4h窗 | cryptococcus=16h窗(慢生长,37°C)")

    a = sub.add_parser("assay", help="外部/真实图像数据接入")
    a.add_argument("--data", required=True, help="样本数据目录（含 layout.json + images/）")
    a.add_argument("--species", default=None, help="覆盖 meta.json 中的菌种")
    a.add_argument("--weight-kg", type=float, default=70.0)
    a.add_argument("--crcl", type=float, default=90.0)
    a.add_argument("--critically-ill", action="store_true")
    a.add_argument("--no-images", action="store_true", help="不保存QC拼图")

    b = sub.add_parser("batch")
    b.add_argument("--n-per-mech", type=int, default=2)
    b.add_argument("--out", default=None, help="输出根目录（默认 <repo>/runs；影子重跑用独立目录）")
    args = ap.parse_args()

    if args.cmd == "demo":
        sample_id = f"DEMO-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{args.mechanism}"
        lake = DataLake(os.path.join(REPO_ROOT, "runs", "afst_lake.db"))
        r = run_assay(sample_id, args.species, args.mechanism, args.seed,
                      patient=PatientParams(weight_kg=args.weight_kg, crcl_ml_min=args.crcl,
                                            critically_ill=args.critically_ill),
                      save_images=args.save_images, lake=lake, verbose=not args.quiet,
                      note=args.note, growth=args.growth)
        lake.close()
        rep = r["report"]
        print("\n================ 检测摘要 ================")
        for drug, dd in rep["drugs"].items():
            mic_s = dd.get("mic_text") or (f"{dd['mic']:g}" if dd["mic"] else ">上限")
            print(f"  {drug:14s} MIC = {mic_s: >8s}  [{dd['interpretation']}]")
        m = rep["mechanism"]
        print(f"  机制识别: {m['prediction']} ({m['confidence']})  真值: {args.mechanism} "
              f"{'√正确' if m['prediction'] == args.mechanism else '×错误'}")
        t = r["truth"].get("mic_eval") or {}
        for drug, ev in t.items():
            dev = ev.get("log2_dev")
            dev_s = f"{dev:+.2f}" if isinstance(dev, (int, float)) else "—"
            print(f"  {drug}: EA={ev.get('ea')} log2偏差={dev_s}"
                  + (f"  ({ev.get('note')})" if ev.get("note") else ""))
        print(f"  报告: {r['md_path']}")

    elif args.cmd == "assay":
        lake = DataLake(os.path.join(REPO_ROOT, "runs", "afst_lake.db"))
        r = run_external_assay(
            args.data, species=args.species,
            patient=PatientParams(weight_kg=args.weight_kg, crcl_ml_min=args.crcl,
                                  critically_ill=args.critically_ill),
            save_images=not args.no_images, lake=lake, verbose=True)
        lake.close()
        rep = r["report"]
        print("\n================ 检测摘要 ================")
        for drug, dd in rep["drugs"].items():
            mic_s = dd.get("mic_text") or (f"{dd['mic']:g}" if dd["mic"] else ">上限")
            print(f"  {drug:14s} MIC = {mic_s: >8s}  [{dd['interpretation']}]")
        m = rep["mechanism"]
        print(f"  机制识别: {m['prediction']} ({m['confidence']})")
        if r["truth"]:
            print(f"  真值: {r['truth'].get('mechanism')}")
        print(f"  报告: {r['md_path']}")

    elif args.cmd == "batch":
        s = run_batch(args.n_per_mech, out_root=args.out)
        print("\n================ 批量验证 ================")
        print(json.dumps(s, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
