# -*- coding: utf-8 -*-
"""
HM-AFST 平台 CLI

  python -X utf8 -m hm_afst.pipeline demo [--mechanism FKS_mut] [--module all|serum|pk|immune]
  python -X utf8 -m hm_afst.pipeline batch          # 各机制批跑验证血清偏移方向
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import datetime

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MK_ROOT = os.path.join(os.path.dirname(REPO_ROOT), "mk_afst")
if MK_ROOT not in sys.path:
    sys.path.insert(0, MK_ROOT)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from mk_afst.sim.cell_sim import MECHANISM_MIC, Strain  # noqa: E402

from .analyze import (HostPanelResult, immune_analysis, pk_dynamic_analysis,  # noqa: E402
                      run_full_panel, serum_shift_analysis)
from .hostsim import DRUG_LABELS_ZH, DRUGS, Regimen  # noqa: E402
from .report import save_report  # noqa: E402


def _shift_status(value, threshold: float, direction: str) -> str:
    """将偏移结果分为一致、不一致、不可定量；缺失值不得计为通过。"""
    if value is None:
        return "unquantifiable"
    if direction == "max":
        consistent = value <= threshold
    elif direction == "min":
        consistent = value >= threshold
    else:
        raise ValueError(f"未知偏移方向: {direction}")
    return "consistent" if consistent else "inconsistent"


def _shift_summary(rows, status_key: str) -> dict:
    counts = {"consistent": 0, "inconsistent": 0, "unquantifiable": 0}
    for row in rows:
        counts[row[status_key]] += 1
    quantifiable = counts["consistent"] + counts["inconsistent"]
    return {
        **counts,
        "quantifiable": quantifiable,
        "consistency_among_quantifiable": (
            counts["consistent"] / quantifiable if quantifiable else None),
    }


def demo(args):
    strain = Strain("HM", "C_albicans", args.mechanism, seed=args.seed)
    truth = strain.mic_profile()
    sid = f"HM-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{args.mechanism}-{uuid.uuid4().hex[:8]}"
    out = os.path.join(REPO_ROOT, "runs", sid)

    if args.module in ("all", "serum"):
        serum, ssi, flags = serum_shift_analysis(truth, seed=args.seed)
    else:
        serum, ssi, flags = {}, {}, []
    pk = {}
    if args.module in ("all", "pk"):
        regimens = {
            "fluconazole": Regimen("fluconazole", 400 if truth["fluconazole"] < 16 else 800),
            "micafungin": Regimen("micafungin", 100),
            "amphotericin_b": Regimen("amphotericin_b", 3.0 * args.weight_kg),
        }
        pk = pk_dynamic_analysis(truth, regimens, seed=args.seed)
    immune = {}
    if args.module in ("all", "immune"):
        immune = immune_analysis(truth, seed=args.seed)

    r = HostPanelResult(sample_id=sid, species="C_albicans", mechanism=args.mechanism,
                        truth_mic=truth, serum=serum, shift_index=ssi,
                        risk_flags=flags, pk=pk, immune=immune)
    md = save_report(r, out)
    print("\n================ HM-AFST 宿主模拟药敏 ================")
    print(f"样本 {sid} | 机制(真值) {args.mechanism}")
    print(f"真值 MIC: " + ", ".join(f"{k}={v:g}" for k, v in truth.items()))
    if serum:
        print("-- 模块A 血清偏移 --")
        for d in DRUGS:
            s = ssi.get(d)
            print(f"  {DRUG_LABELS_ZH[d]:8s} RPMI={serum[d].get('RPMI')} "
                  f"血清100%={serum[d].get('serum100')} "
                  f"偏移={(f'{s:.0f}x' if s else '—')}")
        for fl in flags:
            print(f"  ⚠ {fl}")
    if pk:
        print("-- 模块B 动态PK 48h --")
        for d in DRUGS:
            k = pk[d]
            print(f"  {DRUG_LABELS_ZH[d]:8s} {k['regimen']:22s} "
                  f"48h {k['log_change_48h']:+.2f} log | fAUC/MIC={k['fAUC_MIC']} | {k['verdict']}")
    if immune:
        print("-- 模块C 免疫协同 --")
        for d in DRUGS:
            k = immune[d]
            print(f"  {DRUG_LABELS_ZH[d]:8s} Bliss={k['bliss_synergy']:+.2f} ({k['interpretation']})")
    print(f"报告: {md}")


def batch(args):
    """验证血清偏移方向；数值缺失时标记不可定量，不计为通过。"""
    rows = []
    for mech in MECHANISM_MIC:
        for k in range(args.n_per_mech):
            strain = Strain("B", "C_albicans", mech, seed=200 + k)
            truth = strain.mic_profile()
            serum, ssi, flags = serum_shift_analysis(truth, seed=300 + k)
            sf, sm = ssi.get("fluconazole"), ssi.get("micafungin")
            rows.append({
                "mech": mech,
                "ssi_flu": sf,
                "ssi_mica": sm,
                "fluconazole_status": _shift_status(sf, 2, "max"),
                "micafungin_status": _shift_status(sm, 4, "min"),
            })
    flu = _shift_summary(rows, "fluconazole_status")
    mica = _shift_summary(rows, "micafungin_status")
    if flu["inconsistent"] or mica["inconsistent"]:
        status = "failed"
    elif flu["unquantifiable"] or mica["unquantifiable"]:
        status = "incomplete"
    else:
        status = "passed"
    print(json.dumps({
        "n": len(rows),
        "status": status,
        "fluconazole": flu,
        "micafungin": mica,
        "rows": rows,
    }, ensure_ascii=False, indent=2, default=str))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser("HM-AFST")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--mechanism", default="WT",
                   choices=list(MECHANISM_MIC.keys()))
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--weight-kg", type=float, default=70.0)
    d.add_argument("--module", default="all", choices=["all", "serum", "pk", "immune"])
    b = sub.add_parser("batch")
    b.add_argument("--n-per-mech", type=int, default=1)
    args = ap.parse_args()
    if args.cmd == "demo":
        demo(args)
    else:
        batch(args)


if __name__ == "__main__":
    main()
