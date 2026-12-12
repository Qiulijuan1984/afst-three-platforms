# -*- coding: utf-8 -*-
"""一键复现：全量测试 + 代表性端到端样本；可选完整18批及参考结果核对。"""
import argparse
import json
import os
import platform
import subprocess
import sys
import zlib
from datetime import datetime


def strip_timestamp(x):
    if isinstance(x,dict):
        return {k:strip_timestamp(v) for k,v in x.items() if k!="generated_at"}
    if isinstance(x,list):
        return [strip_timestamp(v) for v in x]
    return x


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",required=True,help="新的复现输出目录")
    ap.add_argument("--reference",help="可选：已有参考 runs 目录，用于去除时间戳后逐字段比较")
    ap.add_argument("--full",action="store_true",help="运行18批；默认只跑WT-1和ERG11_overexp-3")
    ap.add_argument("--compare-only",action="store_true",help="只核对已有输出，不重复测试和仿真")
    a=ap.parse_args()
    code_root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mk_root=os.path.join(code_root,"mk_afst")
    sys.path.insert(0,mk_root)
    os.makedirs(a.out,exist_ok=True)
    summary={"started_at":datetime.now().isoformat(timespec="seconds"),
             "python":sys.version,"platform":platform.platform(),"code_root":code_root,
             "test_command":[sys.executable,"-X","utf8","-m","pytest","tests","-q"]}
    if a.compare_only:
        summary["tests_returncode"]=None
        summary["tests_skipped"]="compare_only"
    else:
        proc=subprocess.run(summary["test_command"],cwd=mk_root)
        summary["tests_returncode"]=proc.returncode
        if proc.returncode:
            raise SystemExit("测试失败，停止端到端复现")

    from mk_afst.pipeline import run_assay
    jobs=[(m,k) for m in ["WT","ERG11_mut","ERG11_overexp","efflux_CDR","FKS_mut","MDR"]
          for k in range(3)] if a.full else [("WT",0),("ERG11_overexp",2)]
    summary["samples"]=[]; mismatches=[]
    for mech,k in jobs:
        seed=100+k*17+zlib.crc32(("mech|"+mech).encode())%97
        sid=f"BATCH-{mech}-{k+1}"
        out=os.path.join(a.out,sid)
        if not a.compare_only:
            run_assay(sid,"C_albicans",mech,seed,out_root=out,verbose=True)
        # 验收实际落盘文件，避免内存对象与 JSON 的类型/时间戳差异造成误报。
        with open(os.path.join(out,"report.json"),encoding="utf-8") as f:
            rep=json.load(f)
        assert "proba_full" in rep["mechanism"]
        for drug,v in rep["drugs"].items():
            assert "interval_status" in v["uq"]
        if sid=="BATCH-ERG11_overexp-3":
            assert rep["mechanism"]["needs_review"] is True
            assert rep["mechanism"]["confidence"]=="low"
        item={"sample":sid,"seed":seed,
              "mic":{d:v["mic_text"] for d,v in rep["drugs"].items()},
              "mechanism":rep["mechanism"]["prediction"],
              "mechanism_review":rep["mechanism"]["needs_review"]}
        if a.reference:
            ref_path=os.path.join(a.reference,sid,"report.json")
            if not os.path.exists(ref_path):
                mismatches.append({"sample":sid,"reason":"reference_missing"})
            else:
                ref=json.load(open(ref_path,encoding="utf-8"))
                if strip_timestamp(ref)!=strip_timestamp(rep):
                    mismatches.append({"sample":sid,"reason":"report_content_differs"})
        summary["samples"].append(item)
    summary["reference"]=a.reference
    summary["reference_mismatches"]=mismatches
    summary["finished_at"]=datetime.now().isoformat(timespec="seconds")
    summary["success"]=not mismatches
    os.makedirs(a.out,exist_ok=True)
    p=os.path.join(a.out,"reproduction_summary.json")
    with open(p,"w",encoding="utf-8") as f: json.dump(summary,f,ensure_ascii=False,indent=2)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if mismatches: raise SystemExit(2)
    print("REPRODUCTION_OK",p)


if __name__=="__main__": main()
