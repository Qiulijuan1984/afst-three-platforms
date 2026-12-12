# -*- coding: utf-8 -*-
"""三平台发布版联合复验。

默认：MK 两个代表样本 + 三平台测试/Web/API。
--full：MK 全部 18 批，并与随包参考报告逐字段比较（忽略 generated_at）。

所有新输出写入 --output-dir；不依赖旧 runs 或任何影子结果。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import time
import traceback
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MK = ROOT / "mk_afst"
HM = ROOT / "hm_afst"
INSTR = ROOT / "instr_afst"
PYTHON = sys.executable
OUT = ROOT / "verification_output"
RESULTS = {}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def strip_timestamp(value):
    if isinstance(value, dict):
        return {k: strip_timestamp(v) for k, v in value.items() if k != "generated_at"}
    if isinstance(value, list):
        return [strip_timestamp(v) for v in value]
    return value


def run_process(name: str, args: list[str], cwd: Path, log_name: str,
                timeout: int = 1800) -> str:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTEST_ADDOPTS"] = "-p no:cacheprovider"
    env["PYTHONPATH"] = os.pathsep.join([str(cwd), str(ROOT / "mk_afst")])
    print(f"> {name}: {Path(args[0]).name} " + " ".join(args[1:]), flush=True)
    proc = subprocess.run(args, cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)
    (OUT / log_name).write_text(proc.stdout, encoding="utf-8")
    print(proc.stdout, end="", flush=True)
    if proc.returncode != 0:
        raise AssertionError(f"{name} 退出码 {proc.returncode}；日志：{OUT / log_name}")
    return proc.stdout


def http_json(base: str, path: str, payload=None) -> tuple[int, object]:
    request = Request(base + path,
                      data=json.dumps(payload).encode("utf-8") if payload is not None else None,
                      headers={"Content-Type": "application/json"},
                      method="POST" if payload is not None else "GET")
    try:
        with urlopen(request, timeout=60) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raw = error.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"raw": raw}
        return error.code, body


def http_root(base: str) -> tuple[int, bool]:
    with urlopen(base + "/", timeout=5) as response:
        html = response.read().decode("utf-8", errors="replace")
        return response.status, "<html" in html.lower()


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def start_server(name: str, cwd: Path, module: str, port: int, factory: bool = False):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([str(OUT), str(cwd), str(ROOT / "mk_afst")])
    log_handle = (OUT / f"{name}_server.log").open("w", encoding="utf-8")
    args = [PYTHON, "-X", "utf8", "-m", "uvicorn", module,
            "--host", "127.0.0.1", "--port", str(port)]
    if factory:
        args.append("--factory")
    proc = subprocess.Popen(args, cwd=cwd, env=env, stdout=log_handle,
                            stderr=subprocess.STDOUT)
    return proc, log_handle


def wait_ready(name: str, proc: subprocess.Popen, base: str) -> tuple[int, bool]:
    last_error = None
    for _ in range(300):
        if proc.poll() is not None:
            raise AssertionError(f"{name} 服务提前退出，退出码 {proc.returncode}")
        try:
            root = http_root(base)
            if root[0] == 200:
                return root
        except Exception as error:
            last_error = str(error)
        time.sleep(0.1)
    raise AssertionError(f"{name} 服务启动超时：{last_error}")


def wait_task(base: str, submit_path: str, payload: dict, status_path: str,
              id_key: str, result_path: str, timeout_s: int = 600) -> tuple[str, dict]:
    status, submission = http_json(base, submit_path, payload)
    assert status == 200, (status, submission)
    task_id = submission[id_key]
    state = {}
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        _, state = http_json(base, status_path.format(task_id=task_id))
        if state.get("status") in ("done", "error"):
            break
        time.sleep(0.2)
    assert state.get("status") == "done", state
    code, result = http_json(base, result_path.format(task_id=task_id))
    assert code == 200, (code, result)
    return task_id, result


def summarize_mk(run_root: Path) -> dict:
    reports = []
    for path in sorted(run_root.glob("BATCH-*/report.json")):
        reports.append(json.loads(path.read_text(encoding="utf-8")))
    assert reports, f"没有读到 MK 报告：{run_root}"
    drug_rows = []
    mechanism_rows = []
    for report in reports:
        truth = report["ground_truth"]
        mechanism_rows.append({
            "sample_id": report["sample_id"],
            "truth": truth["mechanism"],
            "prediction": report["mechanism"]["prediction"],
            "correct": truth["mechanism_correct"],
            "needs_review": report["mechanism"]["needs_review"],
            "confidence": report["mechanism"]["confidence"],
        })
        for drug, evaluation in truth["mic_eval"].items():
            drug_rows.append({
                "sample_id": report["sample_id"], "drug": drug, **evaluation,
                "early_agree": truth["early_agree"][drug],
                "uq": report["drugs"][drug]["uq"],
            })

    def count(key, rows=None):
        return sum(bool(row.get(key)) for row in (drug_rows if rows is None else rows))

    # 删失值没有数值 MIC：EA 保留在 54 项总账中；精确 MIC、S/R 和早期数值一致率只在可定量项计算。
    quantitative = [row for row in drug_rows if row["callable"] and not row["censored"]]
    early_rows = [row for row in quantitative if row.get("early_agree") is not None]
    deviations = [abs(float(row["log2_dev"])) for row in drug_rows
                  if row.get("log2_dev") is not None and math.isfinite(float(row["log2_dev"]))]
    intervals = [row["uq"] for row in quantitative]
    nonzero = [u for u in intervals if u.get("mic_lo") is not None and u.get("mic_hi") is not None
               and float(u["mic_hi"]) > float(u["mic_lo"])]
    summary = {
        "n_runs": len(reports),
        "n_drug_calls": len(drug_rows),
        "essential_agreement": {"n": count("ea"), "total": len(drug_rows),
                                "fraction": count("ea") / len(drug_rows)},
        "mean_absolute_log2_deviation": statistics.fmean(deviations),
        "exact_mic_agreement": {"n": count("ca", quantitative), "total": len(quantitative),
                                "fraction": count("ca", quantitative) / len(quantitative)},
        "category_agreement": {"n": count("category_agree", quantitative), "total": len(quantitative),
                               "fraction": count("category_agree", quantitative) / len(quantitative)},
        "early_2h_agreement": {"n": count("early_agree", early_rows), "total": len(early_rows),
                               "fraction": count("early_agree", early_rows) / len(early_rows)},
        "mechanism_accuracy": {
            "n": sum(row["correct"] for row in mechanism_rows), "total": len(mechanism_rows),
            "fraction": sum(row["correct"] for row in mechanism_rows) / len(mechanism_rows)},
        "mechanism_review": {"n": sum(row["needs_review"] for row in mechanism_rows),
                             "total": len(mechanism_rows)},
        "callable": sum(row["callable"] for row in drug_rows),
        "censored": sum(row["censored"] for row in drug_rows),
        "uq_nonzero_width": {"n": len(nonzero), "total": len(intervals)},
        "uq_review": sum(bool(row["uq"].get("review")) for row in drug_rows),
        "mechanism_rows": mechanism_rows,
        "drug_rows": drug_rows,
    }
    (OUT / "mk_metrics_detailed.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    global OUT, RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="运行 MK 全部 18 批")
    parser.add_argument("--output-dir", help="新验证输出目录；默认写入 verification_output/<时间戳>")
    args = parser.parse_args()
    OUT = (Path(args.output_dir).resolve() if args.output_dir else
           ROOT / "verification_output" / time.strftime("%Y%m%d_%H%M%S"))
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"输出目录非空，拒绝混入旧结果：{OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS = {
        "status": "RUNNING", "mode": "full" if args.full else "quick",
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version, "package_root": str(ROOT), "checks": {},
        "dependency_versions": {name: importlib.metadata.version(name) for name in
                                ("numpy", "scipy", "scikit-learn", "fastapi", "starlette",
                                 "pydantic", "uvicorn", "pytest", "httpx", "pillow")},
    }
    servers = []
    failure = None
    try:
        # MK 在同一正式源码目录内重跑；参考报告只读。
        mk_out = OUT / "mk_reproduced"
        mk_log = run_process(
            "MK reproduction",
            [PYTHON, "-X", "utf8", str(ROOT / "scripts" / "reproduce_mk.py"),
             "--out", str(mk_out), "--reference",
             str(ROOT / "examples" / "reference_outputs" / "mk_runs_release")]
            + (["--full"] if args.full else []),
            ROOT, "mk_reproduction.log", timeout=7200)
        mk_repro = json.loads((mk_out / "reproduction_summary.json").read_text(encoding="utf-8"))
        assert mk_repro["tests_returncode"] == 0 and mk_repro["success"]
        assert not mk_repro["reference_mismatches"]
        assert re.search(r"\b32 passed\b", mk_log), "MK 不是 32 passed"
        if args.full:
            assert len(mk_repro["samples"]) == 18
        metrics = summarize_mk(mk_out)
        RESULTS["checks"]["mk_reproduction"] = {
            "tests": "32 passed", "samples": len(mk_repro["samples"]),
            "reference_mismatches": mk_repro["reference_mismatches"],
            "report_sha256": {p.parent.name: sha256(p) for p in sorted(mk_out.glob("BATCH-*/report.json"))},
        }
        RESULTS["mk_metrics"] = {k: v for k, v in metrics.items()
                                 if k not in ("drug_rows", "mechanism_rows")}
        print("[PASS] MK 测试、端到端复现与参考报告比较", flush=True)

        hm_test = run_process("HM pytest", [PYTHON, "-X", "utf8", "-m", "pytest", "tests", "-q"],
                              HM, "pytest_hm.log")
        instr_test = run_process("INSTR pytest",
                                 [PYTHON, "-X", "utf8", "-m", "pytest", "tests", "-q"],
                                 INSTR, "pytest_instr.log")
        assert re.search(r"\b16 passed\b", hm_test)
        assert re.search(r"\b42 passed\b", instr_test)
        RESULTS["checks"]["unit_tests"] = {"mk": 32, "hm": 16, "instr": 42}

        # 所有 Web 写入均重定向到 OUT。
        mk_web_runs = OUT / "mk_web_runs"
        hm_web_runs = OUT / "hm_web_runs"
        mk_web_runs.mkdir()
        hm_web_runs.mkdir()
        (OUT / "mk_web_runner.py").write_text(
            "from webapp.app import create_app\n"
            f"app = create_app(runs_dir={str(mk_web_runs)!r}, "
            f"lake_path={str(mk_web_runs / 'afst_lake.db')!r}, "
            f"lit_dir={str(OUT / 'empty_lit')!r})\n", encoding="utf-8")
        (OUT / "hm_web_runner.py").write_text(
            "import webapp.app as backend\n"
            f"backend.RUNS_DIR = {str(hm_web_runs)!r}\n"
            "app = backend.app\n", encoding="utf-8")

        ports = []
        while len(ports) < 3:
            port = free_port()
            if port not in ports:
                ports.append(port)
        mk_port, hm_port, instr_port = ports
        mk_base = f"http://127.0.0.1:{mk_port}"
        hm_base = f"http://127.0.0.1:{hm_port}"
        instr_base = f"http://127.0.0.1:{instr_port}"
        servers.append(("MK", *start_server("mk", MK, "mk_web_runner:app", mk_port), mk_base))
        servers.append(("HM", *start_server("hm", HM, "hm_web_runner:app", hm_port), hm_base))
        servers.append(("INSTR", *start_server("instr", INSTR, "webapp.app:app", instr_port), instr_base))
        roots = {}
        for name, proc, _handle, base in servers:
            roots[name] = wait_ready(name, proc, base)
        assert all(code == 200 and html for code, html in roots.values())
        RESULTS["checks"]["web_roots"] = roots
        print("[PASS] MK/HM/INSTR 三个 Web 服务同时启动", flush=True)

        # MK：真实 Web 后台任务 + 同 seed 直接管线，忽略生成时间后逐字段一致。
        mk_id, mk_payload = wait_task(
            mk_base, "/api/assays", {"mechanism": "WT", "species": "C_albicans", "seed": 42,
                                      "weight_kg": 70, "crcl": 90, "critically_ill": False},
            "/api/assays/{task_id}/status", "sample_id", "/api/assays/{task_id}")
        web_report = mk_payload["report"]
        direct_root = OUT / "mk_direct" / mk_id
        (OUT / "mk_direct_runner.py").write_text(
            "from mk_afst.pipeline import run_assay\n"
            "from mk_afst.clinical.pkpd import PatientParams\n"
            f"run_assay({mk_id!r}, 'C_albicans', 'WT', 42, "
            "patient=PatientParams(weight_kg=70.0, crcl_ml_min=90.0, critically_ill=False), "
            f"out_root={str(direct_root)!r}, verbose=False)\n", encoding="utf-8")
        run_process("MK direct same seed", [PYTHON, "-X", "utf8", str(OUT / "mk_direct_runner.py")],
                    MK, "mk_direct_same_seed.log", timeout=1800)
        direct_report = json.loads((direct_root / "report.json").read_text(encoding="utf-8"))
        assert strip_timestamp(web_report) == strip_timestamp(direct_report)
        (OUT / "mk_web_report.json").write_text(
            json.dumps(web_report, ensure_ascii=False, indent=2), encoding="utf-8")
        RESULTS["checks"]["mk_web"] = {"sample_id": mk_id, "seed": 42,
                                       "web_direct_equal_except_generated_at": True}

        # HM：完整面板、PK 单模块、非法输入、批验证和 Web/CLI 同 seed。
        hm_all_id, hm_all = wait_task(
            hm_base, "/api/panel", {"mechanism": "WT", "weight_kg": 70, "seed": 42, "module": "all"},
            "/api/panel/{task_id}/status", "panel_id", "/api/panel/{task_id}")
        hm_pk_id, hm_pk = wait_task(
            hm_base, "/api/panel", {"mechanism": "WT", "weight_kg": 70, "seed": 42, "module": "pk"},
            "/api/panel/{task_id}/status", "panel_id", "/api/panel/{task_id}")
        assert hm_pk.get("module_B_pk") and not hm_pk.get("module_A_serum") and not hm_pk.get("module_C_immune")
        assert hm_pk["module_B_pk"] == hm_all["module_B_pk"]
        invalid_module = http_json(hm_base, "/api/panel", {"module": "bad"})[0]
        invalid_weight = http_json(hm_base, "/api/panel", {"weight_kg": 0})[0]
        assert invalid_module == invalid_weight == 422

        batch_text = run_process("HM batch", [PYTHON, "-X", "utf8", "-m", "hm_afst.pipeline", "batch"],
                                 HM, "hm_batch.log")
        batch = json.loads(batch_text)
        assert batch["status"] == "incomplete"
        assert (batch["fluconazole"]["consistent"], batch["fluconazole"]["unquantifiable"],
                batch["fluconazole"]["inconsistent"]) == (6, 0, 0)
        assert (batch["micafungin"]["consistent"], batch["micafungin"]["unquantifiable"],
                batch["micafungin"]["inconsistent"]) == (4, 2, 0)

        hm_cli_home = OUT / "hm_cli_home"
        (OUT / "hm_cli_runner.py").write_text(
            "import sys\nimport hm_afst.pipeline as pipeline\n"
            f"pipeline.REPO_ROOT = {str(hm_cli_home)!r}\n"
            "sys.argv = ['hm_afst.pipeline', 'demo', '--mechanism', 'WT', '--seed', '42', '--module', 'pk']\n"
            "pipeline.main()\n", encoding="utf-8")
        run_process("HM CLI PK", [PYTHON, "-X", "utf8", str(OUT / "hm_cli_runner.py")],
                    HM, "hm_cli.log")
        cli_paths = list(hm_cli_home.glob("runs/*/report.json"))
        assert len(cli_paths) == 1
        cli_report = json.loads(cli_paths[0].read_text(encoding="utf-8"))
        assert cli_report["module_B_pk"] == hm_pk["module_B_pk"]
        (OUT / "hm_all_report.json").write_text(
            json.dumps(hm_all, ensure_ascii=False, indent=2), encoding="utf-8")
        RESULTS["checks"]["hm"] = {
            "all_panel_id": hm_all_id, "pk_panel_id": hm_pk_id,
            "module_pk_only": True, "invalid_module_http": invalid_module,
            "invalid_weight_http": invalid_weight, "batch_status": batch["status"],
            "fluconazole": batch["fluconazole"], "micafungin": batch["micafungin"],
            "web_cli_pk_equal": True,
            "wt_seed42_micafungin": {
                "truth_mic": hm_all["truth_mic"]["micafungin"],
                "shift_index": hm_all["module_A_shift_index"].get("micafungin"),
                "log_change_48h": hm_all["module_B_pk"]["micafungin"]["log_change_48h"],
            },
        }
        print("[PASS] HM 真实 HTTP、异常输入、批验证与 Web/CLI 一致性", flush=True)

        # INSTR：标称接口、异常边界和未决状态。
        nominal = {
            "step": http_json(instr_base, "/api/droplet/step?nozzle_depth=60&factor=2.2"),
            "ff": http_json(instr_base, "/api/droplet/ff?orifice=60&depth=60&qd=40&qc=160"),
            "flow": http_json(instr_base, "/api/flow", {
                "pressure_mbar": 50, "channel_L_mm": 30, "channel_w_um": 120,
                "channel_h_um": 60, "phase": "RPMI"}),
            "poisson": http_json(instr_base, "/api/poisson?cells=20&vol=0.5"),
            "layout": http_json(instr_base, "/api/chip/layout"),
            "mask": http_json(instr_base, "/api/chip/mask"),
            "workflow": http_json(instr_base, "/api/workflow"),
            "bom": http_json(instr_base, "/api/bom"),
            "curve_step": http_json(instr_base, "/api/droplet/curve?type=step"),
            "curve_ff": http_json(instr_base, "/api/droplet/curve?type=ff"),
            "layoutv2": http_json(instr_base, "/api/chip/layoutv2"),
        }
        assert all(code == 200 for code, _ in nominal.values()), nominal
        assert nominal["curve_step"][1]["type"] == "step_emulsification"
        assert nominal["curve_ff"][1]["type"] == "flow_focusing"
        assert abs(nominal["flow"][1]["reynolds_number"] - 4.871111) < 1e-6
        boundaries = {
            "step_zero_depth": http_json(instr_base, "/api/droplet/step?nozzle_depth=0&factor=2.2")[0],
            "step_negative_depth": http_json(instr_base, "/api/droplet/step?nozzle_depth=-60&factor=2.2")[0],
            "ff_zero_qc": http_json(instr_base, "/api/droplet/ff?qd=40&qc=0")[0],
            "ff_negative_qd": http_json(instr_base, "/api/droplet/ff?qd=-40&qc=160")[0],
            "ff_unknown_phase": http_json(instr_base, "/api/droplet/ff?qd=40&qc=160&phase=UNKNOWN")[0],
            "flow_zero_height": http_json(instr_base, "/api/flow", {
                "pressure_mbar": 50, "channel_L_mm": 30, "channel_w_um": 120,
                "channel_h_um": 0, "phase": "RPMI"})[0],
            "flow_bad_geometry": http_json(instr_base, "/api/flow", {
                "pressure_mbar": 50, "channel_L_mm": 30, "channel_w_um": 30,
                "channel_h_um": 60, "phase": "RPMI"})[0],
            "flow_unknown_phase": http_json(instr_base, "/api/flow", {
                "pressure_mbar": 50, "channel_L_mm": 30, "channel_w_um": 120,
                "channel_h_um": 60, "phase": "UNKNOWN"})[0],
            "poisson_zero_volume": http_json(instr_base, "/api/poisson?cells=20&vol=0")[0],
            "poisson_negative_cells": http_json(instr_base, "/api/poisson?cells=-1&vol=0.5")[0],
            "curve_unknown_type": http_json(instr_base, "/api/droplet/curve?type=UNKNOWN")[0],
        }
        assert all(code == 422 for code in boundaries.values()), boundaries

        # 只验证 INSTR layout 能被 MK 外部布局加载器读取，不宣称科研映射已确认。
        layout_dir = OUT / "layout_contract"
        layout_dir.mkdir()
        layout_text = json.dumps(nominal["layoutv2"][1], ensure_ascii=False)
        (layout_dir / "layout.json").write_text(layout_text, encoding="utf-8")
        (OUT / "layout_reader.py").write_text(
            "import json\nfrom mk_afst.pipeline import load_external_layout\n"
            f"layout, meta = load_external_layout({str(layout_dir)!r})\n"
            "print(json.dumps({'n_chambers': len(layout.chambers_list), 'drugs': layout.drugs, "
            "'n_frames': layout.n_frames, 'interval_min': layout.interval_min}, ensure_ascii=False))\n",
            encoding="utf-8")
        layout_read = json.loads(run_process(
            "INSTR layout -> MK loader", [PYTHON, "-X", "utf8", str(OUT / "layout_reader.py")],
            MK, "layout_contract.log"))
        assert layout_read["n_chambers"] == 32 and len(layout_read["drugs"]) == 3
        assert layout_read["n_frames"] == 16 and layout_read["interval_min"] == 15.0
        assert nominal["layoutv2"][1]["compatibility"]["status"] == "pending_scientific_confirmation"
        assert nominal["workflow"][1]["timing_status"] == "pending_scientific_confirmation"
        (OUT / "instr_nominal.json").write_text(
            json.dumps({k: v[1] for k, v in nominal.items()}, ensure_ascii=False, indent=2), encoding="utf-8")
        RESULTS["checks"]["instr"] = {
            "nominal_http": {k: v[0] for k, v in nominal.items()}, "boundaries_http": boundaries,
            "reynolds_number": nominal["flow"][1]["reynolds_number"],
            "step_diameter_um": nominal["step"][1]["diameter_um"],
            "step_volume_nL": nominal["step"][1]["volume_nL"],
            "ff_diameter_um": nominal["ff"][1]["diameter_um"],
            "ff_volume_nL": nominal["ff"][1]["volume_nL"],
            "flow_uL_per_h": nominal["flow"][1]["flow_uL_per_h"],
            "layout_status": nominal["layoutv2"][1]["compatibility"]["status"],
            "timing_status": nominal["workflow"][1]["timing_status"],
            "workflow_total_min": nominal["workflow"][1]["total_min"],
            "layout_to_mk_schema_readable": True, "mk_layout_read": layout_read,
        }
        print("[PASS] INSTR 11/11 正常接口、11/11 异常输入与 MK 布局读取", flush=True)
        RESULTS["status"] = "PASS"
    except Exception:
        failure = traceback.format_exc()
        RESULTS["status"] = "FAIL"
        RESULTS["error"] = failure
    finally:
        stopped = []
        for name, proc, handle, _base in reversed(servers):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=15)
            handle.close()
            stopped.append({"name": name, "returncode": proc.returncode})
        RESULTS["servers_stopped"] = stopped
        RESULTS["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (OUT / "joint_results.json").write_text(
            json.dumps(RESULTS, ensure_ascii=False, indent=2), encoding="utf-8")
    if failure:
        print(failure, flush=True)
        raise SystemExit(1)
    print("THREE_PLATFORM_JOINT_REGRESSION = PASS", flush=True)
    print(f"现场结果：{OUT / 'joint_results.json'}", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
