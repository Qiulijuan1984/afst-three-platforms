# -*- coding: utf-8 -*-
"""HM 批验证与 Web 工程契约回归测试。"""
import importlib.util
import os
import sys

import pytest
from pydantic import ValidationError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MK = os.path.join(os.path.dirname(ROOT), "mk_afst")
for path in (ROOT, MK):
    if path not in sys.path:
        sys.path.insert(0, path)

import hm_afst.analyze as analyze
import hm_afst.report as report
import mk_afst.sim.cell_sim as cell_sim
from hm_afst.pipeline import _shift_status

APP_PATH = os.path.join(ROOT, "webapp", "app.py")
APP_SPEC = importlib.util.spec_from_file_location("hm_webapp_app", APP_PATH)
hm_web = importlib.util.module_from_spec(APP_SPEC)
sys.modules[APP_SPEC.name] = hm_web
APP_SPEC.loader.exec_module(hm_web)


def test_unquantifiable_shift_is_not_consistent():
    assert _shift_status(None, 4, "min") == "unquantifiable"
    assert _shift_status(4, 4, "min") == "consistent"
    assert _shift_status(3.9, 4, "min") == "inconsistent"
    assert _shift_status(None, 2, "max") == "unquantifiable"
    assert _shift_status(2, 2, "max") == "consistent"
    assert _shift_status(2.1, 2, "max") == "inconsistent"


@pytest.mark.parametrize("module,expected", [
    ("serum", {"serum"}),
    ("pk", {"pk"}),
    ("immune", {"immune"}),
    ("all", {"serum", "pk", "immune"}),
])
def test_panel_runs_only_requested_module(monkeypatch, module, expected):
    calls = []
    saved = {}
    truth = {"fluconazole": 0.25, "micafungin": 0.06, "amphotericin_b": 0.5}

    class FakeStrain:
        def __init__(self, *args, **kwargs):
            pass

        def mic_profile(self):
            return truth

    def fake_serum(*args, **kwargs):
        calls.append("serum")
        return {"serum": {}}, {"serum": None}, []

    def fake_pk(*args, **kwargs):
        calls.append("pk")
        return {"pk": {}}

    def fake_immune(*args, **kwargs):
        calls.append("immune")
        return {"immune": {}}

    def fake_save(result, out_dir):
        saved["result"] = result
        saved["out_dir"] = out_dir
        return os.path.join(out_dir, "report.md")

    monkeypatch.setattr(cell_sim, "Strain", FakeStrain)
    monkeypatch.setattr(analyze, "serum_shift_analysis", fake_serum)
    monkeypatch.setattr(analyze, "pk_dynamic_analysis", fake_pk)
    monkeypatch.setattr(analyze, "immune_analysis", fake_immune)
    monkeypatch.setattr(report, "save_report", fake_save)

    sid = f"TEST-{module}"
    hm_web.TASKS[sid] = {"status": "running", "started": 0.0, "error": None}
    hm_web._run_panel_task(sid, hm_web.PanelRequest(module=module))

    assert set(calls) == expected
    assert hm_web.TASKS[sid]["status"] == "done"
    result = saved["result"]
    assert bool(result.serum) == ("serum" in expected)
    assert bool(result.pk) == ("pk" in expected)
    assert bool(result.immune) == ("immune" in expected)
    hm_web.TASKS.pop(sid, None)


def test_panel_rejects_unknown_module_and_nonpositive_weight():
    with pytest.raises(ValidationError):
        hm_web.PanelRequest(module="unknown")
    with pytest.raises(ValidationError):
        hm_web.PanelRequest(weight_kg=0)


def test_panel_ids_do_not_collide_within_same_second(monkeypatch):
    monkeypatch.setattr(hm_web, "_run_panel_task", lambda sid, req: None)
    hm_web.TASKS.clear()
    first = hm_web.create_panel(hm_web.PanelRequest(mechanism="WT"))
    second = hm_web.create_panel(hm_web.PanelRequest(mechanism="WT"))
    assert first["panel_id"] != second["panel_id"]
    assert set(hm_web.TASKS) == {first["panel_id"], second["panel_id"]}
    hm_web.TASKS.clear()
