# -*- coding: utf-8 -*-
"""INSTR Web/API 与 MK 外部布局解析回归测试。"""
import importlib.util
import json
import os
import sys

import pytest
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MK = os.path.join(os.path.dirname(ROOT), "mk_afst")
for path in (ROOT, MK):
    if path not in sys.path:
        sys.path.insert(0, path)

APP_PATH = os.path.join(ROOT, "webapp", "app.py")
APP_SPEC = importlib.util.spec_from_file_location("instr_webapp_app", APP_PATH)
web = importlib.util.module_from_spec(APP_SPEC)
sys.modules[APP_SPEC.name] = web
APP_SPEC.loader.exec_module(web)
client = TestClient(web.app)


def test_nominal_api_contracts():
    assert client.get("/").status_code == 200
    assert client.get("/docs").status_code == 200
    assert client.get("/api/droplet/step").json()["volume_nL"] == pytest.approx(1.2043)
    assert client.get("/api/droplet/ff").json()["volume_nL"] == pytest.approx(0.324)
    flow = client.post("/api/flow", json={"pressure_mbar": 50}).json()
    assert flow["flow_uL_per_h"] == pytest.approx(1183.68)
    assert flow["velocity_mm_per_s"] == pytest.approx(45.667)
    assert flow["reynolds_number"] == pytest.approx(4.871111)
    assert "不属于 Re<<1" in flow["regime_note"]
    poisson = client.get("/api/poisson?cells=20&vol=0.5").json()
    assert poisson["required_conc_CFU_per_mL"] == 40_000_000
    assert poisson["distribution_sum"] == pytest.approx(1.0, abs=1e-10)


def test_droplet_curve_dispatches_requested_model():
    step = client.get("/api/droplet/curve?type=step")
    assert step.status_code == 200
    body = step.json()
    assert body["type"] == "step_emulsification"
    assert len(body["size_factor"]) == len(body["diameter_um"]) == 20
    assert body["diameter_um"][0] == pytest.approx(96.0)
    assert body["diameter_um"][-1] == pytest.approx(180.0)

    ff = client.get("/api/droplet/curve?type=ff").json()
    assert ff["type"] == "flow_focusing"
    assert len(ff["Qd/Qc"]) == len(ff["diameter_um"]) == 20


@pytest.mark.parametrize("path", [
    "/api/droplet/step?nozzle_depth=0",
    "/api/droplet/step?nozzle_depth=-60",
    "/api/droplet/ff?qd=40&qc=0",
    "/api/droplet/ff?qd=-40&qc=160",
    "/api/droplet/ff?phase=UNKNOWN",
    "/api/droplet/curve?type=UNKNOWN",
    "/api/poisson?cells=-1&vol=0.5",
    "/api/poisson?cells=20&vol=0",
])
def test_invalid_get_requests_return_422(path):
    response = client.get(path)
    assert response.status_code == 422
    assert response.json()["detail"]


@pytest.mark.parametrize("payload", [
    {"channel_h_um": 0},
    {"channel_w_um": 30, "channel_h_um": 60},
    {"phase": "UNKNOWN"},
    {"channel_L_mm": 0},
])
def test_invalid_flow_requests_return_422(payload):
    response = client.post("/api/flow", json=payload)
    assert response.status_code == 422
    assert response.json()["detail"]


def test_layout_is_mk_parseable_and_discloses_pending_design(tmp_path):
    response = client.get("/api/chip/layoutv2")
    assert response.status_code == 200
    spec = response.json()
    assert spec["compatibility"]["status"] == "pending_scientific_confirmation"
    (tmp_path / "layout.json").write_text(response.text, encoding="utf-8")

    from mk_afst.pipeline import load_external_layout
    layout, meta = load_external_layout(str(tmp_path))
    assert layout.n_frames == 16
    assert layout.interval_min == 15
    assert layout.pixels_per_um == 1.2
    assert len(layout.chambers_list) == len(spec["chambers"])
    assert meta == {}


def test_workflow_discloses_timing_definition_pending():
    response = client.get("/api/workflow")
    assert response.status_code == 200
    body = response.json()
    assert body["timing_status"] == "pending_scientific_confirmation"
    assert "225min" in body["timing_note"]
    assert body["total_min"] == 252.0
