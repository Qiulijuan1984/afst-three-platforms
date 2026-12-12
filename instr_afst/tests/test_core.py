# -*- coding: utf-8 -*-
"""INSTR 核心公式、边界与未决布局状态回归测试。"""
import json
import math
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dt.core import (ChipDesign, channel_resistance, droplet_flow_focusing,
                     droplet_step_emulsification, poisson_loading,
                     pressure_to_flow, ulh_from_m3s)


def test_nominal_pressure_flow_matches_independent_calculation():
    mu, length, width, height, dp = 0.00075, 0.030, 120e-6, 60e-6, 5000.0
    expected_r = 12 * mu * length / (width * height ** 3 * (1 - 0.63 * height / width))
    expected_q = dp / expected_r
    assert channel_resistance(mu, length, width, height) == pytest.approx(expected_r)
    assert pressure_to_flow(dp, mu, length, width, height) == pytest.approx(expected_q)
    assert ulh_from_m3s(expected_q) == pytest.approx(1183.68)


def test_reverse_pressure_is_signed_but_geometry_remains_valid():
    q = pressure_to_flow(-5000.0, 0.00075, 0.030, 120e-6, 60e-6)
    assert q < 0
    assert math.isfinite(q)


def test_nominal_droplet_formulas_match_independent_calculation():
    step = droplet_step_emulsification(60, 2.2)
    assert step.diameter_um == pytest.approx(132.0)
    assert step.volume_nL == pytest.approx(math.pi / 6 * 132.0 ** 3 / 1e6)
    assert "设计目标" in step.notes[-1]

    ff = droplet_flow_focusing(60, 60, 40, 160, "RPMI")
    expected_volume = 60 * (1 + 2 * 40 / 160) * 60 * 60 / 1e6
    assert ff.volume_nL == pytest.approx(expected_volume)
    assert ff.diameter_um == pytest.approx((6 * expected_volume * 1e6 / math.pi) ** (1 / 3))


def test_nominal_poisson_matches_independent_calculation():
    result = poisson_loading(20, 0.5)
    assert result["required_conc_CFU_per_mL"] == pytest.approx(40_000_000)
    assert result["p_empty"] == pytest.approx(math.exp(-20))
    assert result["distribution_sum"] == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("args", [
    (0, 0.03, 120e-6, 60e-6),
    (0.00075, 0, 120e-6, 60e-6),
    (0.00075, 0.03, 0, 60e-6),
    (0.00075, 0.03, 120e-6, 0),
    (0.00075, 0.03, 30e-6, 60e-6),
    (float("nan"), 0.03, 120e-6, 60e-6),
])
def test_channel_rejects_invalid_geometry_and_viscosity(args):
    with pytest.raises(ValueError):
        channel_resistance(*args)


@pytest.mark.parametrize("kwargs", [
    {"nozzle_depth_um": 0},
    {"nozzle_depth_um": -60},
    {"size_factor": 0},
    {"size_factor": float("nan")},
])
def test_step_rejects_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        droplet_step_emulsification(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"q_cont_ulh": 0},
    {"q_disp_ulh": 0},
    {"q_disp_ulh": -40},
    {"orifice_w_um": 0},
    {"depth_um": -60},
    {"phase": "UNKNOWN"},
])
def test_flow_focusing_rejects_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        droplet_flow_focusing(**kwargs)


@pytest.mark.parametrize("cells,volume", [(-1, 0.5), (20, 0), (20, -0.5), (float("inf"), 0.5)])
def test_poisson_rejects_invalid_inputs(cells, volume):
    with pytest.raises(ValueError):
        poisson_loading(cells, volume)


def test_poisson_allows_zero_target_cells():
    result = poisson_loading(0, 0.5)
    assert result["required_conc_CFU_per_mL"] == 0
    assert result["distribution"] == {"0": 1.0}


def test_layout_discloses_unresolved_compatibility_without_changing_parameters():
    spec = json.loads(ChipDesign().layout_json_v2())
    assert spec["compatibility"]["status"] == "pending_scientific_confirmation"
    assert spec["droplet_volume_pL"] == 500
    assert spec["imaging"] == {"n_frames": 16, "interval_min": 15,
                               "pixels_per_um": 1.2, "modality": "brightfield"}
    assert len(spec["compatibility"]["warnings"]) >= 3
