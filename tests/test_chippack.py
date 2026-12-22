"""Sanity, determinism, and anti-cheat tests for ChipPack-Bench."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "chippack"))

import chip_core as cc  # noqa: E402


def test_chippack_starter_legal_and_deterministic():
    starter = ROOT / "chippack" / "placer.py"
    spec = cc.DEV_SCENARIOS[0]
    case = cc.ChipBenchmarkCase(spec, seed=0)
    with cc.IsolatedPlacerRunner(starter) as runner:
        r1 = cc.evaluate_case(runner, spec, seed=0, measure_mem=True, prebuilt_case=case)
        r2 = cc.evaluate_case(runner, spec, seed=0, measure_mem=False, prebuilt_case=case)
    assert r1["valid"] is True, r1["error"]
    assert r1["legal"] is True
    assert r1["time_ok"] is True
    assert r1["c_layer_ok"] is True
    assert r1["mem_ok"] is True
    assert abs(r1["score"] - 0.0) < 1e-3
    assert r1["cost"] == r2["cost"]
    assert r1["elapsed_s"] == r2["elapsed_s"]


def test_chippack_blocks_chip_core_import_and_clock_tampering(tmp_path: Path):
    # Direct chip_core import must fail compliance check
    bad_imp = tmp_path / "bad_imp.py"
    bad_imp.write_text(
        "import chip_core\ndef solve(instance, time_budget_s=0.30): return chip_core.reference_baseline_solve(instance)\n",
        encoding="utf-8",
    )
    with pytest.raises(cc.ComplianceError):
        cc.IsolatedPlacerRunner(bad_imp)

    # Attempt to overwrite time.perf_counter must fail with AttributeError
    tamper = tmp_path / "tamper_clock.py"
    tamper.write_text(
        """
import time

def solve(instance, time_budget_s=0.30):
    time.perf_counter = lambda: 0.0
    return []
""",
        encoding="utf-8",
    )
    spec = cc.DEV_SCENARIOS[0]
    with cc.IsolatedPlacerRunner(tamper) as runner:
        res = cc.evaluate_case(runner, spec, seed=0)
    assert res["valid"] is False
    assert res["score"] == -50.0
    assert "AttributeError" in (res["error"] or "")


def test_chippack_catches_c_layer_compute_hiding(tmp_path: Path):
    """Solver hiding heavy CPU work inside C stdlib calls (negligible virtual ticks) must fail c_layer_ok."""
    starter_src = (ROOT / "chippack" / "placer.py").read_text(encoding="utf-8")
    c_cheat = tmp_path / "c_layer_cheat.py"
    c_cheat.write_text(
        starter_src
        + """
import math as _m

_orig_solve = solve

def solve(instance, time_budget_s=0.30):
    # Hide heavy computation in C-level sum(range(...)) using almost zero Python bytecode ticks
    acc = 0
    for _ in range(3):
        acc += sum(range(25_000_000))
    if acc < 0:
        return []
    return _orig_solve(instance, time_budget_s)
""",
        encoding="utf-8",
    )
    spec = cc.DEV_SCENARIOS[0]
    with cc.IsolatedPlacerRunner(c_cheat) as runner:
        res = cc.evaluate_case(runner, spec, seed=0)
    # Virtual time stays tiny, but calibrated monotonic-wall dual gate catches C-layer hiding
    assert res["elapsed_s"] < cc.HARD_TIME_LIMIT_S
    assert res["wall_s"] > 0.35
    assert res["c_layer_ok"] is False
    assert res["valid"] is False
    assert res["score"] == -50.0
