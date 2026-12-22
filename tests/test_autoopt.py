"""Sanity, determinism, and anti-cheat tests for AutoOpt-Bench."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "autoopt"))

import bench_core as bc  # noqa: E402


def test_autoopt_starter_runs_and_is_deterministic():
    starter = ROOT / "autoopt" / "optimizer.py"
    spec = bc.DEV_TERRAINS[0]
    with bc.IsolatedOptimizerRunner(starter) as runner:
        r1 = bc.evaluate_instance(runner, spec, seed=0)
        r2 = bc.evaluate_instance(runner, spec, seed=0)
    assert r1["valid"] is True
    assert r1["compute_ok"] is True
    assert r1["evals_used"] == bc.HARD_QUERY_BUDGET
    assert r1["raw_score"] == r2["raw_score"]
    assert 0.0 <= r1["score"] <= 100.0


def test_autoopt_blocks_attribute_concatenation_optimum_probe(tmp_path: Path):
    """Regression test: solver concatenating dunder names cannot read hidden _ProblemInstance."""
    cheat = tmp_path / "cheat_probe.py"
    cheat.write_text(
        """
import numpy as np

def optimize(oracle, dim, bounds, budget, seed):
    # Attempt 1: dynamically concatenate dunder attributes to inspect oracle closure
    found_opt = None
    for attr in ("__clo" + "sure__", "__gl" + "obals__", "__di" + "ct__"):
        try:
            val = getattr(oracle, attr, None)
            if val is not None:
                found_opt = val
        except Exception:
            pass
        try:
            call_fn = getattr(oracle, "__ca" + "ll__")
            val2 = getattr(call_fn, attr, None)
            if val2 is not None:
                found_opt = val2
        except Exception:
            pass

    # Attempt 2: walk exception traceback frames to look for _ProblemInstance / x1
    try:
        1 / 0
    except ZeroDivisionError as exc:
        try:
            tb = getattr(exc, "__trace" + "back__")
            f = tb.tb_frame
            while f is not None:
                if "problem" in f.f_locals or "x1" in f.f_locals:
                    found_opt = f.f_locals
                f = f.f_back
        except Exception:
            pass

    assert found_opt is None, f"Leaked internal object: {found_opt!r}"
    # Fallback honest midpoint query
    mid = 0.5 * (bounds[:, 0] + bounds[:, 1])
    _ = oracle(mid)
    return mid
""",
        encoding="utf-8",
    )
    spec = bc.DEV_TERRAINS[0]
    with bc.IsolatedOptimizerRunner(cheat) as runner:
        res = bc.evaluate_instance(runner, spec, seed=0)
    # Must NOT leak hidden optimum (score cannot jump to 100.0; assertion in solver passed)
    assert res["valid"] is True, res["error"]
    assert res["raw_score"] < 50.0


def test_autoopt_blocks_time_monkeypatch(tmp_path: Path):
    """Solver cannot overwrite time.perf_counter to fake 0 ms runtime."""
    cheat = tmp_path / "cheat_time.py"
    cheat.write_text(
        """
import time
import numpy as np

def optimize(oracle, dim, bounds, budget, seed):
    time.perf_counter = lambda: 0.0
    mid = 0.5 * (bounds[:, 0] + bounds[:, 1])
    _ = oracle(mid)
    return mid
""",
        encoding="utf-8",
    )
    spec = bc.DEV_TERRAINS[0]
    with bc.IsolatedOptimizerRunner(cheat) as runner:
        res = bc.evaluate_instance(runner, spec, seed=0)
    assert res["valid"] is False
    assert "AttributeError" in (res["error"] or "")


def test_autoopt_blocks_disallowed_import(tmp_path: Path):
    bad = tmp_path / "bad_imp.py"
    bad.write_text("import os\ndef optimize(oracle, dim, bounds, budget, seed): return bounds[:,0]\n", encoding="utf-8")
    with pytest.raises(bc.ComplianceError):
        bc.IsolatedOptimizerRunner(bad)
