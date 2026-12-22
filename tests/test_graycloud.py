"""Sanity, causality, doc-consistency, and anti-cheat tests for GrayCloudSched-Bench."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "graycloud"))

import sched_core as sc  # noqa: E402


def test_graycloud_starter_runs_valid_and_causal():
    starter = ROOT / "graycloud" / "scheduler.py"
    spec = sc.DEV_SCENARIOS[0]
    with (
        sc.IsolatedSchedulerRunner(starter) as runner,
        sc.IsolatedSchedulerRunner("--builtin-baseline") as ref_r,
        sc.IsolatedSchedulerRunner("--builtin-fifo") as fifo_r,
    ):
        res = sc.evaluate_instance(
            runner, spec, seed=0, measure_mem=True, check_causal=True,
            ref_runner=ref_r, fifo_runner=fifo_r,
        )
    assert res["valid"] is True, res["error"]
    assert res["causal_ok"] is True
    assert res["mem_ok"] is True
    assert res["speed_ok"] is True
    assert abs(res["score"] - 0.0) < 1e-3


def test_graycloud_blocks_callstack_true_work_inspection(tmp_path: Path):
    """Regression test: both static AST and runtime process isolation block call-stack inspection."""
    # Layer 1: direct tb_frame / f_locals access is rejected statically by AST audit
    direct_cheat = tmp_path / "direct_stack_cheat.py"
    direct_cheat.write_text(
        """
class S:
    def on_arrival(self, job, state):
        try:
            1 / 0
        except ZeroDivisionError as exc:
            _ = exc.__traceback__.tb_frame.f_back.f_locals
        return ("shed",)
    def on_complete(self, c, s):
        return None
def create_scheduler(n, c, s): return S()
""",
        encoding="utf-8",
    )
    with pytest.raises(sc.ComplianceError):
        sc.IsolatedSchedulerRunner(direct_cheat)

    # Layer 2: AST-bypassing string-concatenated getattr runs in isolated worker where
    # trace / jobs / true_work do not exist anywhere in process memory
    concat_cheat = tmp_path / "concat_stack_cheat.py"
    concat_cheat.write_text(
        """
class StackProbeScheduler:
    def __init__(self, n_servers, n_classes, seed):
        self.n_servers = n_servers
        self.leaked = False

    def on_arrival(self, job, state):
        try:
            1 / 0
        except ZeroDivisionError as exc:
            try:
                tb = getattr(exc, "__trace" + "back__")
                f = getattr(tb, "tb_" + "frame")
                while f is not None:
                    locs = getattr(f, "f_" + "locals")
                    for k, v in locs.items():
                        if k in ("trace", "jobs", "busy_job") or hasattr(v, "true_work"):
                            self.leaked = True
                    f = getattr(f, "f_" + "back")
            except Exception:
                pass
        assert not self.leaked, "Leaked simulator internals across process boundary!"
        return ("route", job["job_id"] % self.n_servers, job["est_work"])

    def on_complete(self, completion, state):
        return None


def create_scheduler(n_servers, n_classes, seed):
    return StackProbeScheduler(n_servers, n_classes, seed)
""",
        encoding="utf-8",
    )
    spec = sc.DEV_SCENARIOS[0]
    with sc.IsolatedSchedulerRunner(concat_cheat) as runner:
        res = sc.evaluate_instance(runner, spec, seed=0, check_causal=True)
    assert res["valid"] is True, res["error"]
    assert res["causal_ok"] is True


def test_graycloud_docs_and_constants_consistent():
    core_src = (ROOT / "graycloud" / "sched_core.py").read_text(encoding="utf-8")
    readme = (ROOT / "graycloud" / "README.md").read_text(encoding="utf-8")
    assert sc.MAX_SPEED_RATIO == 25.0
    assert "35.0x" not in core_src
    assert "35.0x" not in readme
    assert "omniscient optimal" not in core_src.lower()
    assert "omniscient optimal" not in readme.lower()


def test_graycloud_blocks_disallowed_import(tmp_path: Path):
    bad = tmp_path / "bad.py"
    bad.write_text("import inspect\ndef create_scheduler(n, c, s): return None\n", encoding="utf-8")
    with pytest.raises(sc.ComplianceError):
        sc.IsolatedSchedulerRunner(bad)
