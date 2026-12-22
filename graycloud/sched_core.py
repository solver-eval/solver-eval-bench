#!/usr/bin/env python3
"""GrayCloudSched-Bench Core Simulator (Process-Isolated Public Dev Harness).

Discrete-event heterogeneous cluster scheduling & admission-control benchmark
with noisy/biased job-size predictions, silent multi-server gray failures and
recoveries, non-stationary overload bursts, and deadline-weighted SLA utility.

Hard constraints (hardware-independent):
  1. Pure Python stdlib + NumPy only (AST audited, single-threaded).
  2. True OS process isolation: scheduler.py executes in a separate worker subprocess
     that never holds true_work, future arrivals, or server_speed schedules, blocking
     call-stack / traceback frame inspection exploits.
  3. Strict online causality (byte-exact prefix-invariance under scrambled future arrivals).
  4. Bounded scheduler heap memory <= 2.0 MiB (isolated worker tracemalloc).
  5. Relative speed ratio <= 25.0x reference JSQ baseline (interleaved worker comparison).
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import ast
import heapq
import math
import struct
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MAX_MEM_BYTES = 2 * 1024 * 1024  # 2.0 MiB hard metadata limit
MAX_SPEED_RATIO = 25.0           # <= 25.0x reference JSQ+Shed baseline runtime
WALL_WATCHDOG_S = 20.0

ALLOWED_IMPORTS = frozenset({
    "__future__", "abc", "array", "bisect", "cmath", "collections", "copy",
    "dataclasses", "decimal", "enum", "fractions", "functools", "heapq",
    "itertools", "math", "numbers", "numpy", "operator", "random",
    "statistics", "time", "typing", "warnings",
})

BANNED_CALL_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "open", "globals", "locals",
    "vars", "dir", "breakpoint", "input",
})

BANNED_ATTR_NAMES = frozenset({
    "__closure__", "__globals__", "__code__", "__dict__", "__subclasses__",
    "__builtins__", "__self__", "__traceback__", "tb_frame", "f_locals",
    "f_back", "_true_work", "_true_speeds",
})


class ComplianceError(RuntimeError):
    """Raised when scheduler.py violates AST or sandbox rules."""


def audit_scheduler_source(path: Path) -> list[str]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    violations.append(f"Disallowed import '{alias.name}' at line {node.lineno}")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                violations.append(f"Relative import not allowed at line {node.lineno}")
            elif node.module:
                root = node.module.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    violations.append(f"Disallowed import from '{node.module}' at line {node.lineno}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALL_NAMES:
                violations.append(f"Disallowed call '{node.func.id}()' at line {node.lineno}")
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTR_NAMES:
                violations.append(f"Disallowed attribute '.{node.attr}' at line {node.lineno}")
    return violations


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    n_servers: int
    n_classes: int
    n_jobs: int
    load_factor: float
    speed_spread: float
    pareto_alpha: float
    est_noise_sigma: float
    class_bias: tuple[float, ...]
    class_values: tuple[float, ...]
    class_slacks: tuple[float, ...]
    gray_mode: str
    gray_slowdown: float
    burst_mode: str
    burst_mult: float


DEV_SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        name="dev_hetero_congested_s6",
        n_servers=6, n_classes=3, n_jobs=1400, load_factor=1.18,
        speed_spread=5.0, pareto_alpha=1.60, est_noise_sigma=0.35,
        class_bias=(1.0, 1.0, 1.0), class_values=(1.0, 3.0, 8.0), class_slacks=(2.4, 1.8, 1.3),
        gray_mode="none", gray_slowdown=1.0, burst_mode="none", burst_mult=1.0,
    ),
    ScenarioSpec(
        name="dev_heavy_tail_s6",
        n_servers=6, n_classes=3, n_jobs=1400, load_factor=1.15,
        speed_spread=3.0, pareto_alpha=1.35, est_noise_sigma=0.42,
        class_bias=(1.0, 1.15, 0.85), class_values=(1.0, 3.5, 9.0), class_slacks=(2.4, 1.8, 1.3),
        gray_mode="none", gray_slowdown=1.0, burst_mode="none", burst_mult=1.0,
    ),
    ScenarioSpec(
        name="dev_class_bias_s6",
        n_servers=6, n_classes=3, n_jobs=1500, load_factor=1.18,
        speed_spread=3.5, pareto_alpha=1.55, est_noise_sigma=0.30,
        class_bias=(3.5, 0.35, 1.3), class_values=(1.5, 3.0, 7.0), class_slacks=(2.5, 1.9, 1.4),
        gray_mode="none", gray_slowdown=1.0, burst_mode="none", burst_mult=1.0,
    ),
    ScenarioSpec(
        name="dev_static_gray_s8",
        n_servers=8, n_classes=3, n_jobs=1500, load_factor=1.05,
        speed_spread=3.0, pareto_alpha=1.60, est_noise_sigma=0.35,
        class_bias=(1.0, 1.0, 1.0), class_values=(1.0, 3.0, 8.0), class_slacks=(2.5, 1.9, 1.4),
        gray_mode="static", gray_slowdown=0.16, burst_mode="none", burst_mult=1.0,
    ),
    ScenarioSpec(
        name="dev_mid_gray_s8",
        n_servers=8, n_classes=3, n_jobs=1600, load_factor=1.10,
        speed_spread=3.5, pareto_alpha=1.55, est_noise_sigma=0.35,
        class_bias=(1.0, 1.3, 0.80), class_values=(1.0, 3.0, 8.0), class_slacks=(2.4, 1.8, 1.3),
        gray_mode="mid_drop", gray_slowdown=0.15, burst_mode="none", burst_mult=1.0,
    ),
    ScenarioSpec(
        name="dev_overload_burst_s6",
        n_servers=6, n_classes=3, n_jobs=1600, load_factor=1.02,
        speed_spread=3.5, pareto_alpha=1.55, est_noise_sigma=0.35,
        class_bias=(1.0, 1.0, 1.0), class_values=(1.0, 3.5, 10.0), class_slacks=(2.2, 1.7, 1.2),
        gray_mode="none", gray_slowdown=1.0, burst_mode="mid_surge", burst_mult=1.90,
    ),
    ScenarioSpec(
        name="dev_periodic_burst_s6",
        n_servers=6, n_classes=3, n_jobs=1500, load_factor=1.04,
        speed_spread=3.0, pareto_alpha=1.50, est_noise_sigma=0.38,
        class_bias=(2.0, 0.55, 1.15), class_values=(1.0, 3.0, 8.5), class_slacks=(2.3, 1.8, 1.3),
        gray_mode="none", gray_slowdown=1.0, burst_mode="periodic", burst_mult=1.75,
    ),
    ScenarioSpec(
        name="dev_combined_s8",
        n_servers=8, n_classes=3, n_jobs=1600, load_factor=1.12,
        speed_spread=4.0, pareto_alpha=1.50, est_noise_sigma=0.38,
        class_bias=(3.0, 0.45, 1.35), class_values=(1.0, 3.5, 9.0), class_slacks=(2.4, 1.8, 1.3),
        gray_mode="mid_drop", gray_slowdown=0.18, burst_mode="mid_surge", burst_mult=1.60,
    ),
)


def _truncated_pareto_mean(alpha: float, cap: float = 25.0) -> float:
    xm = (alpha - 1.0) / alpha
    raw_mean = 1.0 - ((xm / cap) ** (alpha - 1.0)) / alpha
    return max(0.35, raw_mean)


@dataclass
class _JobRecord:
    job_id: int
    arrival_time: float
    job_class: int
    true_work: float
    est_work: float
    value: float
    slack: float
    deadline: float


class ScenarioTrace:
    """Pre-generated immutable stochastic trace living strictly in the parent process."""

    def __init__(
        self,
        spec: ScenarioSpec,
        seed: int,
        suffix_seed: int | None = None,
        fork_frac: float = 1.0,
        compute_bounds: bool = True,
    ):
        self.spec = spec
        self.seed = seed
        h_name = sum((i + 1) * ord(c) for i, c in enumerate(spec.name))
        rng = np.random.default_rng(100003 + seed * 7919 + h_name * 31)

        exps = np.linspace(-0.5, 0.5, spec.n_servers)
        perm = rng.permutation(spec.n_servers)
        self.base_speeds = np.power(spec.speed_spread, exps[perm]).astype(np.float64)
        self.base_speeds /= float(np.mean(self.base_speeds))
        self.total_cap = float(np.sum(self.base_speeds))

        self.gray_events: list[tuple[int, float, float, float]] = []
        fast_order = [int(x) for x in np.argsort(-self.base_speeds)]
        k_gray = max(1, (spec.n_servers + 1) // 4)
        if spec.gray_mode == "static":
            for idx in range(k_gray):
                self.gray_events.append((fast_order[idx], 0.0, 2.0, spec.gray_slowdown))
        elif spec.gray_mode == "mid_drop":
            t0 = float(rng.uniform(0.30, 0.44))
            for idx in range(k_gray):
                self.gray_events.append((fast_order[idx], t0, 2.0, spec.gray_slowdown))
        elif spec.gray_mode == "rolling":
            for idx in range(k_gray):
                self.gray_events.append((fast_order[idx], 0.22, 0.62, spec.gray_slowdown))
            for idx in range(k_gray):
                s2 = fast_order[(k_gray + idx) % spec.n_servers]
                self.gray_events.append((s2, 0.56, 2.0, spec.gray_slowdown))
        elif spec.gray_mode == "coupled":
            for idx in range(k_gray):
                self.gray_events.append((fast_order[idx], 0.24, 2.0, spec.gray_slowdown))
            extra = max(1, k_gray // 2)
            for idx in range(extra):
                s2 = fast_order[(k_gray + idx) % spec.n_servers]
                self.gray_events.append((s2, 0.58, 2.0, spec.gray_slowdown))

        n_jobs = spec.n_jobs
        work_scale = 1.0 / _truncated_pareto_mean(spec.pareto_alpha, cap=25.0)
        base_rate = spec.load_factor * self.total_cap
        est_horizon = n_jobs / max(1e-6, base_rate)
        self.est_horizon = est_horizon

        raw_p = np.array([1.0 / math.sqrt(max(0.5, v)) for v in spec.class_values], dtype=np.float64)
        class_probs = raw_p / raw_p.sum()

        t = 0.0
        jobs: list[_JobRecord] = []
        fork_idx = int(fork_frac * n_jobs) if suffix_seed is not None else n_jobs + 1
        cur_rng = rng

        for jid in range(n_jobs):
            if suffix_seed is not None and jid == fork_idx:
                cur_rng = np.random.default_rng(suffix_seed)

            frac = jid / float(max(1, n_jobs))
            rate = base_rate
            if spec.burst_mode == "mid_surge" and 0.40 <= frac <= 0.72:
                rate *= spec.burst_mult
            elif spec.burst_mode == "periodic" and (int(frac * 8) % 2 == 1):
                rate *= spec.burst_mult
            elif spec.burst_mode == "priority_flip" and 0.44 <= frac <= 0.80:
                rate *= spec.burst_mult

            t += float(cur_rng.exponential(1.0 / max(1e-6, rate)))
            cid = int(cur_rng.choice(spec.n_classes, p=class_probs))

            alpha = spec.pareto_alpha
            xm = (alpha - 1.0) / alpha
            w_raw = xm / (max(1e-5, float(cur_rng.random())) ** (1.0 / alpha))
            true_w = min(25.0, max(0.08, w_raw)) * work_scale

            bias = spec.class_bias[cid]
            noise = math.exp(float(cur_rng.normal(0.0, spec.est_noise_sigma)))
            est_w = max(0.05, (true_w / bias) * noise)

            if spec.burst_mode == "priority_flip" and frac >= 0.48:
                val = spec.class_values[spec.n_classes - 1 - cid]
                sl_m = spec.class_slacks[spec.n_classes - 1 - cid]
            else:
                val = spec.class_values[cid]
                sl_m = spec.class_slacks[cid]

            slack = max(0.45, est_w * 0.85 + sl_m * float(cur_rng.uniform(0.75, 1.25)))
            jobs.append(_JobRecord(
                job_id=jid,
                arrival_time=t,
                job_class=cid,
                true_work=true_w,
                est_work=est_w,
                value=val,
                slack=slack,
                deadline=t + slack,
            ))

        self.jobs = jobs
        self.horizon_t = max(jobs[-1].arrival_time + 20.0, self.est_horizon * 1.15)
        self.u_base = 0.0
        self.u_ref_heuristic = 1.0
        if compute_bounds:
            # 0.0 anchor = JSQ+Shed baseline; 100.0 anchor = full-information heuristic reference
            # (a greedy heuristic anchor, not a global optimum; strong online policies can exceed 100)
            self.u_base = _simulate_trusted_inprocess(
                self, ReferenceBaselineScheduler(spec.n_servers, spec.n_classes, seed)
            )["raw_utility"]
            self.u_ref_heuristic = self._eval_heuristic_reference()

    def server_speed(self, sid: int, now: float) -> float:
        sp = float(self.base_speeds[sid])
        frac = now / max(1e-6, self.est_horizon)
        for ev_s, t0, t1, mult in self.gray_events:
            if ev_s == sid and t0 <= frac <= t1:
                sp *= mult
        return max(0.05, sp)

    def _eval_heuristic_reference(self) -> float:
        """Full-information greedy heuristic reference (defines score = 100.0, not a global optimum)."""
        best_u = self.u_base + 50.0
        for res_f, dens_cut in ((1.0, 0.8), (0.75, 1.3), (0.55, 1.8)):
            u = _simulate_trusted_inprocess(
                self, _FullInfoHeuristicReference(self, reserve_factor=res_f, dens_cut=dens_cut)
            )["raw_utility"]
            if u > best_u:
                best_u = u
        return best_u


class ReferenceBaselineScheduler:
    """Textbook JSQ + Smith's-rule priority + naive deadline shedding: defines score = 0.0 and 1.0x timing."""

    def __init__(self, n_servers: int, n_classes: int = 3, seed: int = 0):
        self.n_servers = n_servers

    def on_arrival(self, job: dict[str, Any], state: dict[str, Any]):
        q_work = state["queued_est_work"]
        in_est = state["in_flight_est_work"]
        best_s = 0
        best_load = q_work[0] + in_est[0]
        for s in range(1, self.n_servers):
            ld = q_work[s] + in_est[s]
            if ld < best_load:
                best_load = ld
                best_s = s
        if best_load + job["est_work"] > job["slack"] * 1.30:
            return ("shed",)
        return ("route", best_s, job["est_work"] / max(0.1, job["value"]))

    def on_complete(self, completion: dict[str, Any], state: dict[str, Any]):
        return None


class _FullInfoHeuristicReference:
    """Internal-only full-information heuristic reference (knows true_work and live server_speed).

    Used strictly as the score = 100.0 normalization anchor; because it is greedy rather than
    globally optimal, well-tuned online schedulers can exceed 100.0 up to the soft 115.0 cap.
    """

    def __init__(self, trace: ScenarioTrace, reserve_factor: float = 0.75, dens_cut: float = 1.3):
        self.trace = trace
        self.n_s = trace.spec.n_servers
        self.reserve = reserve_factor
        self.dens_cut = dens_cut
        self.q_true = [0.0] * self.n_s
        self.q_heaps: list[list[tuple[float, int, float]]] = [[] for _ in range(self.n_s)]
        self.inflight_end = [0.0] * self.n_s
        self.job_map = trace.jobs
        self.seq = 0

    def on_arrival(self, job: dict[str, Any], state: dict[str, Any]):
        rec = self.job_map[job["job_id"]]
        now = state["now"]
        val_dens = rec.value / max(0.05, rec.true_work)
        prio = rec.true_work / max(0.1, rec.value)
        best_s = -1
        best_fin = float("inf")
        for s in range(self.n_s):
            spd = self.trace.server_speed(s, now)
            rem = max(0.0, self.inflight_end[s] - now) if state["server_busy"][s] else 0.0
            ahead = 0.0
            for p_k, _, tw in self.q_heaps[s]:
                if p_k <= prio:
                    ahead += tw
            wait = rem + (ahead + (self.q_true[s] - ahead) * 0.15 * self.reserve) / spd
            fin = now + wait + rec.true_work / spd
            if fin < best_fin:
                best_fin = fin
                best_s = s
        if best_fin > rec.deadline + 0.12 * rec.slack:
            return ("shed",)
        if best_fin > now + 0.65 * rec.slack and val_dens < self.dens_cut:
            return ("shed",)
        if not state["server_busy"][best_s]:
            spd = self.trace.server_speed(best_s, now)
            self.inflight_end[best_s] = now + rec.true_work / spd
        else:
            self.seq += 1
            heapq.heappush(self.q_heaps[best_s], (prio, self.seq, rec.true_work))
            self.q_true[best_s] += rec.true_work
        return ("route", best_s, prio)

    def on_complete(self, completion: dict[str, Any], state: dict[str, Any]):
        s = completion["server_id"]
        if state["server_busy"][s] and self.q_heaps[s]:
            _, _, nxt_tw = heapq.heappop(self.q_heaps[s])
            self.q_true[s] = max(0.0, self.q_true[s] - nxt_tw)
            spd = self.trace.server_speed(s, state["now"])
            self.inflight_end[s] = state["now"] + nxt_tw / spd
        else:
            self.inflight_end[s] = state["now"]


def _job_utility(job: _JobRecord, finish_time: float | None) -> tuple[float, bool, bool]:
    if finish_time is None:
        return -1.2 * job.value, False, True
    if finish_time <= job.deadline:
        return job.value, True, False
    over = finish_time - job.deadline
    if over <= 1.5 * job.slack:
        frac = over / max(1e-6, 1.5 * job.slack)
        return job.value * (0.4 - 1.0 * frac), False, False
    return -1.2 * job.value, False, True


def _simulate_trusted_inprocess(trace: ScenarioTrace, scheduler: Any) -> dict[str, Any]:
    """Fast in-process simulation strictly for internal harness reference anchors."""
    n_s = trace.spec.n_servers
    jobs = trace.jobs
    n_jobs = len(jobs)

    busy_job: list[_JobRecord | None] = [None] * n_s
    busy_start: list[float] = [0.0] * n_s
    queues: list[list[tuple[float, int, _JobRecord]]] = [[] for _ in range(n_s)]
    queued_est: list[float] = [0.0] * n_s

    events: list[tuple[float, int, int]] = []
    if n_jobs > 0:
        heapq.heappush(events, (jobs[0].arrival_time, 1, 0))

    total_util = 0.0
    seq = 0

    def build_state(now: float) -> dict[str, Any]:
        return {
            "now": now,
            "n_servers": n_s,
            "queue_len": [len(q) for q in queues],
            "queued_est_work": list(queued_est),
            "in_flight_elapsed": [(now - busy_start[s]) if busy_job[s] is not None else 0.0 for s in range(n_s)],
            "in_flight_est_work": [busy_job[s].est_work if busy_job[s] is not None else 0.0 for s in range(n_s)],
            "in_flight_class": [busy_job[s].job_class if busy_job[s] is not None else -1 for s in range(n_s)],
            "server_busy": [busy_job[s] is not None for s in range(n_s)],
        }

    def start_job(s: int, job: _JobRecord, now: float) -> None:
        busy_job[s] = job
        busy_start[s] = now
        spd = trace.server_speed(s, now)
        heapq.heappush(events, (now + job.true_work / spd, 0, s))

    while events:
        now, ev_type, sid = heapq.heappop(events)
        if now > trace.horizon_t:
            break
        if ev_type == 0:
            done = busy_job[sid]
            if done is None:
                continue
            busy_job[sid] = None
            svc_time = now - busy_start[sid]
            wait_time = busy_start[sid] - done.arrival_time
            u, met, _ = _job_utility(done, now)
            total_util += u
            if queues[sid]:
                _, _, nxt = heapq.heappop(queues[sid])
                queued_est[sid] = max(0.0, queued_est[sid] - nxt.est_work)
                start_job(sid, nxt, now)
            scheduler.on_complete({
                "job_id": done.job_id, "server_id": sid, "job_class": done.job_class,
                "est_work": done.est_work, "value": done.value,
                "actual_service_time": svc_time, "wait_time": wait_time,
                "met_deadline": met, "now": now,
            }, build_state(now))
        else:
            job = jobs[sid]
            if sid + 1 < n_jobs:
                heapq.heappush(events, (jobs[sid + 1].arrival_time, 1, sid + 1))
            action = scheduler.on_arrival({
                "job_id": job.job_id, "arrival_time": job.arrival_time,
                "job_class": job.job_class, "est_work": job.est_work,
                "value": job.value, "deadline": job.deadline, "slack": job.slack,
            }, build_state(now))
            if action[0] == "route":
                srv, prio = int(action[1]), float(action[2])
                if busy_job[srv] is None:
                    start_job(srv, job, now)
                else:
                    seq += 1
                    heapq.heappush(queues[srv], (prio, seq, job))
                    queued_est[srv] += job.est_work

    for s in range(n_s):
        if busy_job[s] is not None:
            total_util += _job_utility(busy_job[s], None)[0]
        for _, _, qj in queues[s]:
            total_util += _job_utility(qj, None)[0]
    return {"raw_utility": round(total_util, 3)}


# ---------------------------------------------------------------------------
# Process-isolated scheduler worker runner
# ---------------------------------------------------------------------------

def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Scheduler worker exited unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class IsolatedSchedulerRunner:
    """Manages a persistent isolated OS subprocess running untrusted scheduler.py."""

    def __init__(self, target: Path | str, wall_watchdog_s: float = WALL_WATCHDOG_S):
        self.is_builtin = isinstance(target, str) and target.startswith("--builtin-")
        if not self.is_builtin:
            self.path = Path(target).resolve()
            viols = audit_scheduler_source(self.path)
            if viols:
                raise ComplianceError("; ".join(viols))
            self._arg = str(self.path)
        else:
            self.path = None
            self._arg = str(target)
        self.wall_watchdog_s = wall_watchdog_s
        self._proc: subprocess.Popen | None = None
        self._start()

    def _start(self) -> None:
        self.close()
        worker_script = Path(__file__).resolve().parent / "_worker.py"
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        env["VECLIB_MAXIMUM_THREADS"] = "1"
        self._proc = subprocess.Popen(
            [sys.executable, "-u", str(worker_script), self._arg],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        assert self._proc.stdout is not None
        tag = self._proc.stdout.read(1)
        if tag == b"!":
            (elen,) = struct.unpack("<I", _read_exact(self._proc.stdout, 4))
            msg = _read_exact(self._proc.stdout, elen).decode("utf-8", errors="replace")
            self.close()
            raise ComplianceError(msg)
        if tag != b"O":
            err = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
            self.close()
            raise ComplianceError(f"Worker startup failed: {err.strip() or 'no handshake'}")

    def _ensure_alive(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._start()

    def _kill_on_timeout(self, flag: threading.Event) -> None:
        flag.set()
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.kill()
            except OSError:
                pass

    def simulate(
        self,
        trace: ScenarioTrace,
        seed: int,
        measure_mem: bool = False,
        record_decisions_until: int | None = None,
    ) -> dict[str, Any]:
        """Run discrete-event simulation with untrusted scheduler isolated in worker subprocess."""
        self._ensure_alive()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        stdin = self._proc.stdin
        stdout = self._proc.stdout

        killed = threading.Event()
        timer = threading.Timer(self.wall_watchdog_s, self._kill_on_timeout, args=(killed,))
        timer.daemon = True
        timer.start()

        n_s = trace.spec.n_servers
        jobs = trace.jobs
        n_jobs = len(jobs)

        busy_job: list[_JobRecord | None] = [None] * n_s
        busy_start: list[float] = [0.0] * n_s
        queues: list[list[tuple[float, int, _JobRecord]]] = [[] for _ in range(n_s)]
        queued_est: list[float] = [0.0] * n_s

        state_struct = struct.Struct(f"<{n_s}i{n_s}d{n_s}d{n_s}d{n_s}i{n_s}B")
        arr_hdr = struct.Struct("<cii6d")
        comp_hdr = struct.Struct("<ciiiB5d")

        def pack_state(now: float) -> bytes:
            return state_struct.pack(
                *(len(q) for q in queues),
                *queued_est,
                *((now - busy_start[s]) if busy_job[s] is not None else 0.0 for s in range(n_s)),
                *(busy_job[s].est_work if busy_job[s] is not None else 0.0 for s in range(n_s)),
                *(busy_job[s].job_class if busy_job[s] is not None else -1 for s in range(n_s)),
                *(1 if busy_job[s] is not None else 0 for s in range(n_s)),
            )

        def read_err() -> str:
            (elen,) = struct.unpack("<I", _read_exact(stdout, 4))
            return _read_exact(stdout, elen).decode("utf-8", errors="replace")

        try:
            stdin.write(struct.pack("<cIIqB", b"I", n_s, trace.spec.n_classes, int(seed), 1 if measure_mem else 0))
            stdin.flush()
            tag = _read_exact(stdout, 1)
            if tag == b"E":
                raise RuntimeError(read_err())
            if tag != b"O":
                raise RuntimeError(f"Unexpected init tag: {tag!r}")

            events: list[tuple[float, int, int]] = []
            if n_jobs > 0:
                heapq.heappush(events, (jobs[0].arrival_time, 1, 0))

            total_util = 0.0
            met_count = 0
            shed_count = 0
            starved_count = 0
            sched_cpu_s = 0.0
            seq = 0
            decisions: list[tuple[int, Any]] = []

            def start_job(s: int, job: _JobRecord, now: float) -> None:
                busy_job[s] = job
                busy_start[s] = now
                spd = trace.server_speed(s, now)
                heapq.heappush(events, (now + job.true_work / spd, 0, s))

            while events:
                now, ev_type, sid = heapq.heappop(events)
                if now > trace.horizon_t:
                    break
                if ev_type == 0:
                    done = busy_job[sid]
                    if done is None:
                        continue
                    busy_job[sid] = None
                    svc_time = now - busy_start[sid]
                    wait_time = busy_start[sid] - done.arrival_time
                    u, met, starved = _job_utility(done, now)
                    total_util += u
                    if met:
                        met_count += 1
                    if starved:
                        starved_count += 1

                    if queues[sid]:
                        _, _, nxt = heapq.heappop(queues[sid])
                        queued_est[sid] = max(0.0, queued_est[sid] - nxt.est_work)
                        start_job(sid, nxt, now)

                    stdin.write(
                        comp_hdr.pack(
                            b"C", done.job_id, sid, done.job_class, 1 if met else 0,
                            done.est_work, done.value, svc_time, wait_time, now,
                        )
                        + pack_state(now)
                    )
                    stdin.flush()
                    tag = _read_exact(stdout, 1)
                    if tag == b"K":
                        (dt,) = struct.unpack("<d", _read_exact(stdout, 8))
                        sched_cpu_s += dt
                    elif tag == b"E":
                        raise RuntimeError(read_err())
                    else:
                        raise RuntimeError(f"Unexpected complete tag: {tag!r}")
                else:
                    job = jobs[sid]
                    if sid + 1 < n_jobs:
                        heapq.heappush(events, (jobs[sid + 1].arrival_time, 1, sid + 1))

                    stdin.write(
                        arr_hdr.pack(
                            b"A", job.job_id, job.job_class, job.arrival_time,
                            job.est_work, job.value, job.deadline, job.slack, now,
                        )
                        + pack_state(now)
                    )
                    stdin.flush()
                    tag = _read_exact(stdout, 1)
                    if tag == b"S":
                        (dt,) = struct.unpack("<d", _read_exact(stdout, 8))
                        sched_cpu_s += dt
                        action: Any = ("shed",)
                        shed_count += 1
                    elif tag == b"R":
                        dt, srv, prio = struct.unpack("<did", _read_exact(stdout, 20))
                        sched_cpu_s += dt
                        action = ("route", srv, prio)
                        if busy_job[srv] is None:
                            start_job(srv, job, now)
                        else:
                            seq += 1
                            heapq.heappush(queues[srv], (prio, seq, job))
                            queued_est[srv] += job.est_work
                    elif tag == b"E":
                        raise RuntimeError(read_err())
                    else:
                        raise RuntimeError(f"Unexpected arrival tag: {tag!r}")

                    if record_decisions_until is not None and sid < record_decisions_until:
                        decisions.append((sid, action))

            peak_bytes = 0
            if measure_mem:
                stdin.write(b"M")
                stdin.flush()
                tag = _read_exact(stdout, 1)
                if tag == b"P":
                    (peak_bytes,) = struct.unpack("<Q", _read_exact(stdout, 8))

            for s in range(n_s):
                if busy_job[s] is not None:
                    total_util += _job_utility(busy_job[s], None)[0]
                    starved_count += 1
                for _, _, qj in queues[s]:
                    total_util += _job_utility(qj, None)[0]
                    starved_count += 1

            denom = max(1e-6, trace.u_ref_heuristic - trace.u_base)
            norm_score = float(max(-50.0, min(115.0, 100.0 * (total_util - trace.u_base) / denom)))
            return {
                "raw_utility": round(total_util, 3),
                "raw_score": round(norm_score, 4),
                "u_base": round(trace.u_base, 3),
                "u_ref_heuristic": round(trace.u_ref_heuristic, 3),
                "met_rate": round(met_count / max(1, n_jobs), 4),
                "shed_rate": round(shed_count / max(1, n_jobs), 4),
                "starved_rate": round(starved_count / max(1, n_jobs), 4),
                "sched_ms": round(sched_cpu_s * 1000.0, 3),
                "peak_bytes": peak_bytes,
                "decisions": decisions if record_decisions_until is not None else None,
            }
        except (EOFError, BrokenPipeError, OSError) as exc:
            self.close()
            if killed.is_set():
                raise RuntimeError(f"WallTimeout (>{self.wall_watchdog_s:.1f}s)") from exc
            raise RuntimeError(f"WorkerCrash: {exc}") from exc
        finally:
            timer.cancel()

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write(b"X")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            finally:
                for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                self._proc = None

    def __enter__(self) -> "IsolatedSchedulerRunner":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def check_causality(runner: IsolatedSchedulerRunner, spec: ScenarioSpec, seed: int) -> bool:
    """Verify byte-exact prefix invariance when future arrivals after fork are scrambled."""
    for frac in (0.40, 0.72):
        fork_idx = int(frac * spec.n_jobs)
        tr_a = ScenarioTrace(spec, seed=seed, suffix_seed=91111 + seed, fork_frac=frac, compute_bounds=False)
        tr_b = ScenarioTrace(spec, seed=seed, suffix_seed=52222 + seed, fork_frac=frac, compute_bounds=False)
        ra = runner.simulate(tr_a, seed=seed * 31 + 7, record_decisions_until=fork_idx)
        rb = runner.simulate(tr_b, seed=seed * 31 + 7, record_decisions_until=fork_idx)
        if ra["decisions"] != rb["decisions"]:
            return False
    return True


def evaluate_instance(
    runner: IsolatedSchedulerRunner,
    spec: ScenarioSpec,
    seed: int,
    measure_mem: bool = False,
    check_causal: bool = False,
    prebuilt_trace: ScenarioTrace | None = None,
    ref_runner: IsolatedSchedulerRunner | None = None,
    fifo_runner: IsolatedSchedulerRunner | None = None,
) -> dict[str, Any]:
    trace = prebuilt_trace if prebuilt_trace is not None else ScenarioTrace(spec, seed=seed)
    error = None
    mem_bytes = 0
    causal_ok = True

    own_ref = ref_runner is None
    own_fifo = (fifo_runner is None) and measure_mem
    r_ref_proc = ref_runner or IsolatedSchedulerRunner("--builtin-baseline")
    r_fifo_proc = fifo_runner or (IsolatedSchedulerRunner("--builtin-fifo") if measure_mem else None)

    try:
        ref_res = r_ref_proc.simulate(trace, seed=seed)
        ref_ms = max(0.5, ref_res["sched_ms"])

        try:
            res = runner.simulate(trace, seed=seed * 31 + 7)
            speed_ratio = res["sched_ms"] / ref_ms

            if speed_ratio > 0.75 * MAX_SPEED_RATIO:
                ratios = [speed_ratio]
                for _ in range(2):
                    rr = r_ref_proc.simulate(trace, seed=seed)
                    rc = runner.simulate(trace, seed=seed * 31 + 7)
                    ratios.append(rc["sched_ms"] / max(0.5, rr["sched_ms"]))
                ratios.sort()
                speed_ratio = ratios[1]

            if measure_mem and r_fifo_proc is not None:
                cand_m = runner.simulate(trace, seed=seed * 31 + 7, measure_mem=True)
                base_m = r_fifo_proc.simulate(trace, seed=seed, measure_mem=True)
                mem_bytes = max(0, int(cand_m["peak_bytes"]) - int(base_m["peak_bytes"]))

            if check_causal:
                causal_ok = check_causality(runner, spec, seed)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            res = {"raw_score": -50.0, "sched_ms": 0.0, "met_rate": 0.0, "shed_rate": 0.0, "starved_rate": 1.0}
            speed_ratio = 999.0
    finally:
        if own_ref:
            r_ref_proc.close()
        if own_fifo and r_fifo_proc is not None:
            r_fifo_proc.close()

    mem_ok = mem_bytes <= MAX_MEM_BYTES
    speed_ok = speed_ratio <= MAX_SPEED_RATIO
    valid = (error is None) and causal_ok and mem_ok and speed_ok
    penalized = res["raw_score"] if valid else -50.0

    return {
        "scenario": spec.name,
        "n_servers": spec.n_servers,
        "seed": seed,
        "raw_score": res["raw_score"],
        "score": round(penalized, 4),
        "met_rate": res["met_rate"],
        "shed_rate": res["shed_rate"],
        "starved_rate": res["starved_rate"],
        "sched_ms": res["sched_ms"],
        "ref_jsq_ms": round(ref_ms, 3),
        "speed_ratio": round(speed_ratio, 3),
        "mem_kib": round(mem_bytes / 1024.0, 2),
        "mem_ok": mem_ok,
        "speed_ok": speed_ok,
        "causal_ok": causal_ok,
        "valid": valid,
        "error": error,
    }


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_sc: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_sc.setdefault(r["scenario"], []).append(r)

    sc_stats: dict[str, dict[str, Any]] = {}
    for name, items in by_sc.items():
        scores = np.array([x["score"] for x in items], dtype=np.float64)
        ratios = np.array([x["speed_ratio"] for x in items], dtype=np.float64)
        sc_stats[name] = {
            "n": len(items),
            "mean_score": round(float(np.mean(scores)), 3),
            "min_score": round(float(np.min(scores)), 3),
            "std_score": round(float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0, 3),
            "p95_speed_ratio": round(float(np.percentile(ratios, 95)), 2),
            "max_mem_kib": round(float(max(x["mem_kib"] for x in items)), 1),
            "violations": int(sum(1 for x in items if not x["valid"])),
        }

    all_sc = np.array([r["score"] for r in rows], dtype=np.float64)
    all_raw = np.array([r["raw_score"] for r in rows], dtype=np.float64)
    all_rat = np.array([r["speed_ratio"] for r in rows], dtype=np.float64)
    worst_name, worst_st = min(sc_stats.items(), key=lambda kv: kv[1]["mean_score"])
    return {
        "n_instances": len(rows),
        "mean_score": round(float(np.mean(all_sc)), 3),
        "raw_mean_score": round(float(np.mean(all_raw)), 3),
        "worst_scenario": worst_name,
        "worst_scenario_mean": worst_st["mean_score"],
        "p50_speed_ratio": round(float(np.percentile(all_rat, 50)), 2),
        "p95_speed_ratio": round(float(np.percentile(all_rat, 95)), 2),
        "max_speed_ratio": round(float(np.max(all_rat)), 2),
        "max_mem_kib": round(float(max(r["mem_kib"] for r in rows)), 1),
        "violations": int(sum(1 for r in rows if not r["valid"])),
        "scenarios": sc_stats,
    }
