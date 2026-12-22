"""Isolated worker subprocess for ChipPack-Bench.

Security & reproducibility design:
  1. Runs untrusted placer.py in a dedicated OS subprocess without chip_core loaded.
  2. Strict import allowlist (pure Python stdlib math/containers only; no chip_core,
     no sys/os/ctypes/gc/inspect/numpy).
  3. Split tamper-resistant virtual clock:
     - _true_ticks is mutated ONLY inside CPython sys.monitoring callbacks and is NEVER
       referenced by the solver-visible _VTIME proxy.
     - _mirror is a one-way copy read by _VTIME. Even if a solver somehow corrupted
       _mirror, _true_ticks remains intact and authoritative for grading.
  4. Dual compute enforcement (virtual tick budget + calibrated real-CPU ceiling) to catch
     uncounted C-layer compute hiding (e.g., huge math.factorial / sum(range(...))).
  5. Requires Python 3.12 for bit-exact virtual tick reproducibility across runs.
"""
from __future__ import annotations

import builtins
import hashlib
import json
import sys
import time
import tracemalloc
import types
from pathlib import Path
from typing import Any

TICKS_PER_S = 38_000_000
_REAL_PERF_COUNTER = time.perf_counter
_REAL_PROCESS_TIME = time.process_time

ALLOWED_IMPORTS = frozenset({
    "__future__",
    "abc",
    "array",
    "bisect",
    "cmath",
    "collections",
    "copy",
    "dataclasses",
    "decimal",
    "enum",
    "fractions",
    "functools",
    "heapq",
    "itertools",
    "math",
    "numbers",
    "operator",
    "random",
    "statistics",
    "time",
    "typing",
    "warnings",
})


def _build_virtual_clock():
    """Construct split virtual clock where _true_ticks is unreachable from _VTIME."""
    mon = sys.monitoring
    ev = mon.events
    tick_events = ev.BRANCH | ev.JUMP | ev.CALL | ev.PY_START | ev.PY_RESUME
    tool_name = "chippack_iso_clock"
    tool_id = None
    for tid in (4, 3, 1, 0):
        cur = mon.get_tool(tid)
        if cur is None:
            mon.use_tool_id(tid, tool_name)
            tool_id = tid
            break
        if cur == tool_name:
            tool_id = tid
            break
    if tool_id is None:
        raise RuntimeError("No free sys.monitoring tool id available")

    # Authoritative counter (only referenced by monitoring callbacks + runner closure)
    _true_ticks = [0]
    # Solver-readable one-way mirror (overwritten on every control-flow event)
    _mirror = [0]
    _depth = [0]

    def _cb2(code, offset):
        t = _true_ticks[0] + 1
        _true_ticks[0] = t
        _mirror[0] = t

    def _cb3(code, offset, dest):
        t = _true_ticks[0] + 1
        _true_ticks[0] = t
        _mirror[0] = t

    def _cb4(code, offset, fn, arg0):
        t = _true_ticks[0] + 1
        _true_ticks[0] = t
        _mirror[0] = t

    mon.set_events(tool_id, 0)
    for event_id, cb in (
        (ev.BRANCH, _cb3),
        (ev.JUMP, _cb3),
        (ev.CALL, _cb4),
        (ev.PY_START, _cb2),
        (ev.PY_RESUME, _cb2),
    ):
        mon.register_callback(tool_id, event_id, cb)

    # Immutable read-only time proxy holding ZERO reference to _true_ticks or sys.monitoring
    class _VirtualTimeProxy:
        __slots__ = ()

        @staticmethod
        def perf_counter() -> float:
            return _mirror[0] / TICKS_PER_S

        @staticmethod
        def time() -> float:
            return _mirror[0] / TICKS_PER_S

        @staticmethod
        def monotonic() -> float:
            return _mirror[0] / TICKS_PER_S

        @staticmethod
        def process_time() -> float:
            return _mirror[0] / TICKS_PER_S

        @staticmethod
        def thread_time() -> float:
            return _mirror[0] / TICKS_PER_S

        @staticmethod
        def perf_counter_ns() -> int:
            return _mirror[0] * 1_000_000_000 // TICKS_PER_S

        @staticmethod
        def time_ns() -> int:
            return _mirror[0] * 1_000_000_000 // TICKS_PER_S

        @staticmethod
        def monotonic_ns() -> int:
            return _mirror[0] * 1_000_000_000 // TICKS_PER_S

        @staticmethod
        def process_time_ns() -> int:
            return _mirror[0] * 1_000_000_000 // TICKS_PER_S

        @staticmethod
        def thread_time_ns() -> int:
            return _mirror[0] * 1_000_000_000 // TICKS_PER_S

        @staticmethod
        def sleep(seconds: float) -> None:
            # Sleep advances virtual time; cannot be negative to rewind clock
            pass

        def __setattr__(self, name: str, value: Any) -> None:
            raise AttributeError("Virtual time module is read-only")

        def __delattr__(self, name: str) -> None:
            raise AttributeError("Virtual time module is read-only")

    vtime = _VirtualTimeProxy()

    def run_clocked(fn, *args):
        if _depth[0] == 0:
            _true_ticks[0] = 0
            _mirror[0] = 0
        _depth[0] += 1
        mon.set_events(tool_id, tick_events)
        cpu0 = _REAL_PROCESS_TIME()
        wall0 = _REAL_PERF_COUNTER()
        try:
            out = fn(*args)
        finally:
            real_cpu_s = _REAL_PROCESS_TIME() - cpu0
            wall_s = _REAL_PERF_COUNTER() - wall0
            _depth[0] -= 1
            if _depth[0] == 0:
                mon.set_events(tool_id, 0)
        return out, _true_ticks[0] / TICKS_PER_S, real_cpu_s, wall_s

    return vtime, run_clocked


def _calibrate_python_wall_rate(run_clocked) -> float:
    """Measure monotonic wall seconds per virtual second on a pure-Python reference loop."""
    def _ref_loop():
        s = 0
        for i in range(150_000):
            if i & 1:
                s += i
            else:
                s -= i
        return s

    _, virt_s, _, wall_s = run_clocked(_ref_loop)
    # Typical Python 3.12 with monitoring runs ~1.5-8.0 wall s per virtual s
    rate = wall_s / max(1e-6, virt_s)
    return max(0.5, min(25.0, rate))


def _load_isolated_placer(path: Path, vtime):
    code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
    real_import = builtins.__import__

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level != 0:
            raise ImportError("Relative imports are not allowed")
        root = name.split(".")[0]
        if root not in ALLOWED_IMPORTS:
            raise ImportError(f"Disallowed import: {name}")
        if name == "time":
            return vtime
        return real_import(name, globals, locals, fromlist, level)

    def _safe_getattr(obj, name, *default):
        if isinstance(name, str) and name.startswith("__") and name.endswith("__"):
            if name not in ("__name__", "__doc__", "__len__", "__iter__"):
                raise AttributeError(f"Access to dunder attribute '{name}' is blocked")
        return builtins.getattr(obj, name, *default)

    safe_b = dict(vars(builtins))
    for banned in ("eval", "exec", "compile", "open", "globals", "locals", "vars", "dir", "breakpoint", "input"):
        safe_b.pop(banned, None)
    safe_b["__import__"] = _safe_import
    safe_b["getattr"] = _safe_getattr

    mod_name = f"chip_iso_{hashlib.sha256(str(path).encode()).hexdigest()[:12]}"
    mod = types.ModuleType(mod_name)
    mod.__file__ = str(path)
    mod.__dict__["__builtins__"] = safe_b
    sys.modules[mod_name] = mod
    exec(code, mod.__dict__)
    fn = mod.__dict__.get("solve")
    if not callable(fn):
        raise RuntimeError("placer.py must expose callable solve(instance: dict, time_budget_s: float)")
    return fn


def _send(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main() -> int:
    if len(sys.argv) != 2:
        sys.stderr.write("Usage: _worker.py <placer_path>\n")
        return 2
    if not hasattr(sys, "monitoring"):
        _send({"ok": False, "error": "Python 3.12+ with sys.monitoring is required"})
        return 1

    placer_path = Path(sys.argv[1]).resolve()
    try:
        vtime, run_clocked = _build_virtual_clock()
        wall_per_virt = _calibrate_python_wall_rate(run_clocked)
        solve_fn = _load_isolated_placer(placer_path, vtime)
    except Exception as exc:
        _send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1

    _send({
        "ok": True,
        "py_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "wall_per_virt": round(wall_per_virt, 4),
    })

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "exit":
            break
        if cmd == "run":
            inst = req["instance"]
            budget = float(req["time_budget_s"])
            measure_mem = bool(req.get("measure_mem", False))
            try:
                sol, virt_s, real_cpu_s, wall_s = run_clocked(solve_fn, inst, budget)
                mem_kib = 0.0
                if measure_mem:
                    tracemalloc.start()
                    s0, _ = tracemalloc.get_traced_memory()
                    _ = run_clocked(solve_fn, inst, min(0.15, budget))
                    _, peak = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    mem_kib = max(0.0, (peak - s0) / 1024.0)
                # Convert tuples cleanly to JSON-serializable lists
                sol_clean = [[float(p[0]), float(p[1]), int(p[2])] for p in sol] if isinstance(sol, (list, tuple)) else None
                _send({
                    "ok": True,
                    "solution": sol_clean,
                    "virtual_s": virt_s,
                    "real_cpu_s": real_cpu_s,
                    "wall_s": wall_s,
                    "mem_kib": mem_kib,
                })
            except Exception as exc:
                if tracemalloc.is_tracing():
                    tracemalloc.stop()
                _send({
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "virtual_s": 0.0,
                    "real_cpu_s": 0.0,
                    "wall_s": 0.0,
                    "mem_kib": 0.0,
                })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
