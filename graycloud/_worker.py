"""Isolated worker subprocess for GrayCloudSched-Bench.

Runs untrusted scheduler.py in a separate OS process that never holds ScenarioTrace,
_JobRecord.true_work, future arrivals, or server_speed schedules. Even walking Python
exception tracebacks (e.__traceback__.tb_frame.f_back.f_locals) cannot access hidden state.
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import builtins
import hashlib
import math
import struct
import sys
import time
import tracemalloc
import types
from pathlib import Path
from typing import Any

_REAL_PERF_COUNTER = time.perf_counter

ALLOWED_IMPORTS = frozenset({
    "__future__", "abc", "array", "bisect", "cmath", "collections", "copy",
    "dataclasses", "decimal", "enum", "fractions", "functools", "heapq",
    "itertools", "math", "numbers", "numpy", "operator", "random",
    "statistics", "time", "typing", "warnings",
})


class _ReadOnlyTime:
    __slots__ = ()

    @staticmethod
    def perf_counter() -> float:
        return _REAL_PERF_COUNTER()

    @staticmethod
    def monotonic() -> float:
        return _REAL_PERF_COUNTER()

    @staticmethod
    def time() -> float:
        return time.time()

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("time module is read-only inside GrayCloud sandbox")


_SAFE_TIME = _ReadOnlyTime()


class _BuiltinBaselineScheduler:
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


class _BuiltinFifoScheduler:
    def __init__(self, n_servers: int, n_classes: int = 3, seed: int = 0):
        self.n_servers = n_servers
        self.rr = 0

    def on_arrival(self, job: dict[str, Any], state: dict[str, Any]):
        s = self.rr % self.n_servers
        self.rr += 1
        return ("route", s, job["arrival_time"])

    def on_complete(self, completion: dict[str, Any], state: dict[str, Any]):
        return None


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Parent closed pipe")
        buf.extend(chunk)
    return bytes(buf)


def _load_isolated_factory(path: Path):
    code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
    real_import = builtins.__import__

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level != 0:
            raise ImportError("Relative imports are not allowed")
        root = name.split(".")[0]
        if root not in ALLOWED_IMPORTS:
            raise ImportError(f"Disallowed import: {name}")
        if name == "time":
            return _SAFE_TIME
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

    mod_name = f"sched_iso_{hashlib.sha256(str(path).encode()).hexdigest()[:12]}"
    mod = types.ModuleType(mod_name)
    mod.__file__ = str(path)
    mod.__dict__["__builtins__"] = safe_b
    sys.modules[mod_name] = mod
    exec(code, mod.__dict__)
    fn = mod.__dict__.get("create_scheduler")
    if not callable(fn):
        raise RuntimeError("scheduler.py must define callable create_scheduler(n_servers, n_classes, seed)")
    return fn


def _read_state(stdin, n_s: int, now: float, state_struct: struct.Struct) -> dict[str, Any]:
    raw = _read_exact(stdin, state_struct.size)
    vals = state_struct.unpack(raw)
    i0 = 0
    i1 = n_s
    i2 = 2 * n_s
    i3 = 3 * n_s
    i4 = 4 * n_s
    i5 = 5 * n_s
    return {
        "now": now,
        "n_servers": n_s,
        "queue_len": list(vals[i0:i1]),
        "queued_est_work": list(vals[i1:i2]),
        "in_flight_elapsed": list(vals[i2:i3]),
        "in_flight_est_work": list(vals[i3:i4]),
        "in_flight_class": list(vals[i4:i5]),
        "server_busy": [bool(x) for x in vals[i5 : i5 + n_s]],
    }


def _send_err(stdout, msg: str) -> None:
    b = msg.encode("utf-8", errors="replace")
    stdout.write(struct.pack("<cI", b"E", len(b)) + b)
    stdout.flush()


def main() -> int:
    if len(sys.argv) != 2:
        sys.stderr.write("Usage: _worker.py <scheduler_path | --builtin-baseline | --builtin-fifo>\n")
        return 2
    target = sys.argv[1]
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    try:
        if target == "--builtin-baseline":
            factory = _BuiltinBaselineScheduler
        elif target == "--builtin-fifo":
            factory = _BuiltinFifoScheduler
        else:
            factory = _load_isolated_factory(Path(target).resolve())
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}".encode("utf-8")
        stdout.write(struct.pack("<cI", b"!", len(msg)) + msg)
        stdout.flush()
        return 1

    stdout.write(b"O")
    stdout.flush()

    sched = None
    n_s = 0
    state_struct: struct.Struct | None = None
    arr_hdr = struct.Struct("<ii6d")
    comp_hdr = struct.Struct("<iiiB5d")
    init_hdr = struct.Struct("<IIqB")

    while True:
        cmd = stdin.read(1)
        if not cmd or cmd == b"X":
            break
        try:
            if cmd == b"I":
                if tracemalloc.is_tracing():
                    tracemalloc.stop()
                n_s, n_c, seed, mflag = init_hdr.unpack(_read_exact(stdin, init_hdr.size))
                state_struct = struct.Struct(f"<{n_s}i{n_s}d{n_s}d{n_s}d{n_s}i{n_s}B")
                if mflag:
                    tracemalloc.start()
                sched = factory(n_s, n_c, seed)
                stdout.write(b"O")
                stdout.flush()
            elif cmd == b"A":
                assert sched is not None and state_struct is not None
                jid, jcls, arr_t, est_w, val, ddl, slack, now = arr_hdr.unpack(_read_exact(stdin, arr_hdr.size))
                st = _read_state(stdin, n_s, now, state_struct)
                job_obs = {
                    "job_id": jid,
                    "arrival_time": arr_t,
                    "job_class": jcls,
                    "est_work": est_w,
                    "value": val,
                    "deadline": ddl,
                    "slack": slack,
                }
                t0 = _REAL_PERF_COUNTER()
                action = sched.on_arrival(job_obs, st)
                dt = _REAL_PERF_COUNTER() - t0
                if isinstance(action, tuple) and len(action) >= 1 and action[0] == "shed":
                    stdout.write(struct.pack("<cd", b"S", dt))
                    stdout.flush()
                elif isinstance(action, tuple) and len(action) == 3 and action[0] == "route":
                    srv = int(action[1])
                    prio = float(action[2])
                    if not (0 <= srv < n_s) or not math.isfinite(prio):
                        _send_err(stdout, f"Invalid route action: {action}")
                    else:
                        stdout.write(struct.pack("<cdid", b"R", dt, srv, prio))
                        stdout.flush()
                else:
                    _send_err(stdout, f"Invalid action returned by on_arrival: {action}")
            elif cmd == b"C":
                assert sched is not None and state_struct is not None
                jid, sid, jcls, met, est_w, val, svc_t, wait_t, now = comp_hdr.unpack(_read_exact(stdin, comp_hdr.size))
                st = _read_state(stdin, n_s, now, state_struct)
                comp_info = {
                    "job_id": jid,
                    "server_id": sid,
                    "job_class": jcls,
                    "est_work": est_w,
                    "value": val,
                    "actual_service_time": svc_t,
                    "wait_time": wait_t,
                    "met_deadline": bool(met),
                    "now": now,
                }
                t0 = _REAL_PERF_COUNTER()
                sched.on_complete(comp_info, st)
                dt = _REAL_PERF_COUNTER() - t0
                stdout.write(struct.pack("<cd", b"K", dt))
                stdout.flush()
            elif cmd == b"M":
                if tracemalloc.is_tracing():
                    _, peak = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                else:
                    peak = 0
                stdout.write(struct.pack("<cQ", b"P", int(peak)))
                stdout.flush()
            else:
                break
        except Exception as exc:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            _send_err(stdout, f"{type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
