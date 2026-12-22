"""Isolated worker subprocess for AutoOpt-Bench.

Runs untrusted optimizer.py in a separate OS process that never receives
_ProblemInstance, hidden optima, rotation matrices, or drift schedules.
All oracle queries cross an explicit binary stdin/stdout pipe to the parent.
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
import struct
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

_REAL_PERF_COUNTER = time.perf_counter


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
        raise AttributeError("time module is read-only inside AutoOpt sandbox")


_SAFE_TIME = _ReadOnlyTime()

# Keep allowed imports strictly synchronized with bench_core.ALLOWED_IMPORTS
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
    "numpy",
    "operator",
    "random",
    "statistics",
    "time",
    "typing",
    "warnings",
})


class BudgetExceededError(RuntimeError):
    """Raised when an optimizer exceeds the hard query budget."""


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Parent closed pipe unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _run_blas_calibration(dim: int) -> float:
    """Deterministic single-threaded NumPy BLAS/LAPACK anchor (~5-15 ms on a laptop).

    Scales proportionally under host CPU contention or across hardware generations,
    making solver compute-ratio checks independent of machine load.
    """
    _ = dim  # Fixed 32x32 anchor independent of problem dim
    d = 32
    rng = np.random.default_rng(20261222)
    a = rng.standard_normal((d, d))
    b = rng.standard_normal((d, d))
    sym = a @ a.T + np.eye(d) * 0.1
    t0 = _REAL_PERF_COUNTER()
    acc = 0.0
    for _ in range(300):
        c = a @ b
        acc += float(c[0, 0])
    for _ in range(40):
        vals, _ = np.linalg.eigh(sym)
        acc += float(vals[0])
    dt_ms = (_REAL_PERF_COUNTER() - t0) * 1000.0
    if not np.isfinite(acc):
        raise RuntimeError("Calibration non-finite")
    return dt_ms


def _load_isolated_optimizer(path: Path):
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

    mod_name = f"opt_iso_{hashlib.sha256(str(path).encode()).hexdigest()[:12]}"
    mod = types.ModuleType(mod_name)
    mod.__file__ = str(path)
    mod.__dict__["__builtins__"] = safe_b
    sys.modules[mod_name] = mod
    exec(code, mod.__dict__)
    fn = mod.__dict__.get("optimize")
    if not callable(fn):
        raise RuntimeError("optimizer.py must define callable optimize(oracle, dim, bounds, budget, seed)")
    return fn


def _make_pipe_oracle(stdin, stdout, dim: int, budget: int):
    state = {"used": 0, "ipc_ms": 0.0}

    def query(x: Any) -> Any:
        t0 = _REAL_PERF_COUNTER()
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            if arr.shape[0] != dim:
                raise ValueError(f"Expected vector of shape ({dim},), got {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError("Non-finite query input to oracle")
            if state["used"] + 1 > budget:
                raise BudgetExceededError(f"Query budget {budget} exceeded")
            payload = np.ascontiguousarray(arr, dtype="<f8").tobytes()
            stdout.write(struct.pack("<cIB", b"Q", 1, 1) + payload)
            stdout.flush()
            tag = _read_exact(stdin, 1)
            if tag == b"Y":
                m, used = struct.unpack("<II", _read_exact(stdin, 8))
                ys = np.frombuffer(_read_exact(stdin, m * 8), dtype="<f8")
                state["used"] = used
                state["ipc_ms"] += (_REAL_PERF_COUNTER() - t0) * 1000.0
                return float(ys[0])
            elif tag == b"E":
                (elen,) = struct.unpack("<I", _read_exact(stdin, 4))
                msg = _read_exact(stdin, elen).decode("utf-8", errors="replace")
                state["ipc_ms"] += (_REAL_PERF_COUNTER() - t0) * 1000.0
                if msg.startswith("BUDGET:"):
                    raise BudgetExceededError(msg[7:])
                raise ValueError(msg)
            else:
                raise RuntimeError(f"Unexpected parent response tag: {tag!r}")
        elif arr.ndim == 2:
            if arr.shape[1] != dim:
                raise ValueError(f"Expected batch of shape (m, {dim}), got {arr.shape}")
            m = int(arr.shape[0])
            if m == 0:
                return np.empty((0,), dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise ValueError("Non-finite query input to oracle")
            if state["used"] + m > budget:
                raise BudgetExceededError(
                    f"Batch of {m} exceeds remaining budget {budget - state['used']} (limit {budget})"
                )
            payload = np.ascontiguousarray(arr, dtype="<f8").tobytes()
            stdout.write(struct.pack("<cIB", b"Q", m, 0) + payload)
            stdout.flush()
            tag = _read_exact(stdin, 1)
            if tag == b"Y":
                rm, used = struct.unpack("<II", _read_exact(stdin, 8))
                ys = np.frombuffer(_read_exact(stdin, rm * 8), dtype="<f8").copy()
                state["used"] = used
                state["ipc_ms"] += (_REAL_PERF_COUNTER() - t0) * 1000.0
                return ys
            elif tag == b"E":
                (elen,) = struct.unpack("<I", _read_exact(stdin, 4))
                msg = _read_exact(stdin, elen).decode("utf-8", errors="replace")
                state["ipc_ms"] += (_REAL_PERF_COUNTER() - t0) * 1000.0
                if msg.startswith("BUDGET:"):
                    raise BudgetExceededError(msg[7:])
                raise ValueError(msg)
            else:
                raise RuntimeError(f"Unexpected parent response tag: {tag!r}")
        else:
            raise ValueError(f"Expected 1D or 2D array, got ndim={arr.ndim}")

    class PipeOracle:
        __slots__ = ()

        def __call__(self, x: Any) -> Any:
            return query(x)

        @property
        def evals_used(self) -> int:
            return state["used"]

        @property
        def remaining(self) -> int:
            return budget - state["used"]

        @property
        def budget(self) -> int:
            return budget

    return PipeOracle(), state


def main() -> int:
    if len(sys.argv) != 2:
        sys.stderr.write("Usage: _worker.py <optimizer_path>\n")
        return 2
    opt_path = Path(sys.argv[1]).resolve()
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    try:
        opt_fn = _load_isolated_optimizer(opt_path)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}".encode("utf-8")
        stdout.write(struct.pack("<cI", b"!", len(msg)) + msg)
        stdout.flush()
        return 1

    stdout.write(b"O")
    stdout.flush()

    while True:
        cmd = stdin.read(1)
        if not cmd or cmd == b"X":
            break
        if cmd == b"C":
            (dim,) = struct.unpack("<I", _read_exact(stdin, 4))
            cal_ms = _run_blas_calibration(dim)
            stdout.write(struct.pack("<cd", b"K", cal_ms))
            stdout.flush()
        elif cmd == b"R":
            dim, budget, opt_seed = struct.unpack("<IIq", _read_exact(stdin, 16))
            bounds_bytes = _read_exact(stdin, dim * 2 * 8)
            bounds = np.frombuffer(bounds_bytes, dtype="<f8").reshape(dim, 2).copy()
            oracle, state = _make_pipe_oracle(stdin, stdout, dim, budget)

            t0 = _REAL_PERF_COUNTER()
            try:
                x_hat = opt_fn(oracle, dim, bounds, budget, opt_seed)
                total_ms = (_REAL_PERF_COUNTER() - t0) * 1000.0
                opt_ms = max(0.0, total_ms - state["ipc_ms"])
                arr = np.asarray(x_hat, dtype="<f8")
                if arr.shape != (dim,) or not np.all(np.isfinite(arr)):
                    err = f"Invalid or non-finite x_hat of shape {arr.shape}".encode("utf-8")
                    stdout.write(struct.pack("<cdI", b"F", opt_ms, len(err)) + err)
                else:
                    raw = np.ascontiguousarray(arr, dtype="<f8").tobytes()
                    stdout.write(struct.pack("<cdI", b"D", opt_ms, dim) + raw)
                stdout.flush()
            except Exception as exc:
                total_ms = (_REAL_PERF_COUNTER() - t0) * 1000.0
                opt_ms = max(0.0, total_ms - state["ipc_ms"])
                err = f"{type(exc).__name__}: {exc}".encode("utf-8")
                stdout.write(struct.pack("<cdI", b"F", opt_ms, len(err)) + err)
                stdout.flush()
        else:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
