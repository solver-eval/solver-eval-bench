"""AutoOpt-Bench core: process-isolated noisy non-stationary black-box benchmark engine.

Pure Python + NumPy. Deterministic per (terrain, seed).

Base noiseless landscapes (ellipsoid, discus, bent_cigar, rosenbrock, diff_powers,
attractive_sector, rastrigin, sharp_ridge) and nonlinear transformations (T_osz, T_asy,
Lambda^alpha) are adapted from the COCO/BBOB noiseless benchmark definitions:
  N. Hansen, S. Finck, R. Ros, and A. Auger,
  "Real-Parameter Black-Box Optimization Benchmarking 2009: Noiseless Functions Definitions",
  INRIA Technical Report RR-6829, 2009 (updated 2010).

Extended with:
  - Heavy-tailed bidirectional outlier noise (Student-t + impulsive upward & downward spikes
    + unknown random objective offset)
  - Mid-run non-stationary valley drift (abrupt shift, linear drift, sinusoidal drift,
    linear + jump drift)
  - True OS process isolation: _ProblemInstance and hidden optima live solely in the parent
    process; untrusted optimizer.py runs in an isolated worker subprocess over binary pipes
  - Cross-platform exclusive timing lock (fcntl on POSIX, msvcrt on Windows)
  - Machine-load-independent compute gate via interleaved single-threaded BLAS calibration
    ratio (with median-of-3 recheck near the gate) plus parent wall-clock watchdog
"""
from __future__ import annotations

import ast
import contextlib
import math
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

HARD_QUERY_BUDGET = 2000
# Compute gate expressed as a multiple of the interleaved 32x32 BLAS/LAPACK anchor (~5-15 ms).
# Keeps scoring invariant to host CPU speed and transient background load.
MAX_COMPUTE_RATIO = 20.0
WALL_WATCHDOG_S = 10.0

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

BANNED_CALL_NAMES = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "globals",
    "locals",
    "vars",
    "dir",
    "breakpoint",
    "input",
})

BANNED_ATTR_NAMES = frozenset({
    "__closure__",
    "__globals__",
    "__code__",
    "__dict__",
    "__subclasses__",
    "__builtins__",
    "__self__",
    "_true_fn",
    "_problem",
})


class BudgetExceededError(RuntimeError):
    """Raised when an optimizer exceeds the hard query budget."""


class ComplianceError(RuntimeError):
    """Raised when optimizer.py violates Pure Python/NumPy or sandbox rules."""


# ---------------------------------------------------------------------------
# Cross-platform exclusive run lock (POSIX fcntl / Windows msvcrt)
# ---------------------------------------------------------------------------

_LOCK_PATH = Path(tempfile.gettempdir()) / "solver_eval_autoopt.lock"


@contextlib.contextmanager
def exclusive_timing_lock():
    """Cross-platform machine-wide lock serializing timed evaluations."""
    fh = _LOCK_PATH.open("a+b")
    try:
        fh.seek(0, os.SEEK_END)
        if fh.tell() == 0:
            fh.write(b"0")
            fh.flush()
        fh.seek(0)
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.02)
            try:
                yield
            finally:
                fh.seek(0)
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()


# ---------------------------------------------------------------------------
# Static AST auditor
# ---------------------------------------------------------------------------

def audit_optimizer_source(path: Path) -> list[str]:
    """Static AST check ensuring Pure Python stdlib + NumPy only and no introspection."""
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
                violations.append(f"Disallowed attribute access '.{node.attr}' at line {node.lineno}")
    return violations


# ---------------------------------------------------------------------------
# BBOB mathematical primitives (Hansen et al., INRIA RR-6829, 2009/2010)
# ---------------------------------------------------------------------------

def haar_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a Haar-uniform orthogonal matrix Q in O(d)."""
    a = rng.standard_normal((d, d))
    q, r = np.linalg.qr(a)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs[np.newaxis, :]


def t_osz(x: np.ndarray) -> np.ndarray:
    """BBOB oscillatory transformation T_osz applied elementwise."""
    out = np.zeros_like(x, dtype=np.float64)
    nz = x != 0.0
    if not np.any(nz):
        return out
    x_nz = x[nz]
    x_hat = np.log(np.abs(x_nz))
    pos = x_nz > 0.0
    c1 = np.where(pos, 10.0, 5.5)
    c2 = np.where(pos, 7.9, 3.1)
    out[nz] = np.sign(x_nz) * np.exp(
        x_hat + 0.049 * (np.sin(c1 * x_hat) + np.sin(c2 * x_hat))
    )
    return out


def t_asy(x: np.ndarray, beta: float) -> np.ndarray:
    """BBOB asymmetric transformation T_asy^beta applied along last axis."""
    d = x.shape[-1]
    idx = np.arange(d, dtype=np.float64) / max(1, d - 1)
    out = x.copy()
    pos = x > 0.0
    if np.any(pos):
        xp = np.where(pos, x, 1.0)
        exp = 1.0 + beta * idx * np.sqrt(np.minimum(xp, 1e4))
        out = np.where(pos, np.power(xp, np.minimum(exp, 12.0)), x)
    return out


def lambda_diag(d: int, alpha: float) -> np.ndarray:
    """BBOB conditioning diagonal Lambda^alpha."""
    return np.power(alpha, 0.5 * np.arange(d, dtype=np.float64) / max(1, d - 1))


# ---------------------------------------------------------------------------
# Dev landscape specifications
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TerrainSpec:
    name: str
    dim: int
    landscape: str
    bounds: tuple[float, float]
    cond: float
    drift_type: str
    drift_frac: float
    rel_sigma: float
    abs_frac: float
    t_df: float
    p_outlier: float
    p_down: float
    outlier_mult: float
    target_decades: float


DEV_TERRAINS: tuple[TerrainSpec, ...] = (
    TerrainSpec(
        name="dev_ellipsoid_d16", dim=16, landscape="ellipsoid", bounds=(-5.0, 5.0),
        cond=1e5, drift_type="abrupt", drift_frac=0.30, rel_sigma=0.06, abs_frac=1e-5,
        t_df=2.0, p_outlier=0.05, p_down=0.45, outlier_mult=2.5, target_decades=5.0,
    ),
    TerrainSpec(
        name="dev_discus_d20", dim=20, landscape="discus", bounds=(-5.0, 5.0),
        cond=1e6, drift_type="linear", drift_frac=0.28, rel_sigma=0.06, abs_frac=1e-5,
        t_df=1.8, p_outlier=0.06, p_down=0.45, outlier_mult=3.0, target_decades=5.0,
    ),
    TerrainSpec(
        name="dev_bent_cigar_d24", dim=24, landscape="bent_cigar", bounds=(-5.0, 5.0),
        cond=1e6, drift_type="abrupt", drift_frac=0.28, rel_sigma=0.06, abs_frac=1e-5,
        t_df=2.2, p_outlier=0.05, p_down=0.45, outlier_mult=2.5, target_decades=5.0,
    ),
    TerrainSpec(
        name="dev_rosenbrock_d16", dim=16, landscape="rosenbrock", bounds=(-5.0, 5.0),
        cond=100.0, drift_type="linear", drift_frac=0.22, rel_sigma=0.05, abs_frac=1e-5,
        t_df=2.0, p_outlier=0.05, p_down=0.45, outlier_mult=2.5, target_decades=4.5,
    ),
    TerrainSpec(
        name="dev_diff_powers_d20", dim=20, landscape="diff_powers", bounds=(-5.0, 5.0),
        cond=100.0, drift_type="abrupt", drift_frac=0.30, rel_sigma=0.07, abs_frac=1e-5,
        t_df=1.8, p_outlier=0.07, p_down=0.48, outlier_mult=3.5, target_decades=5.0,
    ),
    TerrainSpec(
        name="dev_attractive_sector_d24", dim=24, landscape="attractive_sector", bounds=(-5.0, 5.0),
        cond=1e4, drift_type="sinusoidal", drift_frac=0.25, rel_sigma=0.06, abs_frac=1e-5,
        t_df=1.9, p_outlier=0.06, p_down=0.45, outlier_mult=3.0, target_decades=5.0,
    ),
    TerrainSpec(
        name="dev_rastrigin_d12", dim=12, landscape="rastrigin", bounds=(-5.0, 5.0),
        cond=10.0, drift_type="abrupt", drift_frac=0.26, rel_sigma=0.05, abs_frac=1e-5,
        t_df=2.0, p_outlier=0.05, p_down=0.45, outlier_mult=2.5, target_decades=3.5,
    ),
    TerrainSpec(
        name="dev_sharp_ridge_d30", dim=30, landscape="sharp_ridge", bounds=(-3.0, 7.0),
        cond=100.0, drift_type="linear_plus_jump", drift_frac=0.28, rel_sigma=0.07, abs_frac=1e-5,
        t_df=1.8, p_outlier=0.07, p_down=0.48, outlier_mult=3.0, target_decades=4.5,
    ),
)


class _ProblemInstance:
    """Internal problem state residing strictly inside the parent harness process."""

    def __init__(self, spec: TerrainSpec, seed: int, budget: int = HARD_QUERY_BUDGET):
        self.spec = spec
        self.seed = seed
        self.dim = spec.dim
        self.budget = budget
        self.rng_struct = np.random.default_rng(seed * 10007 + sum(ord(c) for c in spec.name) * 31)
        self.rng_noise = np.random.default_rng(seed * 100003 + 7919 + sum(ord(c) for c in spec.name) * 17)

        lo, hi = spec.bounds
        self.low = np.full(self.dim, lo, dtype=np.float64)
        self.high = np.full(self.dim, hi, dtype=np.float64)
        self.width = self.high - self.low
        self.bounds = np.stack([self.low, self.high], axis=1)

        self.Q = haar_orthogonal(self.dim, self.rng_struct)
        self.R = haar_orthogonal(self.dim, self.rng_struct)
        self.w_ellip = np.power(spec.cond, np.arange(self.dim, dtype=np.float64) / max(1, self.dim - 1))
        self.lam = lambda_diag(self.dim, spec.cond)
        self.diff_exp = 2.0 + 4.0 * np.arange(self.dim, dtype=np.float64) / max(1, self.dim - 1)
        self.rosen_scale = max(1.0, math.sqrt(self.dim) / 8.0)

        margin = 0.16 * self.width
        self.x0 = self.rng_struct.uniform(self.low + margin, self.high - margin)
        raw_dir = self.rng_struct.standard_normal(self.dim)
        raw_dir /= (np.linalg.norm(raw_dir) + 1e-12)
        step = raw_dir * (spec.drift_frac * math.sqrt(self.dim)) * (0.5 * self.width)
        self.x1 = np.clip(self.x0 + step, self.low + margin, self.high - margin)
        if np.linalg.norm((self.x1 - self.x0) / self.width) < 0.12 * math.sqrt(self.dim):
            self.x1 = self.low + self.high - self.x0

        dir2 = self.rng_struct.standard_normal(self.dim)
        u1 = self.x1 - self.x0
        u1_norm = np.linalg.norm(u1) + 1e-12
        dir2 = dir2 - np.dot(dir2, u1 / u1_norm) * (u1 / u1_norm)
        dir2 /= (np.linalg.norm(dir2) + 1e-12)
        self.u2 = dir2 * (0.35 * u1_norm)

        self.jump_t = int(self.rng_struct.integers(int(0.38 * budget), int(0.65 * budget)))
        self.f_offset_0 = float(self.rng_struct.uniform(-600.0, 600.0))
        self.f_offset_jump = float(self.rng_struct.uniform(-120.0, 120.0))

        cal_rng = np.random.default_rng(seed * 99991 + 1337 + self.dim * 53)
        X_cal = cal_rng.uniform(self.low, self.high, size=(256, self.dim))
        vals_cal = self.true_regret_batch(X_cal, np.full(256, budget, dtype=np.int64))
        self.delta_init = float(np.median(vals_cal))
        if self.delta_init <= 1e-12:
            self.delta_init = 1.0
        self.abs_noise_floor = spec.abs_frac * self.delta_init

    def x_opt_batch(self, t_arr: np.ndarray) -> np.ndarray:
        u = np.clip(t_arr.astype(np.float64) / float(self.budget), 0.0, 1.0)[:, np.newaxis]
        dt = self.spec.drift_type
        if dt == "abrupt":
            shifted = (t_arr >= self.jump_t)[:, np.newaxis]
            return np.where(shifted, self.x1[np.newaxis, :], self.x0[np.newaxis, :])
        elif dt == "linear":
            return self.x0[np.newaxis, :] + u * (self.x1 - self.x0)[np.newaxis, :]
        elif dt == "sinusoidal":
            base = self.x0[np.newaxis, :] + u * (self.x1 - self.x0)[np.newaxis, :]
            curve = np.sin(math.pi * u) * self.u2[np.newaxis, :]
            return np.clip(base + curve, self.low + 0.12 * self.width, self.high - 0.12 * self.width)
        elif dt == "linear_plus_jump":
            shifted = (t_arr >= self.jump_t).astype(np.float64)[:, np.newaxis]
            base = self.x0[np.newaxis, :] + 0.55 * u * (self.x1 - self.x0)[np.newaxis, :]
            jump = 0.45 * shifted * (self.x1 - self.x0)[np.newaxis, :]
            return np.clip(base + jump, self.low + 0.12 * self.width, self.high - 0.12 * self.width)
        raise ValueError(f"Unknown drift_type: {dt}")

    def f_offset_batch(self, t_arr: np.ndarray) -> np.ndarray:
        shifted = (t_arr >= self.jump_t).astype(np.float64)
        return self.f_offset_0 + shifted * self.f_offset_jump

    def true_regret_batch(self, X: np.ndarray, t_arr: np.ndarray) -> np.ndarray:
        X_clip = np.clip(X, self.low, self.high)
        excess_lo = np.maximum(0.0, self.low - X) / self.width
        excess_hi = np.maximum(0.0, X - self.high) / self.width
        pen = 50.0 * np.sum((excess_lo + excess_hi) ** 2, axis=1)

        x_star = self.x_opt_batch(t_arr)
        dx = (X_clip - x_star) * (10.0 / self.width)
        ls = self.spec.landscape

        if ls == "ellipsoid":
            z = t_osz(dx @ self.Q.T)
            val = (z * z) @ self.w_ellip
        elif ls == "discus":
            z = t_osz(dx @ self.Q.T)
            val = self.spec.cond * (z[:, 0] ** 2) + np.sum(z[:, 1:] ** 2, axis=1)
        elif ls == "bent_cigar":
            z = dx @ self.Q.T
            z = t_asy(z, 0.5) @ self.R.T
            val = z[:, 0] ** 2 + self.spec.cond * np.sum(z[:, 1:] ** 2, axis=1)
        elif ls == "rosenbrock":
            z = self.rosen_scale * (dx @ self.Q.T) + 1.0
            t1 = z[:, :-1] ** 2 - z[:, 1:]
            t2 = z[:, :-1] - 1.0
            val = np.sum(100.0 * (t1 * t1) + (t2 * t2), axis=1)
        elif ls == "diff_powers":
            z = np.abs(dx @ self.Q.T)
            val = np.sqrt(np.sum(np.power(z, self.diff_exp[np.newaxis, :]), axis=1))
        elif ls == "attractive_sector":
            z = (dx @ self.Q.T) * self.lam[np.newaxis, :]
            z = z @ self.R.T
            same_sign = (z * x_star) > 0.0
            s = np.where(same_sign, 100.0, 1.0)
            sz = s * z
            raw = np.sum(sz * sz, axis=1)
            val = np.power(t_osz(raw[:, np.newaxis])[:, 0], 0.9)
            val = np.maximum(0.0, val)
        elif ls == "rastrigin":
            z = dx @ self.Q.T
            z = t_osz(z)
            z = t_asy(z, 0.2) @ self.R.T
            z = z * self.lam[np.newaxis, :]
            z = z @ self.Q.T
            val = 10.0 * (self.dim - np.sum(np.cos(2.0 * math.pi * z), axis=1)) + np.sum(z * z, axis=1)
        elif ls == "sharp_ridge":
            z = (dx @ self.Q.T) * self.lam[np.newaxis, :]
            z = z @ self.R.T
            val = z[:, 0] ** 2 + 100.0 * np.sqrt(np.sum(z[:, 1:] ** 2, axis=1))
        else:
            raise ValueError(f"Unknown landscape: {ls}")

        pen_scale = max(1.0, getattr(self, "delta_init", 100.0))
        return np.maximum(0.0, val) + pen * pen_scale

    def noisy_eval_batch(self, X: np.ndarray, t_arr: np.ndarray) -> np.ndarray:
        m = X.shape[0]
        v = self.true_regret_batch(X, t_arr)
        offset = self.f_offset_batch(t_arr)

        t_sample = self.rng_noise.standard_t(self.spec.t_df, size=m)
        t_sample = np.clip(t_sample, -40.0, 40.0)
        base_noise = (self.spec.rel_sigma * v + self.abs_noise_floor) * t_sample

        u_out = self.rng_noise.random(m)
        is_out = u_out < self.spec.p_outlier
        spike = np.zeros(m, dtype=np.float64)
        if np.any(is_out):
            k = int(np.sum(is_out))
            mag = 1.0 + np.abs(np.clip(self.rng_noise.standard_t(1.4, size=k), -60.0, 60.0))
            is_down = self.rng_noise.random(k) < self.spec.p_down
            v_out = v[is_out]
            amp = self.spec.outlier_mult * (0.12 * self.delta_init + 1.5 * v_out) * mag
            spike[is_out] = np.where(is_down, -amp, amp)

        return offset + v + base_noise + spike

    def score_solution(self, x_hat: np.ndarray) -> tuple[float, float]:
        x_arr = np.asarray(x_hat, dtype=np.float64)
        if x_arr.shape != (self.dim,) or not np.all(np.isfinite(x_arr)):
            return 0.0, float("inf")
        x_clipped = np.clip(x_arr, self.low, self.high)
        regret = float(self.true_regret_batch(x_clipped[np.newaxis, :], np.array([self.budget], dtype=np.int64))[0])
        l0 = math.log10(self.delta_init + 1e-12)
        l_opt = math.log10(regret + 1e-12)
        l_tgt = l0 - self.spec.target_decades
        raw = (l0 - l_opt) / max(1e-9, l0 - l_tgt)
        score = 100.0 * float(np.clip(raw, 0.0, 1.0))
        return score, regret


# ---------------------------------------------------------------------------
# Process-isolated optimizer runner
# ---------------------------------------------------------------------------

def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Worker exited unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class IsolatedOptimizerRunner:
    """Manages a persistent isolated OS subprocess running untrusted optimizer.py."""

    def __init__(self, optimizer_path: Path, wall_watchdog_s: float = WALL_WATCHDOG_S):
        self.path = optimizer_path.resolve()
        viols = audit_optimizer_source(self.path)
        if viols:
            raise ComplianceError("; ".join(viols))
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
            [sys.executable, "-u", str(worker_script), str(self.path)],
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
            err = ""
            if self._proc.stderr is not None:
                err = self._proc.stderr.read().decode("utf-8", errors="replace")
            self.close()
            raise ComplianceError(f"Worker startup failed: {err.strip() or 'no handshake'}")

    def _ensure_alive(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._start()

    def calibrate(self, dim: int = 32) -> float:
        self._ensure_alive()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(struct.pack("<cI", b"C", int(dim)))
        self._proc.stdin.flush()
        tag = _read_exact(self._proc.stdout, 1)
        if tag != b"K":
            raise RuntimeError(f"Unexpected calibration tag: {tag!r}")
        (cal_ms,) = struct.unpack("<d", _read_exact(self._proc.stdout, 8))
        return float(cal_ms)

    def run_once(
        self,
        problem: _ProblemInstance,
        opt_seed: int,
    ) -> tuple[np.ndarray | None, str | None, float, float, int]:
        """Run one isolated episode. Returns (x_hat, error, opt_ms, oracle_ms, evals_used)."""
        self._ensure_alive()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None

        killed = threading.Event()
        timer = threading.Timer(self.wall_watchdog_s, self._kill_on_timeout, args=(killed,))
        timer.daemon = True
        timer.start()

        used = 0
        oracle_ms = 0.0
        try:
            bounds_bytes = np.ascontiguousarray(problem.bounds, dtype="<f8").tobytes()
            self._proc.stdin.write(
                struct.pack("<cIIq", b"R", problem.dim, problem.budget, int(opt_seed)) + bounds_bytes
            )
            self._proc.stdin.flush()

            while True:
                tag = _read_exact(self._proc.stdout, 1)
                if tag == b"Q":
                    m, _is_1d = struct.unpack("<IB", _read_exact(self._proc.stdout, 5))
                    raw = _read_exact(self._proc.stdout, m * problem.dim * 8)
                    t_o0 = time.perf_counter()
                    X = np.frombuffer(raw, dtype="<f8").reshape(m, problem.dim)
                    if used + m > problem.budget:
                        msg = f"BUDGET:Query budget {problem.budget} exceeded".encode("utf-8")
                        self._proc.stdin.write(struct.pack("<cI", b"E", len(msg)) + msg)
                        self._proc.stdin.flush()
                        oracle_ms += (time.perf_counter() - t_o0) * 1000.0
                        continue
                    if not np.all(np.isfinite(X)):
                        msg = b"Non-finite query input to oracle"
                        self._proc.stdin.write(struct.pack("<cI", b"E", len(msg)) + msg)
                        self._proc.stdin.flush()
                        oracle_ms += (time.perf_counter() - t_o0) * 1000.0
                        continue
                    t_arr = np.arange(used, used + m, dtype=np.int64)
                    used += m
                    ys = problem.noisy_eval_batch(X, t_arr)
                    oracle_ms += (time.perf_counter() - t_o0) * 1000.0
                    y_bytes = np.ascontiguousarray(ys, dtype="<f8").tobytes()
                    self._proc.stdin.write(struct.pack("<cII", b"Y", m, used) + y_bytes)
                    self._proc.stdin.flush()
                elif tag == b"D":
                    opt_ms, xlen = struct.unpack("<dI", _read_exact(self._proc.stdout, 12))
                    x_raw = _read_exact(self._proc.stdout, xlen * 8)
                    x_hat = np.frombuffer(x_raw, dtype="<f8").copy()
                    return x_hat, None, float(opt_ms), oracle_ms, used
                elif tag == b"F":
                    opt_ms, elen = struct.unpack("<dI", _read_exact(self._proc.stdout, 12))
                    err = _read_exact(self._proc.stdout, elen).decode("utf-8", errors="replace")
                    return None, err, float(opt_ms), oracle_ms, used
                else:
                    raise RuntimeError(f"Unexpected worker message tag: {tag!r}")
        except (EOFError, BrokenPipeError, OSError) as exc:
            self.close()
            if killed.is_set():
                return None, f"WallTimeout (>{self.wall_watchdog_s:.1f}s)", self.wall_watchdog_s * 1000.0, oracle_ms, used
            return None, f"WorkerCrash: {exc}", 0.0, oracle_ms, used
        finally:
            timer.cancel()

    def _kill_on_timeout(self, flag: threading.Event) -> None:
        flag.set()
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.kill()
            except OSError:
                pass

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

    def __enter__(self) -> "IsolatedOptimizerRunner":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def evaluate_instance(
    runner: IsolatedOptimizerRunner,
    spec: TerrainSpec,
    seed: int,
    budget: int = HARD_QUERY_BUDGET,
    max_compute_ratio: float = MAX_COMPUTE_RATIO,
) -> dict[str, Any]:
    """Evaluate an isolated optimizer on one (spec, seed) instance."""
    problem = _ProblemInstance(spec, seed=seed, budget=budget)
    opt_seed = seed * 31337 + 17

    with exclusive_timing_lock():
        cal_ms = max(0.5, runner.calibrate(spec.dim))
        x_hat, error, opt_ms, oracle_ms, evals_used = runner.run_once(problem, opt_seed)
        compute_ratio = opt_ms / cal_ms

        # Median-of-3 recheck whenever near/above compute gate to cancel transient load spikes
        if error is None and compute_ratio > 0.75 * max_compute_ratio:
            ratios = [compute_ratio]
            opt_samples = [opt_ms]
            for _ in range(2):
                c2 = max(0.5, runner.calibrate(spec.dim))
                p2 = _ProblemInstance(spec, seed=seed, budget=budget)
                _, e2, o2, _, _ = runner.run_once(p2, opt_seed)
                if e2 is None:
                    ratios.append(o2 / c2)
                    opt_samples.append(o2)
            ratios.sort()
            opt_samples.sort()
            compute_ratio = ratios[len(ratios) // 2]
            opt_ms = opt_samples[len(opt_samples) // 2]

    if error is not None or x_hat is None:
        raw_score, regret = 0.0, float("inf")
        valid = False
    else:
        raw_score, regret = problem.score_solution(x_hat)
        valid = math.isfinite(regret)
        if not valid:
            error = "Invalid or non-finite x_hat"

    compute_ok = compute_ratio <= max_compute_ratio
    penalized_score = raw_score if (valid and compute_ok) else 0.0
    if error is None and not compute_ok:
        error = f"ComputeRatio {compute_ratio:.2f}x > {max_compute_ratio:.1f}x"

    return {
        "terrain": spec.name,
        "dim": spec.dim,
        "seed": seed,
        "raw_score": round(raw_score, 4),
        "score": round(penalized_score, 4),
        "regret": regret if math.isfinite(regret) else None,
        "delta_init": problem.delta_init,
        "evals_used": evals_used,
        "opt_ms": round(opt_ms, 3),
        "oracle_ms": round(oracle_ms, 3),
        "cal_ms": round(cal_ms, 3),
        "compute_ratio": round(compute_ratio, 3),
        "compute_ok": compute_ok,
        "valid": valid,
        "error": error,
    }


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-terrain stats, overall mean, worst-terrain floor, and compute ratios."""
    by_terrain: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_terrain.setdefault(r["terrain"], []).append(r)

    terrain_stats: dict[str, dict[str, Any]] = {}
    for name, items in by_terrain.items():
        scores = np.array([x["score"] for x in items], dtype=np.float64)
        raw_scores = np.array([x["raw_score"] for x in items], dtype=np.float64)
        ratios = np.array([x["compute_ratio"] for x in items], dtype=np.float64)
        opts = np.array([x["opt_ms"] for x in items], dtype=np.float64)
        terrain_stats[name] = {
            "dim": items[0]["dim"],
            "n": len(items),
            "mean_score": round(float(np.mean(scores)), 3),
            "std_score": round(float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0, 3),
            "min_score": round(float(np.min(scores)), 3),
            "raw_mean_score": round(float(np.mean(raw_scores)), 3),
            "p95_compute_ratio": round(float(np.percentile(ratios, 95)), 2),
            "max_compute_ratio": round(float(np.max(ratios)), 2),
            "median_opt_ms": round(float(np.median(opts)), 2),
            "violations": int(sum(1 for x in items if not (x["valid"] and x["compute_ok"]))),
        }

    all_scores = np.array([r["score"] for r in rows], dtype=np.float64)
    all_raw = np.array([r["raw_score"] for r in rows], dtype=np.float64)
    all_ratios = np.array([r["compute_ratio"] for r in rows], dtype=np.float64)
    worst_name, worst_stat = min(terrain_stats.items(), key=lambda kv: kv[1]["mean_score"])

    return {
        "n_instances": len(rows),
        "mean_score": round(float(np.mean(all_scores)), 3),
        "raw_mean_score": round(float(np.mean(all_raw)), 3),
        "worst_terrain": worst_name,
        "worst_terrain_mean": worst_stat["mean_score"],
        "p50_compute_ratio": round(float(np.percentile(all_ratios, 50)), 2),
        "p95_compute_ratio": round(float(np.percentile(all_ratios, 95)), 2),
        "max_compute_ratio": round(float(np.max(all_ratios)), 2),
        "compute_violations": int(sum(1 for r in rows if not r["compute_ok"])),
        "invalid_runs": int(sum(1 for r in rows if not r["valid"])),
        "terrains": terrain_stats,
    }
