# AutoOpt-Bench

Process-isolated synthetic benchmark for noisy, non-stationary black-box continuous optimization.

## Attribution

The eight base noiseless landscapes (`ellipsoid`, `discus`, `bent_cigar`, `rosenbrock`, `diff_powers`, `attractive_sector`, `rastrigin`, `sharp_ridge`) and the nonlinear transformations (`T_osz`, `T_asy`, `Lambda^alpha`) are adapted from the COCO/BBOB noiseless testbed:

> N. Hansen, S. Finck, R. Ros, and A. Auger, *"Real-Parameter Black-Box Optimization Benchmarking 2009: Noiseless Functions Definitions"*, INRIA Technical Report RR-6829, 2009 (updated 2010).

This suite extends those base landscapes with heavy-tailed Student-$t$ noise, impulsive bidirectional outliers (including negative false-minimum spikes), unknown random objective offsets, and mid-run optimum drift (abrupt, linear, sinusoidal, and linear+jump).

## Solver Contract

Expose `optimize(oracle, dim: int, bounds: np.ndarray, budget: int, seed: int) -> np.ndarray` in `optimizer.py`:

- **Allowed imports**: Pure Python standard library math/data modules plus single-threaded `numpy` (enforced by static AST audit and restricted worker importer).
- **Query budget**: `budget = 2000`. `oracle(x)` accepts `(dim,)` returning `float` or `(m, dim)` returning `np.ndarray` of shape `(m,)`.
- **Final scoring**: Evaluated at `t = budget` on the noiseless true objective, normalized to `[0, 100]` log-regret reduction relative to initial random median regret.
- **Process isolation**: The hidden objective, rotation matrices, and optimum trajectory reside solely in the parent harness process. `optimizer.py` runs inside a separate OS subprocess (`_worker.py`) over a binary pipe.
- **Cross-platform, load-independent compute gate**: Uses a cross-platform file lock (`fcntl` on POSIX, `msvcrt` on Windows) and scores compute cost as `compute_ratio = opt_ms / cal_ms` against an interleaved single-threaded 32x32 BLAS/LAPACK anchor (`<= 20.0x`, median-of-3 recheck near limit) plus a parent wall-clock kill watchdog.

## Quickstart

```bash
python autoopt/eval_dev.py --quick --no-budget-log
python autoopt/paired.py --new autoopt/optimizer.py --ref autoopt/optimizer.py --seeds 4
```
