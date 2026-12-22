"""Starter baseline optimizer for AutoOpt-Bench.

Uniform random warmup followed by decaying isotropic Gaussian perturbation.
Pure Python + NumPy.
"""
from __future__ import annotations

import numpy as np


def optimize(oracle, dim: int, bounds: np.ndarray, budget: int, seed: int) -> np.ndarray:
    """Minimize noisy non-stationary black-box objective within `budget` queries."""
    rng = np.random.default_rng(seed)
    low = bounds[:, 0]
    high = bounds[:, 1]
    width = high - low

    n_init = min(200, budget)
    X0 = rng.uniform(low, high, size=(n_init, dim))
    y0 = oracle(X0)
    best_idx = int(np.argmin(y0))
    best_x = X0[best_idx].copy()
    best_y = float(y0[best_idx])

    sigma = 0.25 * width
    batch_size = 20
    while oracle.remaining > 0:
        m = min(batch_size, oracle.remaining)
        cand = best_x[np.newaxis, :] + rng.standard_normal((m, dim)) * sigma[np.newaxis, :]
        cand = np.clip(cand, low, high)
        ys = oracle(cand)
        idx = int(np.argmin(ys))
        if float(ys[idx]) < best_y:
            best_y = float(ys[idx])
            best_x = cand[idx].copy()
            sigma = np.minimum(0.5 * width, sigma * 1.05)
        else:
            sigma = np.maximum(1e-4 * width, sigma * 0.96)

    return best_x
