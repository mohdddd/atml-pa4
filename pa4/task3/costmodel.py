"""Analytical speculative-decoding cost model (manual, Task 3 introduction) and paired bootstrap helpers.

  S_hat(gamma) = (1 + sum_{j=1..gamma} alpha^j) / (gamma * c + v_gamma)
  c       = draft single-step cost / target single-step cost
  v_gamma = cost of the gamma-proposal target verification pass / target single-step cost
            (our verification pass feeds gamma + 1 tokens: the last emitted token and the gamma proposals)
Break-even alpha: the smallest alpha in [0, 1] with 1 + sum alpha^j > gamma c + v_gamma (None if even alpha = 1
fails, i.e. 1 + gamma <= gamma c + v_gamma; 0.0 if it already holds at alpha = 0).
"""
from __future__ import annotations

import numpy as np


def expected_tokens(alpha: float, gamma: int) -> float:
    return 1.0 + sum(alpha ** j for j in range(1, gamma + 1))


def s_hat(alpha: float, gamma: int, c: float, v: float) -> float:
    return expected_tokens(alpha, gamma) / (gamma * c + v)


def break_even_alpha(gamma: int, c: float, v: float, tol: float = 1e-10) -> float | None:
    cost = gamma * c + v
    if expected_tokens(1.0, gamma) <= cost:
        return None
    if expected_tokens(0.0, gamma) > cost:
        return 0.0
    lo, hi = 0.0, 1.0  # expected_tokens is increasing in alpha
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if expected_tokens(mid, gamma) > cost:
            hi = mid
        else:
            lo = mid
    return hi


def paired_bootstrap(stat, arrays: list[np.ndarray], n: int = 10000, seed: int = 6304, ci: float = 0.95) -> dict:
    """Resample prompt indices (shared across the paired arrays) with replacement; stat(*resampled) -> float."""
    rng = np.random.Generator(np.random.PCG64(seed))
    m = len(arrays[0])
    point = float(stat(*arrays))
    vals = np.empty(n)
    for b in range(n):
        idx = rng.integers(0, m, m)
        vals[b] = stat(*[a[idx] for a in arrays])
    lo, hi = np.quantile(vals, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"estimate": point, "ci_low": float(lo), "ci_high": float(hi), "n_prompts": int(m), "resamples": n}
