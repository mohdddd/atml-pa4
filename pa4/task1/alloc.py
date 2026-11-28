"""Allocation rules for P3 (nonuniform sparsity per block) and Q3 (mixed precision per projection).

P3 rule (OWL, Yin et al. 2024, applied to any per-block score where larger = more sensitive):
    d_l = (1 - S) + [2*lambda*minmax(score)_l - mean_l(2*lambda*minmax(score))]      (density)
    s_l = 1 - d_l, then projected onto {lo <= s_l <= hi, sum_l n_l s_l = S * sum_l n_l} by a common shift
    t (bisection on sum_l n_l clip(s_l + t, lo, hi)), then converted to integer per-row zero counts whose
    total equals the P1/P2 zero count exactly (largest-remainder rounding over matrices, then rows).
Q3 rule (greedy knapsack): start every projection at the lowest allowed width; repeatedly apply the single
upgrade (any higher width for one projection) with the largest sensitivity reduction per extra packed byte
that keeps the total within the budget; stop when no upgrade fits. Deterministic tie order: projection index.
"""
from __future__ import annotations

import math

import numpy as np


def owl_sparsities(score: np.ndarray, S: float, lam: float) -> np.ndarray:
    score = np.asarray(score, dtype=np.float64)
    rng = score.max() - score.min()
    r = (score - score.min()) / rng * (2 * lam) if rng > 0 else np.zeros_like(score)
    density = r - r.mean() + (1 - S)
    return 1 - density


def project_sparsities(s: np.ndarray, n: np.ndarray, S: float, lo: float, hi: float, iters: int = 200) -> np.ndarray:
    s, n = np.asarray(s, float), np.asarray(n, float)
    target = S * n.sum()
    f = lambda t: (np.clip(s + t, lo, hi) * n).sum() - target
    a, b = lo - s.max() - 1, hi - s.min() + 1
    for _ in range(iters):
        m = (a + b) / 2
        if f(m) > 0:
            b = m
        else:
            a = m
    return np.clip(s + (a + b) / 2, lo, hi)


def integer_zero_counts(s_block: np.ndarray, shapes: list[tuple[int, str, int, int]], total_zeros: int) -> dict:
    """shapes: (layer, proj, d_out, d_in). Returns {(layer, proj): per-row counts (np.int64[d_out])} whose
    sum is exactly total_zeros. Matrix totals: floor(s_l * n) + largest remainders; rows: base + 1 for the
    first (z mod d_out) rows."""
    ideal = np.array([s_block[l] * do * di for l, _, do, di in shapes])
    z = np.floor(ideal).astype(np.int64)
    rem = total_zeros - int(z.sum())
    order = np.argsort(-(ideal - z), kind="stable")
    if rem > 0:
        z[order[:rem]] += 1
    elif rem < 0:
        z[np.argsort(ideal - z, kind="stable")[: -rem]] -= 1
    out = {}
    for (l, p, do, di), zz in zip(shapes, z):
        base, extra = divmod(int(zz), do)
        k = np.full(do, base, dtype=np.int64)
        k[:extra] += 1
        assert k.max() <= di
        out[(l, p)] = k
    assert sum(int(v.sum()) for v in out.values()) == total_zeros
    return out


def greedy_bits(sens: dict, nbytes: dict, budget: int, allowed=(2, 3, 4, 8)) -> tuple[dict, int]:
    """sens[(unit)][b] = estimated damage at width b; nbytes[unit][b] = packed bytes. Returns ({unit: b}, bytes)."""
    units = list(sens)
    cur = {u: min(allowed) for u in units}
    used = sum(nbytes[u][cur[u]] for u in units)
    if used > budget:
        raise ValueError("budget below the all-minimum-width allocation")
    while True:
        best = None
        for i, u in enumerate(units):
            for b in allowed:
                if b <= cur[u]:
                    continue
                extra = nbytes[u][b] - nbytes[u][cur[u]]
                if used + extra > budget:
                    continue
                gain = sens[u][cur[u]] - sens[u][b]
                ratio = gain / extra
                if best is None or ratio > best[0] + 1e-30:
                    best = (ratio, u, b, extra)
        if best is None or best[0] <= 0:
            break
        _, u, b, extra = best
        cur[u] = b
        used += extra
    return cur, used
