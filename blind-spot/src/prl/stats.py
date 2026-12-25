"""World-level inference. Campaigns within a world are measurement noise, never the sample size."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def boot_mean(x, strata=None, n=10_000, level=0.95, seed=0):
    """Mean with a stratified percentile bootstrap interval; returns (est, lo, hi)."""
    x = np.asarray(x, float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("need at least two finite observations")
    r = np.random.default_rng(seed)
    strata = np.zeros(len(x), int) if strata is None else np.unique(strata, return_inverse=True)[1]
    tot = np.zeros(n)
    for s in np.unique(strata):
        v = x[strata == s]
        tot += v[r.integers(len(v), size=(n, len(v)))].sum(1)
    a = (1 - level) / 2
    lo, hi = np.quantile(tot / len(x), [a, 1 - a])
    return float(x.mean()), float(lo), float(hi)


def spearman(x, y):
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def boot_stat(fn, groups, n=2000, level=0.95, seed=0):
    """Bootstrap fn(row_indices) by resampling whole groups (worlds)."""
    r = np.random.default_rng(seed)
    groups = np.asarray(groups); u = np.unique(groups)
    idx = [np.flatnonzero(groups == g) for g in u]
    b = [fn(np.concatenate([idx[i] for i in r.integers(len(u), size=len(u))])) for _ in range(n)]
    a = (1 - level) / 2
    return float(fn(np.arange(len(groups)))), *map(float, np.quantile(b, [a, 1 - a]))


def verdict(est, lo, hi, direction, sesoi):
    """Mechanical reading of an interval against a pre-stated smallest effect of interest.

    supported    interval lies beyond zero in the predicted direction and |estimate| >= sesoi
    refuted      the whole interval lies short of the smallest effect of interest
    inconclusive otherwise
    For 'equivalent', supported means the whole interval lies within +/- sesoi.
    """
    if direction == "equivalent":
        if -sesoi < lo and hi < sesoi:
            return "supported"
        return "refuted" if lo > sesoi or hi < -sesoi else "inconclusive"
    s = {"greater": 1, "less": -1}[direction]
    e, a, b = s * est, *sorted((s * lo, s * hi))
    if a > 0 and e >= sesoi:
        return "supported"
    if b < sesoi:
        return "refuted"
    return "inconclusive"
