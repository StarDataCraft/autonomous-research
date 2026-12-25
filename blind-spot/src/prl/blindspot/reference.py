"""Slow NumPy re-derivation of the kernel's quantities, used only as a test oracle.

It works in log space from raw sequences (the C code multiplies normalised weights), so an
error would have to be made twice, in two different formulations, to go unnoticed.
"""
from __future__ import annotations

import numpy as np
from scipy.special import betaln, logsumexp, xlogy


def _h(p):
    return -(xlogy(p, p) + xlogy(1 - p, 1 - p))


def log_prior(mid):
    mid = np.asarray(mid)
    return -np.log((mid.max() + 1) * np.bincount(mid)[mid])


def posterior(P, mid, seq, y):
    ll = np.where(np.asarray(y)[None, :] == 1, np.log(P[:, seq]), np.log1p(-P[:, seq])).sum(1)
    lp = log_prior(mid) + ll
    return np.exp(lp - logsumexp(lp)), ll, logsumexp(lp)


def utility(P, mid, w, kind):
    mid = np.asarray(mid); mix = w @ P
    if kind == "eig_total":
        return _h(mix) - w @ _h(P)
    cond = 0
    for m in range(mid.max() + 1):
        wm = w[mid == m].sum()
        if wm > 0:
            cond = cond + wm * _h(w[mid == m] @ P[mid == m] / wm)
    return _h(mix) - cond


def final_stats(P, mid, seq, y, pt):
    D = P.shape[1]
    w, ll, logev = posterior(P, mid, seq, y)
    n = np.bincount(seq, minlength=D); k = np.bincount(seq, weights=y, minlength=D)
    ph = np.divide(k, n, out=np.zeros(D), where=n > 0)
    sat = (xlogy(k, ph) + xlogy(n - k, 1 - ph)).sum()
    kt = (betaln(k + .5, n - k + .5) - betaln(.5, .5)).sum()
    orc = (k * np.log(pt) + (n - k) * np.log1p(-pt)).sum()
    return dict(glr=sat - ll.max(), log_e=kt - ll.max(), log_bf=kt - logev, oracle=orc - ll.max(),
                mse=((w @ P - pt) ** 2).mean(),
                pm=np.array([w[np.asarray(mid) == m].sum() for m in range(max(mid) + 1)]))
