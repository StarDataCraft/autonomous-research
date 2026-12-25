"""Rival-hypothesis domains and generators of worlds in which every rival is wrong."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable

import numpy as np
from scipy.special import expit, logit, ndtr

LO, HI = 0.01, 0.99


@dataclass(frozen=True)
class Domain:
    name: str
    models: tuple[str, ...]
    P: np.ndarray        # grid hypotheses x designs
    mid: np.ndarray      # model index of each grid hypothesis
    coords: np.ndarray   # designs x q, scaled to [0, 1]
    foreign: Callable    # rng -> success curve from a functional family no rival contains

    @property
    def D(self):
        return self.P.shape[1]


def _grid(fams, *grids):
    P, mid = [], []
    for m, (f, gr) in enumerate(zip(fams, grids)):
        for th in product(*gr):
            P.append(f(*th)); mid.append(m)
    return np.clip(np.array(P), LO, HI), np.array(mid, np.int32)


def retention(res=20):
    t = np.concatenate([[0.0], np.geomspace(0.5, 60, 19)])
    a = np.linspace(.5, .98, res)
    P, mid = _grid([lambda a, b: a * (1 + t) ** -b, lambda a, b: a * np.exp(-b * t)],
                   (a, np.geomspace(.03, 1.5, res)), (a, np.geomspace(.003, 1.0, res)))
    def foreign(r):   # exponential decay to a non-zero asymptote
        a, c = r.uniform(.6, .98), r.uniform(.1, .5)
        return c + (a - c) * np.exp(-np.exp(r.uniform(np.log(.03), np.log(1))) * t)
    return Domain("retention", ("power", "exponential"), P, mid, np.linspace(0, 1, 20)[:, None], foreign)


def psychometric(res=20):
    x = np.linspace(-3, 3, 21)
    loc, s = np.linspace(-1.5, 1.5, res), np.geomspace(.25, 2, res)
    P, mid = _grid([lambda m, s: expit((x - m) / s),
                    lambda m, s: .5 + np.arctan((x - m) / s) / np.pi,
                    lambda m, s: 1 - np.exp(-np.exp((x - m) / s))], *[(loc, s)] * 3)
    def foreign(r):   # normal ogive with guess and lapse rates
        g, l = r.uniform(0, .25), r.uniform(0, .25)
        return g + (1 - g - l) * ndtr((x - r.uniform(-1, 1)) / r.uniform(.3, 1.2))
    return Domain("psychometric", ("logistic", "cauchit", "cloglog"), P, mid,
                  np.linspace(0, 1, 21)[:, None], foreign)


def dose_response(res=20):
    d = np.concatenate([[0.0], np.geomspace(.1, 100, 19)])
    e, k = np.linspace(.2, .93, res), np.geomspace(.3, 60, res)
    P, mid = _grid([lambda e, k: .05 + e * d / (d + k), lambda e, k: .05 + e * (1 - np.exp(-d / k))],
                   (e, k), (e, k))
    def foreign(r):   # hormetic curve that turns down at high dose
        e, k, h = r.uniform(.4, .93), np.exp(r.uniform(np.log(.3), np.log(10))), r.uniform(50, 400)
        return .05 + e * d / (d + k + d * d / h)
    return Domain("dose_response", ("emax", "exponential"), P, mid, np.linspace(0, 1, 20)[:, None], foreign)


def discounting(res=20):
    delay = np.array([1, 4, 12, 30, 90, 240.]); ratio = np.array([1.1, 1.5, 2.5, 5.])
    dd, rr = [a.ravel() for a in np.meshgrid(delay, ratio, indexing="ij")]
    k, b = np.geomspace(.001, .5, res), np.geomspace(.7, 12, res)
    P, mid = _grid([lambda k, b: expit(b * (rr / (1 + k * dd) - 1)),
                    lambda k, b: expit(b * (rr * np.exp(-k * dd) - 1))], (k, b), (k, b))
    co = np.array([(i / 5, j / 3) for i in range(6) for j in range(4)])
    def foreign(r):   # beta-delta (present-biased) discounting
        be, k, b = r.uniform(.4, .85), np.exp(r.uniform(np.log(.001), np.log(.05))), r.uniform(1, 8)
        return expit(b * (rr * be * np.exp(-k * dd) - 1))
    return Domain("discounting", ("hyperbolic", "exponential"), P, mid, co, foreign)


DOMAINS = {f.__name__: f for f in (retention, psychometric, dose_response, discounting)}


def get_domain(name: str, res: int = 20) -> Domain:
    """Look up a domain. 'retention#7' is a *locked* variant: each rival keeps a single parameter
    vector, so it cannot refit. The first rival is drawn at random and the others are set to their
    best fit to it, which keeps the rivals realistic competitors. Lock number fixes the draw."""
    base, _, lock = name.partition("#")
    if not lock:
        return DOMAINS[base](res)
    dom = DOMAINS[base](20); r = np.random.default_rng([int(lock), sorted(DOMAINS).index(base)])
    first = r.integers(dom.mid.max() + 1); g0 = r.choice(np.flatnonzero(dom.mid == first))
    cost = kl(dom.P[g0][None], dom.P).mean(1); pick = []
    for m in range(dom.mid.max() + 1):
        i = np.flatnonzero(dom.mid == m); pick.append(g0 if m == first else i[cost[i].argmin()])
    return Domain(name, dom.models, dom.P[pick], dom.mid[pick], dom.coords, dom.foreign)


def kl(p, q):
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def misfit(dom: Domain, p, weights=None):
    """Per-trial KL from the truth to the closest rival, for a given allocation of trials."""
    w = np.full(dom.D, 1 / dom.D) if weights is None else np.asarray(weights) / np.sum(weights)
    return float((kl(p[None, :], dom.P) @ w).min())


def bump(dom, p, centre, width, amp):
    r2 = ((dom.coords - centre) ** 2).sum(1)
    return np.clip(expit(logit(p) + amp * np.exp(-r2 / (2 * width ** 2))), LO, HI)


KINDS = ("bump", "smooth", "foreign")


def propose(dom: Domain, kind: str, r: np.random.Generator):
    base = dom.P[r.integers(len(dom.P))]
    if kind == "bump":
        return bump(dom, base, r.uniform(size=dom.coords.shape[1]), r.uniform(.05, .2),
                    r.choice([-1, 1]) * r.uniform(.4, 3))
    if kind == "smooth":   # smooth random deviation over the whole design range
        d2 = ((dom.coords[:, None] - dom.coords[None]) ** 2).sum(-1)
        K = np.exp(-d2 / (2 * r.uniform(.1, .4) ** 2)) + 1e-9 * np.eye(dom.D)
        return np.clip(expit(logit(base) + r.uniform(.3, 1.5) * np.linalg.cholesky(K) @ r.standard_normal(dom.D)), LO, HI)
    if kind == "foreign":
        return np.clip(dom.foreign(r), LO, HI)
    raise ValueError(kind)


def sample_worlds(dom, n_per_kind, r, band, measure=None, max_tries=200_000):
    """Rejection-sample wrong-for-everyone worlds whose misfit under *uniform* sampling is in band.

    The band uses only the analytic KL under uniform allocation. It never looks at a simulated
    outcome or at what any adaptive policy does. That choice itself favours uniform-like designs, so
    `measure` allows selecting on a different misfit (used by the selection audit in cycle 2).
    """
    out = []
    for kind in KINDS:
        got = 0
        for _ in range(max_tries):
            p = propose(dom, kind, r); m = misfit(dom, p)
            if measure is None:
                ok = band[0] <= m <= band[1]
            else:   # cheap reject: a uniform misfit below 1/20 of the band cannot plausibly reach it
                ok = m > band[0] / 20 and band[0] <= measure(p) <= band[1]
            if ok:
                out.append(dict(kind=kind, p=p, misfit_uniform=m)); got += 1
                if got == n_per_kind:
                    break
        else:
            raise RuntimeError(f"{dom.name}/{kind}: only {got} worlds found in band {band}")
    return out
