"""Choose the next experiment by expected information gain per unit cost, with a catch-all.

Every plan must contain a hypothesis called 'none_of_the_above' whose predicted outcome
distribution is flat. Without it, EIG only values telling the listed rivals apart.
"""
from __future__ import annotations

import numpy as np

OTHER = "none_of_the_above"


def _h(p):
    p = np.asarray(p, float); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def eig(prior: dict, likelihood: dict) -> float:
    names = list(prior); pr = np.array([prior[k] for k in names], float)
    L = np.array([likelihood[k] for k in names], float)
    if not np.isclose(pr.sum(), 1) or not np.allclose(L.sum(1), 1) or (L < 0).any():
        raise ValueError("prior and every outcome distribution must sum to 1")
    return _h(pr @ L) - float(pr @ [_h(l) for l in L])


def plan(prior: dict, experiments: list[dict]) -> list[dict]:
    if prior.get(OTHER, 0) <= 0:
        raise ValueError(f"a plan needs a '{OTHER}' hypothesis with positive prior")
    out = []
    for e in experiments:
        k = len(e["outcomes"]); lik = {**e["likelihood"], OTHER: [1 / k] * k}
        bits = eig(prior, lik)
        out.append(dict(id=e["id"], title=e["title"], bits=bits, cost=e["cost"], bits_per_cost=bits / e["cost"]))
    return sorted(out, key=lambda d: -d["bits_per_cost"])
