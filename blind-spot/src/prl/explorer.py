"""Research Question Explorer.

Ratings are human (or assistant) judgements entered as intervals. The explorer does not pretend
to measure them; it asks how robust the *ranking* is to rating and weighting uncertainty.
"""
from __future__ import annotations

import numpy as np

CRITERIA = ("significance", "originality", "feasibility", "surprise", "transfer", "cheapness", "information")


def rank(questions: list[dict], n=20_000, seed=0) -> list[dict]:
    r = np.random.default_rng(seed)
    lo, hi = (np.array([[q["ratings"][c][i] for c in CRITERIA] for q in questions], float) for i in (0, 1))
    if (lo > hi).any() or lo.min() < 0 or hi.max() > 10:
        raise ValueError("ratings must be [low, high] intervals inside 0..10")
    s = r.uniform(size=(n, *lo.shape)) * (hi - lo) + lo
    w = r.dirichlet(np.ones(len(CRITERIA)) * 3, size=n)
    score = np.einsum("nqc,nc->nq", s, w)
    order = (-score).argsort(1).argsort(1)
    out = [dict(id=q["id"], title=q["title"], score=float(score[:, i].mean()),
                p_first=float((order[:, i] == 0).mean()), p_top3=float((order[:, i] < 3).mean()))
           for i, q in enumerate(questions)]
    return sorted(out, key=lambda d: -d["score"])


def generate(kb) -> list[dict]:
    """Mechanical candidate generation from the knowledge base; output is unrated on purpose."""
    out = [dict(origin=p["id"], title=p["body"].get("as_question", p["title"])) for p in kb.find("open_problem")]
    for m in kb.find("method"):
        for c in kb.find("connection"):
            if m["id"] not in c["refs"]:
                out.append(dict(origin=f"{m['id']} x {c['id']}",
                                title=f"Does '{m['title']}' transfer to {c['body']['target_field']}?"))
    for f in kb.find("finding"):
        for lim in f["body"].get("scope_limits", []):
            out.append(dict(origin=f["id"], title=f"Does '{f['title']}' survive when: {lim}?"))
    return out
