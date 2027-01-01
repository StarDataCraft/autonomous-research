"""Where the retrieved literature is thin, and leads that follow from it.

Nothing here is topic-specific: every lead is filled from the papers in the result.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable, List, Sequence, Tuple

import numpy as np

from .models import Item, Result
from .query import mentions

_OFFERS = re.compile(r"\b(propos|introduc|present|develop|design)\w*\b", re.I)
_NOT_A_REMEDY = re.compile(r"\b(overview|survey|review|benchmark|dataset|corpus|taxonomy|tutorial|comparison)s?\b", re.I)


@dataclass
class Pair:
    a: int
    b: int
    both: int  # papers in the pool mentioning both
    only_a: int
    only_b: int


@dataclass
class Lead:
    kind: str  # pair | transfer | open
    cites: List[int]
    concepts: Tuple[int, ...] = ()
    quotes: List[Tuple[int, str]] = field(default_factory=list)
    both: int = 0


def coverage(result: Result) -> Tuple[List[int], List[Pair]]:
    """Mentions of each concept, and of each pair, over every retrieved paper."""
    hits = [[mentions(f"{p.title}. {p.abstract}", c) for p in result.pool] for c in result.concepts]
    m = np.array(hits, dtype=int).reshape(len(result.concepts), len(result.pool))
    single = m.sum(axis=1).tolist()
    pairs = []
    for a, b in combinations(range(len(result.concepts)), 2):
        both = int((m[a] & m[b]).sum())
        pairs.append(Pair(a, b, both, single[a] - both, single[b] - both))
    pairs.sort(key=lambda p: (p.both, -(min(p.only_a, p.only_b))))
    return single, pairs


def _holds_loosely(result: Result, p: Pair) -> bool:
    """A gap that closes once wording is allowed to vary is not a gap."""
    texts = [f"{x.title}. {x.abstract}" for x in result.pool]
    a = [mentions(x, result.concepts[p.a], window=8, slack=1) for x in texts]
    b = [mentions(x, result.concepts[p.b], window=8, slack=1) for x in texts]
    return sum(x and y for x, y in zip(a, b)) <= 0.15 * min(sum(a), sum(b))


def tagged(result: Result, kind: str) -> List[Tuple[Item, str]]:
    return [(it, s.text) for it in result.items for s in it.sentences if kind in s.tags]


def leads(result: Result, embed: Callable | None = None) -> List[Lead]:
    """Strongest first: what authors call open, then thinly covered pairs, then papers worth reading side by side."""
    out: List[Lead] = []
    asked: List[Lead] = []
    for it, s in tagged(result, "open"):
        if len(asked) < 3 and it.n not in {lead.cites[0] for lead in asked}:
            asked.append(Lead("open", [it.n], quotes=[(it.n, s)]))
    single, pairs = coverage(result)
    for p in pairs:
        if p.only_a < 3 or p.only_b < 3 or p.both > 0.15 * min(single[p.a], single[p.b]):
            continue
        if not _holds_loosely(result, p):
            continue
        near_a = [it.n for it in result.items if p.a in it.concepts and p.b not in it.concepts][:2]
        near_b = [it.n for it in result.items if p.b in it.concepts and p.a not in it.concepts][:2]
        if near_a and near_b:
            out.append(Lead("pair", near_a + near_b, (p.a, p.b), both=p.both))
        if len(out) == 2:
            break

    # One paper reports a weakness; another introduces something close to it. Worth reading together.
    problems = [(it, s) for it, s in tagged(result, "problem") if 60 < len(s) < 420][:60]
    offers = [(it, s) for it, s in tagged(result, "claim") if 60 < len(s) < 420 and _OFFERS.search(s)
              and not _NOT_A_REMEDY.search(s)][:80]
    if embed and problems and offers:
        vecs = embed([s for _, s in problems] + [s for _, s in offers])
        sims = vecs[: len(problems)] @ vecs[len(problems):].T
        for i, (it, _) in enumerate(problems):
            for j, (other, _) in enumerate(offers):
                # Only later work can be a response to the problem.
                if other.n == it.n or other.paper.published < it.paper.published:
                    sims[i, j] = -1
        used: set = set()
        for flat in np.argsort(-sims, axis=None):
            i, j = np.unravel_index(flat, sims.shape)
            (pi, ps), (ci, cs) = problems[i], offers[j]
            if sims[i, j] < 0.45 or len(used) >= 4:
                break
            if pi.n in used or ci.n in used:
                continue
            used |= {pi.n, ci.n}
            out.append(Lead("transfer", [pi.n, ci.n], quotes=[(pi.n, ps), (ci.n, cs)]))

    return asked + out


def by_year(pool: Sequence) -> List[Tuple[int, int]]:
    years = [p.year for p in pool if p.year]
    return [(y, years.count(y)) for y in range(min(years), max(years) + 1)] if years else []
