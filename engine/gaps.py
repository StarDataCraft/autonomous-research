"""Counts over the retrieved papers: how often concepts meet, which sentences carry which tag, how many per year."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import List, Sequence, Tuple

import numpy as np

from .models import Item, Result
from .query import mentions

@dataclass
class Pair:
    a: int
    b: int
    both: int  # papers in the pool mentioning both
    only_a: int
    only_b: int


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


def tagged(result: Result, kind: str) -> List[Tuple[Item, str]]:
    return [(it, s.text) for it in result.items for s in it.sentences if kind in s.tags]


def by_year(pool: Sequence) -> List[Tuple[int, int]]:
    years = [p.year for p in pool if p.year]
    return [(y, years.count(y)) for y in range(min(years), max(years) + 1)] if years else []
