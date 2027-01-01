"""Run the planned queries, keep what succeeded, and say exactly what happened."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Sequence, Tuple

from . import arxiv
from .models import Paper
from .query import Concept, plan_queries, relax

Search = Callable[[str, int], Tuple[List[Paper], int]]


@dataclass
class Retrieval:
    papers: List[Paper]
    concepts: List[Concept]
    log: List[Tuple[str, int]] = field(default_factory=list)  # (query, total matches on arXiv)
    failed: List[str] = field(default_factory=list)  # kinds of error met
    relaxed: bool = False


def retrieve(concepts: Sequence[Concept], categories: Sequence[str] = (), since: int | None = None, per_query: int = 80,
             search: Search = arxiv.search, progress: Callable[[int, int], None] | None = None) -> Retrieval:
    """Raises ArxivError only when nothing at all could be fetched."""
    out = Retrieval([], [list(c) for c in concepts])
    for _ in range(2):
        plan = plan_queries(out.concepts, categories, since)
        last = None
        for i, q in enumerate(plan):
            if progress:
                progress(i, len(plan))
            try:
                papers, total = search(q, per_query)
            except arxiv.ArxivError as exc:
                last = exc
                out.failed.append(exc.kind)
                if exc.kind == "busy" and len(out.failed) >= 2:
                    break  # stop knocking when arXiv is overloaded
                continue
            out.log.append((q, total))
            out.papers += papers
        if last and not out.log:
            raise last
        loose = [relax(c) for c in out.concepts]
        if len({p.arxiv_id for p in out.papers}) >= 5 or loose == out.concepts or out.failed:
            break
        out.concepts, out.relaxed = loose, True
    out.papers = list({p.arxiv_id: p for p in reversed(out.papers)}.values())[::-1]
    return out


