"""Run the planned queries, keep what succeeded, and say exactly what happened."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Sequence, Tuple

from . import arxiv, sources
from .models import Paper
from .query import Concept, plan_queries, relax

Search = Callable[..., Tuple[List[Paper], int]]


@dataclass
class Retrieval:
    papers: List[Paper]
    concepts: List[Concept]
    log: List[Tuple[str, int]] = field(default_factory=list)  # (query, total matches on arXiv)
    failed: List[str] = field(default_factory=list)  # kinds of error met
    relaxed: bool = False
    source: str = "arxiv"


def retrieve(concepts: Sequence[Concept], categories: Sequence[str] = (), since: int | None = None, per_query: int = 80,
             search: Search = arxiv.search, progress: Callable[[int, int], None] | None = None) -> Retrieval:
    """`search` is a Source, or a plain search function read as arXiv. Raises only when nothing at all could be fetched."""
    src = sources.wrap(search)
    out = Retrieval([], [list(c) for c in concepts], source=src.key)
    for _ in range(2):
        plan = [(q, "relevance") for q in plan_queries(out.concepts, categories, since, d=src.dialect)]
        if plan:  # relevance order buries this month's papers, so ask for the newest as well
            plan.insert(1, (plan[0][0], "submittedDate"))
        last = None
        for i, (q, sort) in enumerate(plan):
            if progress:
                progress(i, len(plan))
            try:
                papers, total = src.search(q, per_query if sort == "relevance" else 50, sort)
            except arxiv.ArxivError as exc:
                last = exc
                out.failed.append(exc.kind)
                if exc.kind in ("busy", "slow") and len(out.failed) >= 2:
                    break  # stop knocking when arXiv is overloaded
                continue
            if sort == "relevance":
                out.log.append((q, total))
            out.papers += papers
        if last and not out.papers and not out.log:
            raise last
        loose = [relax(c) for c in out.concepts]
        if len({p.arxiv_id for p in out.papers}) >= 5 or loose == out.concepts or out.failed:
            break
        out.concepts, out.relaxed = loose, True
    out.papers = list({p.arxiv_id: p for p in reversed(out.papers)}.values())[::-1]
    return out


