"""The libraries the engine can read, and how to choose one for a question.

arXiv covers physics, maths, computing, statistics, quantitative biology and finance,
and nothing else. Europe PMC covers medicine, biology, chemistry and much of the rest
of the journal literature. A question is asked of whichever of the two holds more on it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

from . import arxiv, europepmc
from .errors import SearchError
from .models import Paper
from .query import ARXIV, EUROPEPMC, Concept, Dialect, clause

Client = Callable[[str, int, str], Tuple[List[Paper], int]]


@dataclass(frozen=True)
class Source:
    """A library, and how much of it one request may ask for.

    arXiv asks for three seconds between requests, so a scan there stays small. Europe PMC sets no such
    spacing and serves a thousand records a page, so a scan reads far more of it for the same wait. That
    matters most for failures authors measured themselves: only about one paper in a hundred reports one.
    """

    key: str
    zh: str
    en: str
    credit_zh: str
    credit_en: str
    dialect: Dialect
    client: Client
    reach: int = 250  # papers one request may return
    reach_newest: int = 200  # and how many when asking for the newest first

    def search(self, query: str, max_results: int = 80, sort: str = "relevance") -> Tuple[List[Paper], int]:
        return self.client(self.dialect.finish(query), max_results, sort)

    def count(self, query: str) -> int:
        return self.search(query, 1)[1]


ARXIV_SOURCE = Source(
    "arxiv", "arXiv", "arXiv",
    "论文信息来自 arXiv。感谢 arXiv 开放其互操作接口。",
    "Paper records from arXiv. Thank you to arXiv for use of its open interoperability interface.",
    ARXIV, lambda q, n=80, sort="relevance": arxiv.search(q, n, sort),  # looked up on each call, so a stand-in takes effect
)
EUROPEPMC_SOURCE = Source(
    "europepmc", "Europe PMC（医学、生物、化学）", "Europe PMC (medicine, biology, chemistry)",
    "论文信息来自 Europe PMC。",
    "Paper records from Europe PMC.",
    EUROPEPMC, lambda q, n=80, sort="relevance": europepmc.search(q, n, sort), reach=1000, reach_newest=1000,
)
ALL: Dict[str, Source] = {s.key: s for s in (ARXIV_SOURCE, EUROPEPMC_SOURCE)}
DEFAULT = ARXIV_SOURCE


def get(key: str | None) -> Source:
    return ALL.get(key or "", DEFAULT)


def weigh(concept: Concept) -> Dict[str, int]:
    """How many papers each library holds on one concept. A library that fails counts as zero."""
    out = {}
    for key, src in ALL.items():
        try:
            out[key] = src.count(clause(concept, loose=False, d=src.dialect))
        except SearchError:
            out[key] = -1  # unknown, so never chosen over a library that answered
    return out


def choose(concepts: Sequence[Concept], margin: float = 1.5) -> Tuple[Source, Dict[str, int]]:
    """Pick the library that holds clearly more on the leading concept; arXiv when it is close.

    arXiv keeps the tie because it carries preprints, so its copy of a paper is usually
    the earliest and always the one with free full text.
    """
    if not concepts:
        return DEFAULT, {}
    counts = weigh(concepts[0])
    mine = counts.get(DEFAULT.key, 0)
    best = max((k for k in counts if k != DEFAULT.key), key=lambda k: counts[k], default=None)
    if best and counts[best] > max(mine, 0) * margin and counts[best] > 0:
        return ALL[best], counts
    return DEFAULT, counts


def wrap(search) -> Source:
    """A plain search function as a source, read as arXiv. Used by tests and by cached callers."""
    if isinstance(search, Source):
        return search
    return Source("arxiv", ARXIV_SOURCE.zh, ARXIV_SOURCE.en, ARXIV_SOURCE.credit_zh, ARXIV_SOURCE.credit_en, ARXIV, search)
