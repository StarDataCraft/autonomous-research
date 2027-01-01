from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional


@dataclass
class Paper:
    arxiv_id: str  # without version suffix
    title: str
    abstract: str
    authors: List[str]
    published: str  # YYYY-MM-DD
    updated: str
    category: str = ""
    doi: str = ""
    citations: Optional[int] = None
    source: str = "arxiv"  # which library this came from
    link: str = ""  # its page there, when the id alone does not give one

    @property
    def url(self) -> str:
        return self.link or f"https://arxiv.org/abs/{self.arxiv_id}"

    @property
    def pdf(self) -> str:
        """Empty when no free full text is known, so the interface can leave the link out."""
        return "" if self.source != "arxiv" else f"https://arxiv.org/pdf/{self.arxiv_id}"

    @property
    def year(self) -> int:
        return int(self.published[:4]) if self.published[:4].isdigit() else 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Paper":
        """Build from untrusted JSON: only known fields, coerced to their types."""
        cites = d.get("citations")
        return cls(
            arxiv_id=str(d["arxiv_id"]),
            title=str(d["title"]),
            abstract=str(d.get("abstract") or ""),
            authors=[str(a) for a in (d.get("authors") or [])],
            published=str(d.get("published") or ""),
            updated=str(d.get("updated") or ""),
            category=str(d.get("category") or ""),
            doi=str(d.get("doi") or ""),
            citations=int(cites) if isinstance(cites, (int, float)) else None,
            source=str(d.get("source") or "arxiv"),
            link=str(d.get("link") or ""),
        )


@dataclass
class Sentence:
    text: str
    tags: List[str]  # subset of: problem, open, claim, number


@dataclass
class Item:
    """One selected paper with everything computed about it."""

    n: int  # citation number shown as [n]; stable within a result
    paper: Paper
    cluster: int
    relevance: float
    similarity: float
    distinct: float
    bridge: float
    concepts: List[int]  # indexes of the concepts it mentions
    sentences: List[Sentence]
    x: float = 0.0
    y: float = 0.0


@dataclass
class Cluster:
    id: int
    terms: List[str]
    members: List[int]  # citation numbers, most relevant first
    representative: int


@dataclass
class Result:
    question: str
    concepts: List[List[str]]
    items: List[Item]
    clusters: List[Cluster]
    pool: List[Paper]
    embedder: str
    notes: Dict[str, object] = field(default_factory=dict)

    def item(self, n: int) -> Item:
        return self.items[n - 1]
