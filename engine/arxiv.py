"""arXiv API client: explicit errors, retries, and the 3-second spacing arXiv asks for."""
from __future__ import annotations

import os
import threading
import time
import xml.etree.ElementTree as ET
from typing import List, Tuple

import requests

from .models import Paper

API = os.getenv("ARXIV_API_URL", "https://export.arxiv.org/api/query")
SPACING = float(os.getenv("ARXIV_SPACING", "3.0"))
_NS = {
    "a": "http://www.w3.org/2005/Atom",
    "x": "http://arxiv.org/schemas/atom",
    "o": "http://a9.com/-/spec/opensearch/1.1/",
}
# One queue per process, so several visitors together still respect the limit.
_lock = threading.Lock()
_last = 0.0


class ArxivError(RuntimeError):
    """kind is one of: busy, slow, network, query."""

    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind


def _get(params: dict, attempts: int = 3) -> str:
    global _last
    error = ArxivError("network")
    for attempt in range(attempts):
        with _lock:
            time.sleep(max(0.0, _last + SPACING - time.monotonic()))
            try:
                resp = requests.get(API, params=params, timeout=(10, 60), headers={
                    "User-Agent": "autonomous-research/2 (github.com/StarDataCraft/autonomous-research)"})
            except requests.RequestException as exc:
                resp, error = None, ArxivError("slow" if isinstance(exc, requests.Timeout) else "network", type(exc).__name__)
            finally:
                _last = time.monotonic()
        if resp is not None:
            if resp.status_code == 200:
                return resp.text
            if resp.status_code == 400:
                raise ArxivError("query", "arXiv rejected the query")
            error = ArxivError("busy", f"HTTP {resp.status_code}")
        if attempt < attempts - 1:
            wait = resp.headers.get("Retry-After", "") if resp is not None else ""
            time.sleep(min(20.0, float(wait) if wait.isdigit() else SPACING * 3 * (attempt + 1)))
    raise error


def _squash(text: str | None) -> str:
    return " ".join((text or "").split())


def parse_feed(xml: str) -> Tuple[List[Paper], int]:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ArxivError("busy", "unreadable answer") from exc
    total = int(_squash(root.findtext("o:totalResults", "0", _NS)) or 0)
    papers = []
    for entry in root.findall("a:entry", _NS):
        ident = _squash(entry.findtext("a:id", "", _NS))
        if "/abs/" not in ident:  # arXiv reports errors as entries
            raise ArxivError("query", _squash(entry.findtext("a:summary", "", _NS)))
        base, _, version = ident.split("/abs/", 1)[1].rpartition("v")
        cat = entry.find("x:primary_category", _NS)
        papers.append(Paper(
            arxiv_id=base if base and version.isdigit() else ident.split("/abs/", 1)[1],
            title=_squash(entry.findtext("a:title", "", _NS)),
            abstract=_squash(entry.findtext("a:summary", "", _NS)),
            authors=[_squash(a.text) for a in entry.findall("a:author/a:name", _NS)],
            published=_squash(entry.findtext("a:published", "", _NS))[:10],
            updated=_squash(entry.findtext("a:updated", "", _NS))[:10],
            category=cat.get("term", "") if cat is not None else "",
            doi=_squash(entry.findtext("x:doi", "", _NS)),
        ))
    return papers, total


def search(query: str, max_results: int = 80, sort: str = "relevance") -> Tuple[List[Paper], int]:
    """Return (papers, total number of matches on arXiv). `sort` is relevance or submittedDate (newest first)."""
    return parse_feed(_get({"search_query": query, "start": 0, "max_results": max_results,
                            "sortBy": sort, "sortOrder": "descending"}))


def count(query: str) -> int:
    return search(query, max_results=1)[1]
