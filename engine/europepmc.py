"""Europe PMC client: medicine, biology, chemistry and much else that never reaches arXiv.

Same shape as the arXiv client — (papers, total) and the same error kinds — so the rest
of the engine does not care which library it is reading.
"""
from __future__ import annotations

import html
import json
import os
import re
import threading
import time
from typing import List, Tuple

import requests

from .errors import SearchError
from .models import Paper

API = os.getenv("EPMC_API_URL", "https://www.ebi.ac.uk/europepmc/webservices/rest/search")
SPACING = float(os.getenv("EPMC_SPACING", "0.25"))
# Europe PMC marks up formulae inline (NH<sub>3</sub>) and sections as blocks; only blocks are word breaks.
_INLINE = re.compile(r"</?(?:sub|sup|i|b|em|strong|u|span)\b[^>]{0,30}>", re.I)
_TAG = re.compile(r"<[^>]{1,40}>")
_lock = threading.Lock()
_last = 0.0


def _get(params: dict, attempts: int = 3) -> dict:
    global _last
    error = SearchError("network")
    for attempt in range(attempts):
        with _lock:
            time.sleep(max(0.0, _last + SPACING - time.monotonic()))
            try:
                resp = requests.get(API, params=params, timeout=(10, 40), headers={
                    "User-Agent": "autonomous-research/2 (github.com/StarDataCraft/autonomous-research)"})
            except requests.RequestException as exc:
                resp, error = None, SearchError("slow" if isinstance(exc, requests.Timeout) else "network", type(exc).__name__)
            finally:
                _last = time.monotonic()
        if resp is not None:
            if resp.status_code == 200:
                try:
                    return resp.json()
                except (json.JSONDecodeError, ValueError) as exc:
                    raise SearchError("busy", "unreadable answer") from exc
            if resp.status_code == 400:
                raise SearchError("query", "Europe PMC rejected the query")
            error = SearchError("busy", f"HTTP {resp.status_code}")
        if attempt < attempts - 1:
            wait = resp.headers.get("Retry-After", "") if resp is not None else ""
            time.sleep(min(20.0, float(wait) if wait.isdigit() else 1.0 * 3 * (attempt + 1)))
    raise error


def _clean(text: str | None) -> str:
    """Europe PMC stores markup in titles and abstracts, sometimes escaped twice."""
    out = html.unescape(html.unescape(text or ""))
    return " ".join(_TAG.sub(" ", _INLINE.sub("", out)).split())


def read(payload: dict) -> Tuple[List[Paper], int]:
    if not isinstance(payload, dict) or "resultList" not in payload:
        raise SearchError("busy", "unreadable answer")
    total = int(payload.get("hitCount") or 0)
    papers = []
    for r in payload["resultList"].get("result", []):
        ident, kind = str(r.get("id") or ""), str(r.get("source") or "MED")
        abstract = _clean(r.get("abstractText"))
        if not ident or not abstract:
            continue  # an entry with no abstract cannot be read, so it is not a result
        date = str(r.get("firstPublicationDate") or "")
        if not date:
            year = str(r.get("pubYear") or "")
            date = f"{year}-01-01" if year.isdigit() else ""
        cites = r.get("citedByCount")
        papers.append(Paper(
            arxiv_id=f"{kind}:{ident}",
            title=_clean(r.get("title")),
            abstract=abstract,
            authors=[a.strip() for a in str(r.get("authorString") or "").rstrip(". ").split(",") if a.strip()],
            published=date,
            updated=date,
            category=str(((r.get("journalInfo") or {}).get("journal") or {}).get("title") or ""),
            doi=str(r.get("doi") or ""),
            citations=int(cites) if isinstance(cites, int) else None,
            source="europepmc",
            link=f"https://europepmc.org/article/{kind}/{ident}",
        ))
    return papers, total


def search(query: str, max_results: int = 80, sort: str = "relevance") -> Tuple[List[Paper], int]:
    """Return (papers, total matches). `sort` is relevance or submittedDate (newest first)."""
    return read(_get({
        "query": query, "format": "json", "resultType": "core", "synonym": "false",
        "pageSize": max(1, min(int(max_results), 1000)),
        "sort": "FIRST_PDATE_D desc" if sort == "submittedDate" else "",
    }))
