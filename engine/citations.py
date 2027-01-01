"""Optional citation counts from Semantic Scholar. Any failure just means no counts."""
from __future__ import annotations

from typing import Dict, Sequence

import requests

API = "https://api.semanticscholar.org/graph/v1/paper/batch"


def citation_counts(arxiv_ids: Sequence[str], api_key: str = "", timeout: float = 8.0) -> Dict[str, int]:
    if not arxiv_ids:
        return {}
    try:
        resp = requests.post(API, params={"fields": "citationCount"},
                             json={"ids": [f"ARXIV:{i}" for i in arxiv_ids[:500]]},
                             headers={"x-api-key": api_key} if api_key else {}, timeout=timeout)
        rows = resp.json() if resp.status_code == 200 else []
    except (requests.RequestException, ValueError):
        return {}
    if not isinstance(rows, list):
        return {}
    return {i: int(r["citationCount"]) for i, r in zip(arxiv_ids, rows)
            if isinstance(r, dict) and isinstance(r.get("citationCount"), int)}
