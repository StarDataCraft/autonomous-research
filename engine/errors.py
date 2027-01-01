"""One error type for every literature source, so the interface can explain itself."""
from __future__ import annotations


class SearchError(RuntimeError):
    """kind is one of: busy, slow, network, query."""

    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
