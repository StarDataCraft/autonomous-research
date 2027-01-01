"""Update the ledger's paper counts from arXiv. Run weekly by .github/workflows/ledger.yml."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import arxiv, ledger  # noqa: E402


def main() -> int:
    record = ledger.load()
    today = datetime.now(timezone.utc).date()
    seen: dict[str, int] = {}

    def count(query: str) -> int:
        if query not in seen:
            seen[query] = arxiv.search(query, max_results=1)[1]
        return seen[query]

    try:
        ledger.refresh(record, count, today)
    except arxiv.ArxivError as exc:
        print(f"arXiv said {exc.kind}; leaving the ledger as it was", file=sys.stderr)
        return 1
    ledger.save(record)
    n, hit, base = record.score(today)
    print(f"{len(record.entries)} entries, {len(seen)} queries, {n} settled, taken up {hit:.0%} against {base:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
