"""Run the live scan on a list of problems and write every pairing it proposes into the ledger.

Run monthly by .github/workflows/ledger.yml. Predictions are registered before anyone knows the answer, which is the
only way the record means anything.
"""
from __future__ import annotations

import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import arxiv, frontier, ledger  # noqa: E402
from engine.embed import load  # noqa: E402

PROBLEMS = Path(__file__).with_name("problems.txt")


def main(how_many: int = 6) -> int:
    today = datetime.now(timezone.utc).date()
    pool = [line.strip() for line in PROBLEMS.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(today.toordinal())
    chosen = rng.sample(pool, min(how_many, len(pool)))
    record = ledger.load()
    known = {(e.problem, e.method) for e in record.entries}
    embed, added = load(), 0
    for problem in chosen:
        try:
            scan = frontier.scan([problem], arxiv.search, embed, today)
        except arxiv.ArxivError as exc:
            print(f"{problem}: arXiv said {exc.kind}", file=sys.stderr)
            continue
        for d in scan.directions:
            if (problem, d.method) in known:
                continue
            known.add((problem, d.method))
            controls = rng.sample([p for p in pool if p != problem], 3)
            record.entries.append(ledger.register(problem, d.method, d.complaint, d.both, controls, today))
            added += 1
            print(f"registered {problem} x {d.method} ({d.complaint}), {d.both} papers today")
    if added:
        ledger.save(record)
    print(f"{added} new predictions from {len(chosen)} problems")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
