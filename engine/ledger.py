"""What this app predicted, and what happened next.

Every pairing it proposes is written down with the date and with control problems that were equally untried at the time.
Counting papers on each, later, scores the method rather than the story. A weekly job refreshes the counts from arXiv
(tools/refresh_ledger.py); any row can also be checked live from the page.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

from .query import clause

FILE = Path(__file__).with_name("ledger.json")
SETTLES = 1030  # days before a prediction counts as settled
HIT = 3  # papers on the pairing that count as taken up


@dataclass
class Entry:
    registered: str
    problem: str
    method: str
    complaint: str
    at_registration: int
    controls: List[str]
    now: int | None = None
    control_counts: List[int] | None = None
    source: str = ""

    @property
    def gained(self) -> int | None:
        return None if self.now is None else max(0, self.now - self.at_registration)

    def settled(self, today: date) -> bool:
        return self.age(today) >= SETTLES

    def age(self, today: date) -> int:
        return (today - date.fromisoformat(self.registered)).days

    def taken_up(self) -> bool | None:
        return None if self.gained is None else self.gained >= HIT

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("registered", "problem", "method", "complaint", "at_registration", "controls", "now",
                                           "control_counts", "source")}
        return {k: v for k, v in d.items() if v is not None}


@dataclass
class Record:
    refreshed: str
    entries: List[Entry]

    def settled(self, today: date) -> List[Entry]:
        return [e for e in self.entries if e.settled(today) and e.now is not None]

    def waiting(self, today: date) -> List[Entry]:
        return [e for e in self.entries if not e.settled(today)]

    def score(self, today: date) -> Tuple[int, float, float]:
        """(predictions settled, share taken up, share of controls taken up)"""
        done = self.settled(today)
        if not done:
            return 0, 0.0, 0.0
        hits = sum(bool(e.taken_up()) for e in done)
        controls = [c for e in done for c in (e.control_counts or [])]
        return len(done), hits / len(done), (sum(c >= HIT for c in controls) / len(controls) if controls else 0.0)


def load(path: Path = FILE) -> Record:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return Record(raw.get("refreshed", ""), [Entry(**e) for e in raw["entries"]])


def save(record: Record, path: Path = FILE, about: str = "") -> None:
    body = {"about": about or "Pairings this app proposed, with controls that were equally untried at the time. "
            f"A pairing counts as taken up when at least {HIT} papers on arXiv mention both.",
            "refreshed": record.refreshed, "entries": [e.to_dict() for e in record.entries]}
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def count_query(problem: str, method: str) -> str:
    return f"{clause([method], loose=False)} AND {clause([problem], loose=False)}"


def refresh(record: Record, count: Callable[[str], int], today: date, controls: bool = True) -> Record:
    for e in record.entries:
        e.now = count(count_query(e.problem, e.method))
        if controls:
            e.control_counts = [count(count_query(c, e.method)) for c in e.controls]
    record.refreshed = today.isoformat()
    return record


def register(problem: str, method: str, complaint: str, at_registration: int, controls: Sequence[str], today: date) -> Entry:
    return Entry(today.isoformat(), problem, method, complaint, at_registration, list(controls), source="live")


def due(record: Record, today: date) -> List[Entry]:
    """Settled rows whose count is older than a week, which the weekly job will look at first."""
    stale = record.refreshed < (today - timedelta(days=7)).isoformat()
    return [e for e in record.entries if stale or e.now is None]


def summary(record: Record, today: date, zh: bool) -> Dict[str, str]:
    n, hit, base = record.score(today)
    waiting = len(record.waiting(today))
    when = record.refreshed or "?"
    if zh:
        return {"head": f"这个应用自己的战绩（{when} 更新）",
                "body": (f"登记满 {SETTLES} 天的预测有 {n} 条，其中 {hit:.0%} 到今天已经有至少 {HIT} 篇论文；"
                         f"同样方法配同样没人做过的其他问题，是 {base:.0%}。另有 {waiting} 条还没到期。"
                         "有人跟进只说明方向被看中，不代表结论正确，也不代表值得你做。") if n else
                        (f"还没有到期的预测。已登记 {waiting} 条，满 {SETTLES} 天后自动计分。")}
    return {"head": f"This app's own record (updated {when})",
            "body": (f"{n} predictions have been on the books for at least {SETTLES} days. {hit:.0%} have since drawn at least {HIT} papers; "
                     f"the same methods paired with other problems that were equally untried: {base:.0%}. {waiting} are still "
                     "too young to score. Being taken up means the direction looked worth trying, not that it was right or "
                     "that it suits you.") if n else
                    f"Nothing is due yet. {waiting} predictions are on the books and score themselves after {SETTLES} days."}


def parse_when(text: str) -> datetime | None:
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None
