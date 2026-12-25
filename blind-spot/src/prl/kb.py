"""Append-only, hash-chained research knowledge base (one JSON object per line).

Updating a record appends a new version with the same id; history is never rewritten.
Evidence entries carry the SHA-256 of the file they point to, so stale evidence is detectable.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

TYPES = {"question", "hypothesis", "preregistration", "result", "critique", "finding",
         "failed_approach", "method", "open_problem", "connection", "literature", "plan"}
EPISTEMIC = {"fact", "simulation", "hypothesis", "speculation", "judgement"}


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest(rec: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in rec.items() if k != "hash"},
                                     sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class KB:
    def __init__(self, root):
        self.root = Path(root); self.path = self.root / "knowledge" / "records.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.log = [json.loads(l) for l in self.path.read_text().splitlines()] if self.path.exists() else []

    def latest(self) -> dict[str, dict]:
        return {r["id"]: r for r in self.log}

    def get(self, id):
        return self.latest().get(id)

    def find(self, type=None, **body):
        return [r for r in self.latest().values() if (type is None or r["type"] == type)
                and all(r["body"].get(k) == v for k, v in body.items())]

    def add(self, id, type, title, body, *, epistemic, status="active", refs=(), evidence=()):
        if type not in TYPES or epistemic not in EPISTEMIC:
            raise ValueError(f"unknown type/epistemic label: {type}/{epistemic}")
        known = self.latest()
        missing = [r for r in refs if r not in known]
        if missing:
            raise ValueError(f"{id}: unresolved references {missing}")
        if type in ("finding", "result", "critique") and not evidence:
            raise ValueError(f"{id}: a {type} must cite evidence files")
        prev = known.get(id)
        if prev and prev["type"] != type:
            raise ValueError(f"{id} already exists as {prev['type']}")
        rec = dict(id=id, version=prev["version"] + 1 if prev else 1, type=type, title=title,
                   status=status, epistemic=epistemic,
                   created=datetime.now(timezone.utc).isoformat(timespec="seconds"), body=body,
                   refs=list(refs), evidence=[dict(path=str(p), sha256=sha(self.root / p)) for p in evidence],
                   prev=self.log[-1]["hash"] if self.log else None)
        rec["hash"] = _digest(rec)
        with self.path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
        self.log.append(rec)
        return rec

    def verify(self) -> list[str]:
        """Return a list of integrity problems (empty means every claim traces to intact evidence)."""
        bad, prev, seen = [], None, set()
        for r in self.log:
            if r["prev"] != prev or r["hash"] != _digest(r):
                bad.append(f"{r['id']} v{r['version']}: hash chain broken")
            prev = r["hash"]; bad += [f"{r['id']}: dangling ref {x}" for x in r["refs"] if x not in seen]
            seen.add(r["id"])
        for r in self.latest().values():
            for e in r["evidence"]:
                p = self.root / e["path"]
                if not p.exists():
                    bad.append(f"{r['id']}: missing evidence {e['path']}")
                elif sha(p) != e["sha256"]:
                    bad.append(f"{r['id']}: evidence changed {e['path']}")
        return bad
