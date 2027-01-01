"""Take the work elsewhere: BibTeX, CSV, and a project file that reopens in the app."""
from __future__ import annotations

import csv
import io
import json
import re
import unicodedata
from typing import Dict, Iterable, List, Sequence

from .models import Item, Paper
from .query import Concept, _BREAKS

FORMAT = "autonomous-research/2"


def bibtex(papers: Iterable[Paper]) -> str:
    out, used = [], set()
    for p in papers:
        family = (p.authors[0].split()[-1] if p.authors and p.authors[0].split() else "anon")
        family = re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", family).encode("ascii", "ignore").decode().lower()) or "anon"
        word = next((w for w in re.findall(r"[a-z]{3,}", p.title.lower()) if w not in _BREAKS), "paper")
        base = key = f"{family}{p.year or ''}{word}"
        suffix = 0
        while key in used:
            suffix += 1
            key = f"{base}{chr(96 + suffix) if suffix < 27 else suffix}"
        used.add(key)
        fields = [("title", "{" + p.title + "}"), ("author", " and ".join(p.authors)), ("year", str(p.year or "")),
                  ("eprint", p.arxiv_id), ("archivePrefix", "arXiv"), ("primaryClass", p.category), ("doi", p.doi), ("url", p.url)]
        body = ",\n".join(f"  {k} = {{{_tex(v) if k in ('title', 'author') else v}}}" for k, v in fields if v)
        out.append(f"@misc{{{key},\n{body}\n}}")
    return "\n\n".join(out) + "\n"


def _tex(text: str) -> str:
    return re.sub(r"(?<!\\)([&%#])", r"\\\1", text)


def _cell(value: object) -> str:
    """Stop spreadsheet programs from running a title as a formula."""
    text = str(value)
    return "'" + text if text[:1] in "=+-@\t\r" else text


def table_csv(items: Sequence[Item], labels: Dict[int, str], notes: Dict[str, str], starred: Iterable[str]) -> str:
    starred = set(starred)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["n", "title", "authors", "published", "arxiv_id", "category", "group", "citations", "starred", "note", "url"])
    for it in items:
        p = it.paper
        w.writerow([it.n, _cell(p.title), _cell("; ".join(p.authors)), p.published, p.arxiv_id, p.category, _cell(labels[it.cluster]),
                    "" if p.citations is None else p.citations, int(p.arxiv_id in starred), _cell(notes.get(p.arxiv_id, "")), p.url])
    return "\ufeff" + buf.getvalue()  # the mark lets Excel read UTF-8


def project_json(question: str, concepts: Sequence[Concept], pool: Sequence[Paper], starred: Iterable[str] = (),
                 notes: Dict[str, str] | None = None, k: int = 30, saved: str = "") -> str:
    return json.dumps({"format": FORMAT, "saved": saved, "question": question, "concepts": list(concepts), "k": k,
                       "starred": sorted(starred), "notes": notes or {}, "papers": [p.to_dict() for p in pool]},
                      ensure_ascii=False, indent=1)


def load_project(raw: str | bytes) -> dict:
    """Validate a project file. Raises ValueError for anything that is not one."""
    try:
        d = json.loads(raw)
        if not isinstance(d, dict) or d.get("format") != FORMAT:
            raise ValueError("not a project file")
        papers: List[Paper] = [Paper.from_dict(p) for p in d["papers"][:2000]]
        if not papers or any(not re.fullmatch(r"[\w.\-]+(/\d+)?", p.arxiv_id) for p in papers):
            raise ValueError("no usable papers")
        concepts: List[List[str]] = [[str(a) for a in c][:8] for c in d["concepts"] if c][:6]
        ids = {p.arxiv_id for p in papers}
        return {"question": str(d["question"])[:2000], "concepts": concepts, "papers": papers, "k": min(60, max(10, int(d.get("k", 30)))),
                "saved": str(d.get("saved", ""))[:10], "starred": {str(s) for s in d.get("starred", [])} & ids,
                "notes": {str(k): str(v)[:5000] for k, v in dict(d.get("notes", {})).items() if str(k) in ids}}
    except (KeyError, TypeError, AttributeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("not a project file") from exc

