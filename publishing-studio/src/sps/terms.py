"""Terminology database (zh / ja / en). Seed entries come from a YAML file; every later decision is an
append-only event. `approved` can only be set by a named human."""
from __future__ import annotations
import json, re
from collections import Counter, defaultdict
from pathlib import Path
import yaml
from .store import now

FIELDS = ("zh", "zh_alt", "ja", "ja_alt", "en", "definition", "context", "source", "status")


def add(pj, term_id, data, actor, actor_type="human", action="add"):
    if data.get("status") == "approved" and actor_type != "human": raise PermissionError("only a human can approve a term")
    bad = set(data) - set(FIELDS)
    if bad: raise ValueError(f"unknown term fields: {bad}")
    pj.db.execute("INSERT INTO term_event(term_id,at,action,data,actor,actor_type) VALUES(?,?,?,?,?,?)",
                  (term_id, now(), action, json.dumps(data, ensure_ascii=False), actor, actor_type)); pj.db.commit()


def load(pj, path, actor="seed-file"):
    old = all_terms(pj)
    for t in yaml.safe_load(Path(path).read_text()):
        t = dict(t); i = t.pop("id"); t.setdefault("status", "proposed")
        if t["status"] == "approved": t["status"] = "proposed"          # files cannot approve
        if i in old and old[i]["status"] == "approved": continue        # approved choices survive reloads
        if i not in old or any(old[i].get(k) != v for k, v in t.items()): add(pj, i, t, actor, "automation")


def approve(pj, term_id, actor, **changes):
    t = all_terms(pj)[term_id]
    data = {"status": "approved", **changes}
    if changes.get("ja") and changes["ja"] != t["ja"]:
        data["ja_alt"] = sorted(set(t.get("ja_alt") or []) - {changes["ja"]} | {t["ja"]})
    add(pj, term_id, data, actor, "human", "approve")


def all_terms(pj) -> dict:
    out = {}
    for r in pj.db.execute("SELECT * FROM term_event ORDER BY n"):
        out.setdefault(r["term_id"], {k: [] if k.endswith("_alt") else "" for k in FIELDS}).update(json.loads(r["data"]))
        out[r["term_id"]]["decided_by"] = r["actor"] if r["actor_type"] == "human" else ""
    return out


def strip_markup(s):
    s = re.sub(r"(?<=[\u3040-\u9fff*])\s*[（(][A-Za-z][A-Za-z0-9 ,.\-]*[)）]", " ", s)     # English gloss after a CJK term
    s = re.sub(r"\$[^$]*\$|`[^`]*`|\]\([^)]*\)|\{[^}]*\}|https?://\S+", " ", s)
    return re.sub(r"[*_\[\]]", "", s)


def matcher(terms, lang):
    """Longest-match lookup so that 自编码器 is not also counted as 编码器."""
    table = {}
    for i, t in terms.items():
        for k, v in [(t[lang], True)] + [(a, False) for a in t.get(lang + "_alt") or []]:
            if v or k not in table:
                if k: table[k] = (i, v)
    if not table: return lambda s: []
    asc = lambda k: rf"(?<![A-Za-z]){re.escape(k)}(?![A-Za-z])" if re.fullmatch(r"[A-Za-z][\w \-]*", k) else re.escape(k)
    rx = re.compile("|".join(asc(k) for k in sorted(table, key=len, reverse=True)))
    return lambda s: [(m.group(0), *table[m.group(0)]) for m in rx.finditer(strip_markup(s))]


def usage(terms, chapters, lang="zh", texts=None):
    """term id -> variant -> chapter -> [element ids]"""
    find, out = matcher(terms, lang), defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    items = texts if texts is not None else [(e.chapter, e.eid, e.md) for c in chapters for e in c.elements if e.translatable]
    for cid, eid, s in items:
        for w, i, _ in find(s): out[i][w][cid].append(eid)
    return out


def inconsistencies(terms, use, lang="zh"):
    out = []
    for i, vs in use.items():
        n = {w: sum(len(x) for x in c.values()) for w, c in vs.items()}
        if len(n) > 1:
            pref = terms[i][lang]
            out.append({"term": i, "preferred": pref, "counts": n, "elements": {w: sorted({e for x in c.values() for e in x}) for w, c in vs.items() if w != pref},
                        "cross_chapter": len({c for v in vs.values() for c in v}) > 1})
    return out


def check_pair(terms, zh, ja, ja_find=None, zh_find=None):
    """Source/target pair: an approved or proposed Japanese term must appear when its source term does,
    and listed alternatives must not."""
    zf, jf = zh_find or matcher(terms, "zh"), ja_find or matcher(terms, "ja")
    src, tgt, out = {i for _, i, _ in zf(zh)}, jf(ja), []
    have = {i for _, i, _ in tgt}
    for w, i, pref in tgt:
        if not pref: out.append({"rule": "term-variant", "term": i, "detail": f"{w} used; preferred term is {terms[i]['ja']}"})
    for i in src - have:
        if terms[i]["ja"]: out.append({"rule": "term-missing", "term": i, "detail": f"source has {terms[i]['zh']} but {terms[i]['ja']} does not appear in the Japanese"})
    return out
