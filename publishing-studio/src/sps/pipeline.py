"""Runs every audit for a project and stores the results."""
from __future__ import annotations
import json, re
from pathlib import Path
import yaml
from . import mathaudit, codeaudit, claims, figures, terms, japanese, review
from .ingest import number

BUILTIN = Path(__file__).parent / "data"


def profile(pj, name=None):
    name = name or pj.config.get("profile", "jp-book")
    for d in (pj.root / "profiles", BUILTIN / "profiles"):
        if (d / f"{name}.yaml").exists(): return {"name": name} | yaml.safe_load((d / f"{name}.yaml").read_text())
    raise FileNotFoundError(f"profile {name}")


def audit(pj, only=None, run_code=True, log=print):
    chs, num = pj.chapters(), number(pj.chapters())
    if not chs: raise ValueError("nothing imported yet")
    prof, ev = profile(pj), claims.load_evidence(pj.root)
    bibs = [pj.root / b for b in pj.config.get("bibliography", [])]
    bib = {k: v for b in bibs for k, v in claims.parse_bib(b.read_text()).items()}
    tm = terms.all_terms(pj); use = terms.usage(tm, chs, "zh"); issues = terms.inconsistencies(tm, use)
    cur = japanese.current(pj)
    jt = [(e.chapter, e.eid, cur[e.eid]["proposed"]) for c in chs for e in c.elements if e.eid in cur]
    ja_issues = terms.inconsistencies(tm, terms.usage(tm, chs, "ja", jt), "ja")
    zf, jf = terms.matcher(tm, "zh"), terms.matcher(tm, "ja")
    code_cfg = dict(pj.config.get("code") or {})
    for fx in (code_cfg.get("fixtures") or {}).values(): fx["source"] = (pj.root / fx["file"]).read_text()
    if not run_code: code_cfg.pop("python", None)
    old, allr, allf = pj.get("audit"), {}, {}
    src_ja = pj.config.get("source_lang") == "ja"
    for ch in chs:
        if only and ch.cid not in only:
            if ch.cid in old: allr[ch.cid] = old[ch.cid]
            continue
        log(f"[{ch.cid}] maths"); m = mathaudit.audit(ch, pj.root / "verification")
        log(f"[{ch.cid}] code")
        cc = code_cfg | {"fixtures": {k: v for k, v in (code_cfg.get("fixtures") or {}).items() if v.get("chapter", ch.cid) == ch.cid}, "skip": code_cfg.get("skip") or {}}
        c = codeaudit.audit(ch, cc)
        cit = claims.audit_citations(ch, bib, ev); led = claims.ledger(ch, m, c, cit, ev)
        fig = figures.audit(pj.root, ch, num, prof)
        r = {"math": m, "code": c, "citations": cit, "claims": led, "figures": fig}
        ctx = {"translations": cur, "profile": prof, "labels": set(num) | {e.label for x in chs for e in x.elements if e.label}, "lang": pj.config.get("source_lang", "zh"), "source_ja": src_ja,
               "term_issues": issues, "term_check": lambda a, b: terms.check_pair(tm, a, b, jf, zf)}
        fs = review.run(ch, r, ctx); allr[ch.cid] = r
        for f in fs: allf[f["id"]] = f | {"chapter": ch.cid}
        log(f"[{ch.cid}] {len(m['equations'])} formulas, {len(m['checks'])} checks, {len(c)} listings, {len(led)} claims, {len(fs)} findings")
    if only:
        for k, f in pj.get("finding").items():
            if f["chapter"] not in only: allf[k] = f
    pj.put("audit", allr); pj.put("finding", dict(sorted(allf.items(), key=lambda kv: (-kv[1]["score"], kv[1]["eid"]))))
    pj.put("terms", {"zh": {"usage": use, "issues": issues}, "ja": {"issues": ja_issues}})
    figures.write_inventory([f for r in allr.values() for f in r["figures"]], out(pj) / "asset-inventory.csv")
    return allr, allf


def out(pj):
    d = pj.root / "output"; d.mkdir(exist_ok=True); return d


def findings(pj):
    st = pj.triage_state()
    return [f | {"triage": st.get(k, {}).get("status", "open"), "triage_by": st.get(k, {}).get("actor", ""), "triage_note": st.get(k, {}).get("note", "")} for k, f in pj.get("finding").items()]
