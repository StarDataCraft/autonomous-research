"""Claim extraction, citation audit and the evidence ledger.

Extraction and classification are cue based and therefore heuristic. A status better than
`requires_review` is only given when a mechanical check or an evidence record (evidence.yaml, a note of
what was actually read, by whom, and how much of it) backs it."""
from __future__ import annotations
import re
from pathlib import Path
import yaml
from .ingest import refs

SENT = re.compile(r"(?<=[。！？!?；;])\s*|(?<=[.])\s+(?=[A-Z\u3040-\u9fff])")
CUES = [
    ("historical", r"\d{4}\s*年|发明|提出|最初|发表以来|誕生|提案され|invented|introduced (?:in|by)"),
    ("performance", r"更(?:有效|先进|好(?!地)|快|高|准确)|优于|劣于|好多了|相比|最(?:流行|常用|佳)|高于|略高|より(?:高|速|優)|outperform|better than|faster"),
    ("empirical", r"实验|结果|研究|发现|有助于|会很接近|不稳定|观察到|似乎|经验|绝大多数|実験|結果|empirical|experiment"),
    ("mathematical", r"等于|等价|相当于|当且仅当|总和为|导数|梯度|期望|概率分布|方差|均值|公式|不会改变|达到最低|非负|证明|複素|等しい|導関数|\$[^$]*(?:=|\\approx|\\ge|\\leq|\\to)[^$]*\$"),
    ("algorithmic", r"训练|采样|取样|抽样|优化|反向传播|卷积|编码器|解码器|网络|模型|层|输入|输出|下采样|上采样|学習|サンプリング|train|sampl|optimi"),
]
SKIP = re.compile(r"^(?:希望|有时|同样|读完|我们在|正如|您|你|让我们|接下来|我们将|我们可以|现在|请|如果您|如果你|注：?|从一|获取|添加|将|计算|证明|とりあえず)|[？?]\s*$")
ASSERT = re.compile(r"是|会|能|可以|有|使|需要|必须|为|相当|变|通过|取决|定义|である|する|れる|\bis\b|\bare\b|\bcan\b")
STRONG = re.compile(r"总是|永远|一定|必然|完美|无处不在|唯一|毫无|任何|所有|最好|最佳|最流行|绝大多数|必须|always|never|perfect|best|常に|必ず|絶対|最も")
HEDGE = re.compile(r"可能|通常|往往|似乎|大约|略|某些|一般|希望|也许|may|might|often|usually|場合がある|ことが多い")
ASSUME = re.compile(r"假设|如果|当|前提|给定|对于|在.{1,12}(?:下|时|中)|仮定|とき|場合|if |when |assum|given")
LIMIT = re.compile(r"但是?|然而|不过|除非|虽然|尽管|受限|ただし|しかし|however|although|but ")
NEED = {"mathematical": "derivation or mechanical check", "empirical": "primary source or reproducible experiment", "algorithmic": "agreement with the code or a method paper",
        "historical": "primary or scholarly historical source", "performance": "comparative measurement with stated conditions", "theoretical": "textbook or review reference"}


def parse_bib(text):
    out = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        i, d = m.end(), 1
        while i < len(text) and d: d += (text[i] == "{") - (text[i] == "}"); i += 1
        body = text[m.end():i - 1]
        f = {k.lower(): re.sub(r"[{}\n]|\s{2,}", " ", v).strip(' "').strip() for k, v in re.findall(r"(\w+)\s*=\s*(\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}|\"[^\"]*\"|\d+)", body)}
        if m.group(2) in out: f["_duplicate"] = "1"
        out[m.group(2)] = f | {"type": m.group(1).lower()}
    return out


REQ = {"article": ("author", "title", "journal", "year"), "inproceedings": ("author", "title", "booktitle", "year"), "book": ("title", "publisher", "year")}


def audit_citations(ch, bib, evidence):
    out, (_, cites, links) = [], refs(ch)
    for eid, k in cites:
        b = bib.get(k)
        rec = {"eid": eid, "key": k, "issues": []}
        if not b: rec["issues"].append("key not found in bibliography"); rec["status"] = "missing"
        else:
            miss = [f for f in REQ.get(b["type"], ("title", "year")) if not b.get(f)]
            if miss: rec["issues"].append("missing fields: " + ", ".join(miss))
            if b.get("_duplicate"): rec["issues"].append("key defined more than once")
            ev = next((e for e in evidence if e.get("bibkey") == k), None)
            if ev:
                t = lambda s: re.sub(r"\W+", "", s.lower())
                rec["status"] = "metadata_verified" if t(ev["title"]) == t(b.get("title", "")) else "metadata_mismatch"
                if rec["status"] == "metadata_mismatch": rec["issues"].append(f"title differs from the source record: {ev['title']}")
                if ev.get("year") and str(ev["year"]) != b.get("year", ""): rec["issues"].append(f"year {b.get('year')} vs {ev['year']} in the source record (preprint/proceedings difference?)")
            else: rec["status"] = "source_not_consulted"
            rec["title"] = b.get("title", "")
        out.append(rec)
    for eid, url, text in links:
        ev = next((e for e in evidence if e["url"].rstrip("/") == url.rstrip("/")), None)
        if ev or re.search(r"arxiv\.org|doi\.org", url):
            out.append({"eid": eid, "key": url, "title": ev["title"] if ev else "", "status": "metadata_verified" if ev else "source_not_consulted",
                        "issues": ["linked paper has no bibliography entry"] + ([f"link text {text!r} does not name the paper"] if re.fullmatch(r"\d+", text) else [])})
    return out


def extract(ch, wanted=()):
    """`wanted`: phrases an evidence record refers to; their sentences are always kept."""
    out, seen = [], set()
    for e in ch.elements:
        if e.kind != "para" or not e.translatable or e.parent.count(".code."): continue
        for s in SENT.split(re.sub(r"\$\$.*?\$\$", " ", e.text)):
            s = s.strip()
            keep = any(w in s for w in wanted)
            if not keep and (len(re.sub(r"\$[^$]*\$", "", s)) < 12 or SKIP.search(s) or not ASSERT.search(s)) or s in seen: continue
            kind = next((k for k, p in CUES if re.search(p, s)), None)
            if not keep and not kind and not STRONG.search(s): continue
            seen.add(s); out.append({"eid": e.eid, "text": s, "type": kind or "theoretical"})
    return out


def ledger(ch, math, code, citations, evidence):
    by_math, cite_by = {}, {}
    for c in math["checks"]: by_math.setdefault(c["id"].split("#")[0], []).append(c)
    for c in citations: cite_by.setdefault(c["eid"], []).append(c)
    order = [e.eid for e in ch.elements]
    out = []
    wanted = [a["match"] for ev in evidence for a in ev.get("assessments", []) if a.get("chapter", ch.cid) == ch.cid]
    for n, c in enumerate(extract(ch, wanted), 1):
        s, eid = c["text"], c["eid"]
        r = {"id": f"{ch.cid}.claim.{n:04d}", **c, "evidence_required": NEED[c["type"]], "assumptions_stated": bool(ASSUME.search(s)), "limitations_stated": bool(LIMIT.search(s) or HEDGE.search(s)),
             "stronger_than_evidence": False, "evidence": [], "status": "requires_review", "basis": "no mechanical check or source record"}
        inl = [m for m in by_math.get(eid, []) if m["method"] in ("symbolic", "numeric", "structural") and any(m["id"].startswith(eid) for _ in [0])]
        inl = [m for m in inl if eq_in_sentence(m, math, s)]
        for m in inl: r["evidence"].append({"kind": "check", "ref": m["rule"], "status": m["status"], "detail": m["detail"].split("\n")[-1][:200]})
        st = {m["status"] for m in inl}
        if "contradicted" in st: r.update(status="contradicted", basis="mechanical check failed for a formula in this sentence")
        elif st & {"verified", "verified_with_assumption"}: r.update(status="supported_with_limitations", basis="formula verified mechanically; surrounding prose not checked")
        for ev in evidence:
            for a in ev.get("assessments", []):
                if a["match"] in s and a.get("chapter", ch.cid) == ch.cid:
                    r["evidence"].append({"kind": "source", "ref": ev["url"], "status": a["verdict"], "detail": a["note"], "read": ev["read"], "assessed_by": ev.get("assessed_by", "")})
                    v = {"supports": "verified", "partial": "supported_with_limitations", "contradicts": "contradicted"}[a["verdict"]]
                    if r["status"] != "contradicted" or v == "contradicted": r.update(status=v, basis=f"source consulted ({ev['read']})")
                    r["stronger_than_evidence"] |= bool(a.get("overstated"))
        for cr in cfg_code(code, order, eid, s): 
            r["evidence"].append(cr); r.update(status="verified" if cr["status"] == "supports" else "contradicted", basis="code output")
        if r["status"] == "requires_review" and cite_by.get(eid):
            r["evidence"] += [{"kind": "citation", "ref": x["key"], "status": x["status"], "detail": "; ".join(x["issues"])} for x in cite_by[eid]]
            if all(x["status"] == "source_not_consulted" for x in cite_by[eid]): r.update(status="unable_to_verify", basis="a source is cited but was not consulted")
        r["evidence_present"] = bool(r["evidence"])
        if STRONG.search(s) and not HEDGE.search(s) and r["status"] in ("requires_review", "unable_to_verify"):
            r["stronger_than_evidence"] = True; r["strong_wording"] = STRONG.search(s).group(0)
        out.append(r)
    # formulas are claims too: one entry per formula that a derivation, identity or index check could decide
    tex, groups = {q["id"]: q["tex"] for q in math["equations"]}, {}
    for m in math["checks"]:
        if m["rule"] in ("derivation-step", "free-index", "gaussian-chain", "elbo-bound", "elbo-estimator", "reparameterization", "cross-entropy-minimum", "numeric-constant", "shape-mismatch") and m["status"] in ("verified", "verified_with_assumption", "contradicted"): groups.setdefault(m["id"], []).append(m)
    for i, ms in groups.items():
        st = {m["status"] for m in ms}
        partial = "verified_with_assumption" in st or any(m["id"] == i and m["status"] in ("not_checked", "inconclusive") for m in math["checks"])
        out.append({"id": f"{ch.cid}.claim.{len(out) + 1:04d}", "eid": i.split("#")[0], "text": f"${tex[i]}$", "type": "mathematical", "evidence_required": NEED["mathematical"], "assumptions_stated": "", "limitations_stated": "", "stronger_than_evidence": "contradicted" in st,
                    "evidence": [{"kind": "check", "ref": m["rule"], "status": m["status"], "detail": m["detail"].split("\n")[-1][:200], "method": m["method"]} for m in ms], "evidence_present": True,
                    "status": "contradicted" if "contradicted" in st else "supported_with_limitations" if partial else "verified", "basis": "formula checked mechanically (" + ", ".join(sorted({m["method"] for m in ms})) + ")" + ("; not every step could be checked, or a step needs an assumption" if partial and "contradicted" not in st else "")})
    return out


def eq_in_sentence(m, math, s):
    tex = next((q["tex"] for q in math["equations"] if q["id"] == m["id"]), "")
    sq = lambda x: re.sub(r"\s", "", x)
    return sq(tex) in sq(s)


def cfg_code(code, order, eid, s):
    """`30多万个参数` next to a listing that printed 309057: compare magnitude statements with real output."""
    m = re.search(r"(\d+)(多)?万(?:多)?个参数", s)
    if not m: return []
    i = order.index(eid)
    for k in order[i + 1:i + 3]:
        v = code.get(k, {}).get("run", {}).get("value", "")
        if re.fullmatch(r"\d+", v or ""):
            lo = int(m.group(1)) * 10000; ok = lo <= int(v) < lo + 10 ** (len(m.group(1)) + 3 if int(m.group(1)) % 10 == 0 else 4) 
            return [{"kind": "execution", "ref": k, "status": "supports" if ok else "contradicts", "detail": f"listing printed {v}"}]
    return []


def load_evidence(root: Path):
    f = Path(root) / "evidence.yaml"
    return yaml.safe_load(f.read_text()) if f.exists() else []
