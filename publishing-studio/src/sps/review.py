"""Six independent reviewers over the audit results. Reviewers only report; nothing is applied.

Each finding states how it was established (method) so that mechanical facts and hints stay apart."""
from __future__ import annotations
import difflib, hashlib, re
from collections import defaultdict
from . import japanese as J, claims as C
from .ingest import refs

SEV = {"critical": 4, "high": 3, "medium": 2, "low": 1}
WEIGHT = {"mechanical": 1.0, "heuristic": 0.5}


def F(reviewer, rule, sev, eid, msg, evidence="", method="mechanical", suggestion="", key=""):
    h = hashlib.sha256(f"{rule}|{eid}|{key or msg}".encode()).hexdigest()[:8]
    return {"id": f"F-{h}", "reviewer": reviewer, "rule": rule, "severity": sev, "eid": eid, "message": msg, "evidence": str(evidence)[:900],
            "method": method, "suggestion": suggestion, "score": SEV[sev] * WEIGHT[method]}


def scientific(ch, r, ctx):
    out = []
    for c in r["claims"]:
        if c["status"] == "contradicted" and any(e["kind"] == "source" for e in c["evidence"]):
            out.append(F("scientific", "claim-contradicted", "high", c["eid"], f"Contradicted by a consulted source: {c['text'][:90]}", [e for e in c["evidence"] if e["kind"] == "source"], "heuristic"))
        elif c["status"] == "supported_with_limitations" and c["stronger_than_evidence"]:
            out.append(F("scientific", "overstated-claim", "medium", c["eid"], f"Wording goes beyond the source: {c['text'][:90]}", c["evidence"], "heuristic"))
        elif c["type"] in ("historical", "performance") and c["status"] in ("requires_review", "unable_to_verify"):
            out.append(F("scientific", "claim-needs-source", "medium" if c.get("strong_wording") else "low", c["eid"], f"{c['type']} claim without a consulted source: {c['text'][:90]}", c["evidence_required"], "heuristic"))
    # role consistency for latent-variable models: q(z|x) is the encoder/inference model, p(x|z) the decoder/generative model
    head, sec_text = {e.eid: e for e in ch.elements if e.kind == "heading"}, defaultdict(list)
    for e in ch.elements:
        if e.kind == "para": sec_text[e.section].append(e)
    enc, dec = r"编码|推理|推断|识别|エンコーダ|推論|認識|[Ee]ncoder|[Ii]nference|[Rr]ecognition", r"解码|生成网络|生成模型|デコーダ|生成|[Dd]ecoder|[Gg]enerat"
    for sid, ps in sec_text.items():
        h = head.get(sid)
        if not h: continue
        t = ps[0].text; opening = t[:60]
        q, p = re.search(r"\$q\(z\|x\)\$", opening), re.search(r"\$p\(x\|z\)\$", opening)
        if q and not p and re.search(dec, h.text) and not re.search(enc, h.text):
            out.append(F("scientific", "encoder-decoder-swapped", "high", sid, f"Heading “{h.text}” names the generative side, but the section defines the approximate posterior q(z|x), i.e. the encoder / inference network", opening, "heuristic", "Swap or rename the heading"))
        if p and not q and re.search(enc, h.text) and not re.search(dec, h.text):
            out.append(F("scientific", "encoder-decoder-swapped", "high", sid, f"Heading “{h.text}” names the inference side, but the section defines p(x|z), i.e. the decoder / generative network", opening, "heuristic", "Swap or rename the heading"))
        whole = " ".join(e.text for e in ps)
        if re.search(r"(?:编码器输出的参数|エンコーダが出力)", whole):
            for e in ps:
                m = re.search(r"[^。]*(?:解码器(?:参数|输出)|デコーダ(?:の)?(?:パラメータ|出力))[^。]*", e.text)
                if m and re.search(r"逼近|近似|推导|它们|これら|\\mu|得", m.group(0)) and "?" not in m.group(0):
                    out.append(F("scientific", "decoder-for-encoder", "high", e.eid, "μ and σ are attributed to the decoder, while the same section says the encoder outputs the parameters of q(z|x)", m.group(0), "heuristic", "Replace decoder with encoder"))
    return out


MATH_SEV = {"gaussian-chain": "critical", "free-index": "critical", "derivation-step": "high", "shape-mismatch": "high", "numeric-constant": "high", "elbo-bound": "high", "elbo-estimator": "high", "unbalanced": "high",
            "cjk-in-math": "medium", "argmax-target": "medium", "orientation-switch": "medium", "shape-redeclared": "medium", "bracket-notation": "low", "case-notation": "low", "undefined-symbol": "low"}


def mathematical(ch, r, ctx):
    out, tex = [], {q["id"]: q["tex"] for q in r["math"]["equations"]}
    whole = " ".join(e.text for e in ch.elements if e.kind == "para")
    norm = re.search(r"独热|概率(?:向量|分布)|one-hot|総和.{0,4}1|和为1|ワンホット|確率(?:ベクトル|分布)", whole)
    for c in r["math"]["checks"]:
        eid = c["id"].split("#")[0]
        if c["status"] == "contradicted" or c["method"] == "heuristic" or c["rule"] in ("orientation-switch", "shape-redeclared"):
            m = "heuristic" if c["method"] == "heuristic" or c["rule"] in ("orientation-switch",) else "mechanical"
            msg = c["detail"].split("\n")[-1] if c["rule"] != "gaussian-chain" else f"Printed covariance {c['printed_cov']} does not follow from the printed one-step kernel; composing the kernel gives 1 - \\bar{{\\alpha}}_t"
            out.append(F("mathematical", c["rule"], MATH_SEV.get(c["rule"], "medium"), eid, msg, c["step"] + (f" [script {c['script']}]" if c.get("script") else ""), m, key=c["step"] + c.get("part", "")))
        elif c["status"] == "verified_with_assumption" and not norm:
            out.append(F("mathematical", "missing-assumption", "medium", eid, f"Step holds only if {', '.join(c['assumption'])} is normalised; no such statement was found in the chapter", c["step"]))
    return out


def software(ch, r, ctx):
    out = []
    for eid, c in r["code"].items():
        if c["status"] in ("failed", "timeout"):
            out.append(F("software", "code-fails", "high", eid, f"Listing does not run: {c['detail'][:160]}", c["detail"]))
        if c["status"] == "output_differs":
            out.append(F("software", "output-differs", "medium", eid, "Printed output is not what the listing produces with current packages", c["detail"]))
        for s in c["static"]:
            if s["rule"] == "undefined-name" and c["status"].startswith("passed"): continue
            out.append(F("software", s["rule"], s["severity"], eid, s["detail"], key=s["detail"]))
    return out


def japanese_editor(ch, r, ctx):
    out, cur = [], ctx["translations"]
    for e in ch.elements:
        t = cur.get(e.eid)
        if not t: continue
        corr = t["category"] == "correction"
        for i in J.integrity(t["original"], t["proposed"]):
            out.append(F("japanese", i["rule"], "low" if corr and i["severity"] == "high" else i["severity"], e.eid, i["detail"] + (" (declared as a correction)" if corr else ""), t["reason"] if corr else ""))
        for i in J.lint(t["proposed"], ctx["profile"]): out.append(F("japanese", i["rule"], i["severity"], e.eid, i["detail"], t["proposed"][:200]))
        for i in ctx["term_check"](t["original"], t["proposed"]):
            if corr and i["rule"] == "term-missing": continue
            out.append(F("japanese", i["rule"], "medium" if i["rule"] == "term-variant" else "low", e.eid, i["detail"], method="mechanical" if i["rule"] == "term-variant" else "heuristic"))
        if t["original"] != e.md: out.append(F("japanese", "stale-translation", "high", e.eid, "The source changed after this draft was written"))
    if ctx["source_ja"]:
        for e in ch.elements:
            if e.translatable:
                for i in J.lint(e.md, ctx["profile"]): out.append(F("japanese", i["rule"], i["severity"], e.eid, i["detail"], e.md[:200]))
    return out


def pedagogical(ch, r, ctx):
    out, seen, sec = [], set(), defaultdict(list)
    exp = re.compile(r"(?<![A-Za-z0-9_])([A-Z][A-Za-z]*[A-Z][A-Za-z]*)(?![A-Za-z0-9_])")
    known = {"GPU", "CPU", "API", "GIF", "RGB", "MNIST", "CIFAR", "ID", "URL", "TFP", "PyTorch", "TensorFlow", "GitHub"}
    for e in ch.elements:
        sec[e.section].append(e)
        if not e.translatable: continue
        s = J.prose(e.md); quoted = re.sub(r"['‘][A-Z].*?['’]", " ", s)
        for m in exp.finditer(quoted):
            a = m.group(1)
            if a in seen or a in known or len(a) > 6 or not re.fullmatch(r"[A-Z]{2,}\w*|U-?Net|UNet", a): continue
            seen.add(a); near = s[max(0, m.start() - 40): m.end() + 60]
            if not re.search(r"[(（][^)）]*%s|%s\s*[(（]" % (re.escape(a), re.escape(a)), near):
                out.append(F("pedagogical", "unexpanded-acronym", "low", e.eid, f"{a} is used without its full name at first mention", near, "heuristic"))
        if len(s) > 450: out.append(F("pedagogical", "long-paragraph", "low", e.eid, f"paragraph of {len(s)} characters; consider splitting", s[:60], "heuristic"))
    for sid, es in sec.items():
        if es and es[0].kind == "heading" and len(es) > 1 and es[1].kind == "equation": out.append(F("pedagogical", "equation-before-text", "low", sid, "section starts with a formula before any explanation", method="heuristic"))
        drill = es and es[0].kind == "heading" and re.search(r"练习|習題|演習|[Ee]xercise", es[0].text)   # parallel wording is normal there
        ps = [] if drill else [e for e in es if e.kind == "para" and len(re.sub(r"\$[^$]*\$", "", e.text)) > 18]
        for i, a in enumerate(ps):
            for b in ps[i + 1:i + 13]:      # nearby repetition only; keeps long unstructured texts fast
                if min(len(a.text), len(b.text)) < 0.4 * max(len(a.text), len(b.text)): continue
                k = difflib.SequenceMatcher(None, a.text, b.text).ratio()
                if k > 0.62: out.append(F("pedagogical", "near-duplicate", "medium", b.eid, f"repeats {a.eid} almost verbatim ({k:.0%} similar)", a.text[:100] + " ⟷ " + b.text[:100], "heuristic", key=a.eid))
        for e in es:
            if e.kind == "code" and e.text.count("\n") > 60: out.append(F("pedagogical", "long-listing", "low", e.eid, f"listing of {e.text.count(chr(10)) + 1} lines without a break", method="heuristic"))
    return out


def production(ch, r, ctx):
    out, (xr, cites, links) = [], refs(ch)
    here = {e.label for e in ch.elements if e.label}
    for eid, t, _ in xr:
        if t not in ctx["labels"]: out.append(F("production", "unresolved-reference", "high", eid, f"reference to {t}, which is not in the imported manuscript"))
    n = {t for _, t, _ in xr}
    for e in ch.elements:
        if e.kind == "equation" and e.label and e.label not in n: out.append(F("production", "unused-equation-label", "low", e.eid, f"equation label {e.label} is never referenced"))
    prev = 0
    for e in ch.elements:
        if e.kind == "heading":
            if prev and e.level > prev + 1: out.append(F("production", "heading-jump", "medium", e.eid, f"heading level jumps from {prev} to {e.level}"))
            prev = e.level
        if e.kind == "raw": out.append(F("production", "raw-markup", "low", e.eid, f"raw {e.attrs.get('format')} block is not exported", e.text[:120]))
        if e.translatable and ctx["lang"] in ("zh", "ja"):
            s = J.prose(e.md); m = re.search(r"(?:[A-Za-z][\w'’-]*[ ,]+){7,}[\w.]+", re.sub(r"['‘“\"][A-Z].*?['’”\"]", " ", s))
            if m and re.search(r"[\u3400-\u9fff]", s): out.append(F("production", "untranslated-passage", "high", e.eid, "an English sentence was left inside the text", m.group(0)))
            if re.search(r"[\u4e00-\u9fff][,;:](?!/)|[\u4e00-\u9fff]\s*[,]\s*[\u4e00-\u9fff]", s): out.append(F("production", "halfwidth-punctuation", "low", e.eid, "half-width punctuation inside CJK text", re.search(r".{0,12}[\u4e00-\u9fff]\s*[,;:].{0,8}", s).group(0)))
            if re.search(r"。\s*(?:。|，)|，，|、、", s): out.append(F("production", "double-punctuation", "low", e.eid, "doubled punctuation"))
    for f in r["figures"]:
        for i in f["issues"]: out.append(F("production", i["rule"], i["severity"], f["eid"], i["detail"]))
    for c in r["citations"]:
        for i in c["issues"]: out.append(F("production", "citation", "high" if "not found" in i else "low", c["eid"], f"{c['key']}: {i}", method="mechanical"))
    for t in ctx["term_issues"]:
        els = [x for v in t["elements"].values() for x in v if x.startswith(ch.cid + ".")]
        if els: out.append(F("production", "term-inconsistency", "medium", els[0], f"{t['preferred']} is also written " + ", ".join(f"{w} ({n}x)" for w, n in t["counts"].items() if w != t["preferred"]), f"{t['counts']}; elements {els[:12]}", key=t["term"]))
    return out


REVIEWERS = {"scientific": scientific, "mathematical": mathematical, "software": software, "japanese": japanese_editor, "pedagogical": pedagogical, "production": production}


def run(ch, results, ctx):
    fs = {}
    for fn in REVIEWERS.values():
        for f in fn(ch, results, ctx): fs.setdefault(f["id"], f)
    return sorted(fs.values(), key=lambda f: -f["score"])
