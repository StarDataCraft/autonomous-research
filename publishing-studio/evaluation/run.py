"""Evaluation on public manuscripts. Usage: python run.py CORPUS_DIR [--code PYTHON]

Reference counts come from the small scanner below, which shares no code with the importer.
Planted-error results measure detection of the error types listed here, not of errors in general."""
import argparse, collections, json, random, re, sys, tempfile, time
from pathlib import Path
from sps import pandoc as P, mathaudit, codeaudit, claims, figures, review, terms as T, pipeline as PL, japanese as J, export as X
from sps.ingest import parse, refs, number, d2l_to_pandoc
from sps.store import Project
import yaml

ap = argparse.ArgumentParser(); ap.add_argument("corpus"); ap.add_argument("--code", default=""); A = ap.parse_args()
C, here = Path(A.corpus), Path(__file__).parent
PROF = yaml.safe_load((Path(PL.__file__).parent / "data/profiles/jp-book.yaml").read_text())
sq = lambda s: re.sub(r"\s|\\label\{[^}]*\}|(?<!\\)%.*", "", s)


# ---------------------------------------------------------------- independent reference scanner
def scan(path):
    """Counts from raw text only."""
    raw = path.read_text()
    r = collections.Counter(); eq = collections.Counter()
    if path.suffix == ".ipynb":
        nb = json.loads(raw); r["code"] = sum(c["cell_type"] == "code" and bool("".join(c["source"]).strip()) for c in nb["cells"])
        raw = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    raw = re.sub(r":begin_tab:`([^`]+)`.*?:end_tab:", lambda m: m.group(0) if {"pytorch", "all"} & {x.strip() for x in m.group(1).split(",")} else "", raw, flags=re.S)   # text for other frameworks is set aside by design
    keep, fence = [], None
    for l in raw.split("\n"):
        m = re.match(r"^\s*(`{3,}|~{3,})", l)
        if fence:
            if m and l.strip().startswith(fence) and not l.strip().strip("`~"): fence = None
            continue
        if m: fence = m.group(1); r["code"] += 1; continue
        if re.match(r"^#{1,6}\s+\S", l): r["heading"] += 1
        keep.append(l)
    t = "\n".join(keep); t = re.sub(r"<table.*?</table>", "", t, flags=re.S)
    r["figure"] = len(re.findall(r"!\[[^\]]*\]\(", t))
    r["xref"] = len(re.findall(r":(?:numref|eqref):`", t)); r["citation"] = sum(len(m.split(",")) for m in re.findall(r":cite[tp]?:`([^`]+)`", t)); r["label"] = len(re.findall(r":(?:eq)?label:`", t))
    t = re.sub(r"`[^`\n]+`", "", t); i = 0
    while i < len(t):                                   # state machine over dollar signs
        if t[i] == "\\": i += 2; continue
        if t[i] == "$":
            d = "$$" if t[i:i + 2] == "$$" else "$"; j = i + len(d)
            while j < len(t) and t[j:j + len(d)] != d: j += 2 if t[j] == "\\" else 1
            eq[sq(t[i + len(d):j])] += 1; i = j + len(d)
        else: i += 1
    return r, eq


def model(ch):
    links = refs(ch); ch.ast["blocks"] = [b for b in ch.ast["blocks"] if not (b["t"] == "Div" and "other-tab" in b["c"][0][1])]
    xr, ci, _ = links; r = collections.Counter(e.kind for e in ch.elements)
    r["xref"], r["citation"], r["label"] = len(xr), len(ci), sum(bool(e.label) and e.kind != "code" for e in ch.elements)
    alt = collections.Counter(sq(n["c"][1]) for i in P.walk(ch.ast["blocks"]) if i["t"] == "Image" for n in P.walk(i["c"][1]) if n["t"] == "Math") if any(e.kind == "figure" and not e.attrs["inline"] for e in ch.elements) else collections.Counter()
    eq = collections.Counter(sq(n["c"][1]) for n in P.walk(ch.ast["blocks"]) if n["t"] == "Math") - alt     # a caption is stored twice (caption, alternative text)
    return r, eq


def f(a, b): return f"{a}/{b}"


def structure(files, tmp):
    tot_r, tot_m, tp, n_ref, n_mod, exact, bad = collections.Counter(), collections.Counter(), 0, 0, 0, 0, []
    keys = ("heading", "code", "figure", "xref", "citation", "label")
    for p in files:
        try: ch = parse(p, "c", tmp / "m", tabs=("pytorch", "all"))
        except Exception as e: bad.append((p.name, f"import failed: {e}")); continue
        r, q = scan(p); m, g = model(ch)
        for k in keys: tot_r[k] += r[k]; tot_m[k] += min(m[k], r[k])
        same = all(r[k] == m[k] for k in keys) and q == g; exact += same
        if not same: bad.append((p.name, {k: (r[k], m[k]) for k in keys if r[k] != m[k]} | ({"eq_missing": list((q - g))[:2], "eq_extra": list((g - q))[:2]} if q != g else {})))
        tp += sum((q & g).values()); n_ref += sum(q.values()); n_mod += sum(g.values())
    return {"files": len(files), "files_identical": exact, "preserved": {k: f(tot_m[k], tot_r[k]) for k in keys}, "equations_reference": n_ref, "equation_recall": round(tp / n_ref, 4), "equation_precision": round(tp / n_mod, 4), "differences": bad}


def roundtrip(files, tmp):
    """source -> DOCX/LaTeX by pandoc -> import again."""
    out = {}
    for fmt, ext in (("docx", ".docx"), ("latex", ".tex")):
        agg = collections.Counter(); eqs = [0, 0]
        for p in files:
            a = parse(p, "c", tmp / "m"); q = tmp / (p.stem + ext)
            P.run(["-f", "json", "-t", fmt, "-s", "--no-highlight", "-o", q], json.dumps(a.ast)); b = parse(q, "c", tmp / "m2")
            x, y = collections.Counter(e.kind for e in a.elements), collections.Counter(e.kind for e in b.elements)
            for k in ("heading", "equation", "code", "table"): agg[k + "_in"] += x[k]; agg[k + "_out"] += min(x[k], y[k])
            ma, mb = (sum(n["t"] == "Math" for n in P.walk(c.ast["blocks"])) for c in (a, b)); eqs[0] += min(ma, mb); eqs[1] += ma
        out[fmt] = {k: f(agg[k + "_out"], agg[k + "_in"]) for k in ("heading", "equation", "code", "table")} | {"all_formulas": f(*eqs)}
    return out


# ---------------------------------------------------------------- planted errors
def findings(path, tmp, tm, bib, trans=None):
    ch = parse(path, "c", tmp / "m"); num = number([ch])
    m = mathaudit.audit(ch, tmp / "v"); code = codeaudit.audit(ch, {})
    cit = claims.audit_citations(ch, bib, []); fig = figures.audit(tmp, ch, num, PROF)
    use = T.usage(tm, [ch], "zh")
    ctx = {"translations": trans or {}, "profile": PROF, "labels": set(num) | {e.label for e in ch.elements if e.label}, "lang": "zh", "source_ja": False, "term_issues": T.inconsistencies(tm, use), "term_check": lambda a, b: T.check_pair(tm, a, b)}
    return ch, review.run(ch, {"math": m, "code": code, "citations": cit, "claims": claims.ledger(ch, m, code, cit, []), "figures": fig}, ctx)


def sub1(pat, rep, s, rng):
    ms = list(re.finditer(pat, s, re.S))
    if not ms: return None
    m = rng.choice(ms); return s[:m.start()] + (rep(m) if callable(rep) else m.expand(rep)) + s[m.end():]


PLANT = {   # name: (pattern, replacement, rules that count as detection)
    "broken cross-reference": (r":numref:`([^`]+)`", r":numref:`\1_x`", {"unresolved-reference"}),
    "wrong citation key": (r":cite[tp]?:`([^`,]+)`", r":cite:`\1x`", {"citation"}),
    "caption removed": (r"!\[[^\]]+\]\(", "![](", {"missing-caption"}),
    "unbalanced brace in formula": (r"\$\$([^$]*?)\\frac\{([^{}]*)\}\{([^{}]*)\}", r"$$\1\\frac{\2}{\3", {"unbalanced"}),
    "Chinese text inside formula": (r"(\$\$)([^$]*?\\mathbf\{\w\})", r"\1\2其中", {"cjk-in-math"}),
    "import removed": (r"\n(?:import torch|from torch import nn)\n", "\n", {"undefined-name", "used-before-definition"}),
    "syntax error in listing": (r"(```\{\.python \.input\}\n#@tab (?:pytorch|all)[^`]*?\n(?:def|for) [^\n]*):\n", r"\1\n", {"syntax-error"}),
    "heading level skipped": (r"\n## (?!#)", "\n#### ", {"heading-jump"}),
    "term variant (梯度→斜率)": (r"梯度", "斜率", {"term-inconsistency"}),
    "English sentence left in text": (r"。\n", "。Note that this value depends on the choice of the learning rate.\n", {"untranslated-passage"}),
}
MATH = {    # small self-contained derivations with one planted error each, and their correct twins
    "sign flipped in derivation": (r"设 $x_i$ 为实数。" "\n\n" r"$$\sum_{i=1}^n (x_i - \mu)^2 = \sum_{i=1}^n x_i^2 %s 2 \mu \sum_{i=1}^n x_i + n \mu^2$$", "-", "+", {"derivation-step"}),
    "wrong log rule": (r"设 $p_i$ 为概率分布。" "\n\n" r"$$\sum_{i=1}^n \log \frac{\exp(x_i)}{\exp(y_i)} = \sum_{i=1}^n x_i %s \sum_{i=1}^n y_i$$", "-", "+", {"derivation-step"}),
    "wrong product limit": (r"设 $\alpha_i$ 为系数。" "\n\n" r"$$\bar{\alpha}_t = \prod_{i=1}^%s \alpha_i$$", "t", "T", {"free-index"}),
    "transposed weight matrix": (r"设 $\mathbf{X} \in \mathbb{R}^{n \times d}$，$\mathbf{W} \in \mathbb{R}^{%s}$。" "\n\n" r"$$\mathbf{H} = \mathbf{X} \mathbf{W}$$", r"d \times h", r"h \times d", {"shape-mismatch"}),
    "bias with wrong shape": (r"设 $\mathbf{X} \in \mathbb{R}^{n \times d}$，$\mathbf{W} \in \mathbb{R}^{d \times h}$，$\mathbf{b} \in \mathbb{R}^{1 \times %s}$。" "\n\n" r"$$\mathbf{H} = \mathbf{X} \mathbf{W} + \mathbf{b}$$", "h", "d", {"shape-mismatch"}),
    "variance replaced by std. deviation": (r"前向过程为 $q(\mathbf{x}_t | \mathbf{x}_{t-1}) = \mathcal{N}(\mathbf{x}_t; \sqrt{\alpha_t} \mathbf{x}_{t-1}, (1-\alpha_t) \mathbf{I})$，于是 $q(\mathbf{x}_t | \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_t; \sqrt{\bar{\alpha}_t} \mathbf{x}_0, %s \mathbf{I})$。", r"(1-\bar{\alpha}_t)", r"\sqrt{1-\bar{\alpha}_t}", {"gaussian-chain"}),
    "mean not under a square root": (r"前向过程为 $q(\mathbf{x}_t | \mathbf{x}_{t-1}) = \mathcal{N}(\mathbf{x}_t; \sqrt{1-\beta_t} \mathbf{x}_{t-1}, \beta_t \mathbf{I})$，于是 $q(\mathbf{x}_t | \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_t; %s \mathbf{x}_0, (1-\bar{\alpha}_t) \mathbf{I})$。", r"\sqrt{\bar{\alpha}_t}", r"\bar{\alpha}_t", {"gaussian-chain"}),
    "wrong rounded constant": (r"换底后得到 $\log(2) \approx %s$ 纳特。", "0.693", "0.639", {"numeric-constant"}),
    "wrong gradient factor": (r"设 $x_i$ 为实数。" "\n\n" r"$$\partial_{x_j} \sum_{i=1}^n x_i^2 = %s x_j$$", "2", "3", {"derivation-step"}),
    "wrong Jensen-type equality": (r"设 $x_i$ 为实数。" "\n\n" r"$$\log \sum_{i=1}^n \exp(x_i) = %s$$", r"\log ( \sum_{k=1}^n \exp(x_k) )", r"\sum_{i=1}^n x_i", {"derivation-step"}),
    "ELBO estimator sign": (r"单样本估计为 $\log p(x|z) + \log p(z) %s \log q(z|x)$。", "-", "+", {"elbo-estimator", "derivation-step"}),
    "swapped derivative of log": (r"设 $x_j$ 为正数。" "\n\n" r"$$\partial_{x_j} \sum_{i=1}^n \exp(x_i) = %s$$", r"\exp(x_j)", r"x_j", {"derivation-step"}),
}


def plant(files, tmp, tm, bib, per=8):
    rng, out, new_other = random.Random(20261225), {}, 0
    base = {}
    for name, (pat, rep, rules) in PLANT.items():
        pool = [p for p in files if re.search(pat, p.read_text(), re.S)]; rng.shuffle(pool); hit = n = 0; miss = []
        for p in pool[:per]:
            s = sub1(pat, rep, p.read_text(), rng)
            if s is None: continue
            if p not in base: base[p] = collections.Counter((x["rule"], x["message"]) for x in findings(p, tmp, tm, bib)[1])
            q = tmp / p.name; q.write_text(s); now = collections.Counter((x["rule"], x["message"]) for x in findings(q, tmp, tm, bib)[1])
            n += 1; ok = any(r in rules for r, _ in now - base[p]); hit += ok
            if not ok: miss.append(p.name)
        out[name] = {"detected": f(hit, n), "missed_in": miss}
    mt, fp = {}, 0
    for name, (tpl, good, bad, rules) in MATH.items():
        res = []
        for v in (good, bad):
            q = tmp / "m.md"; q.write_text("# 检查\n\n" + tpl.replace("%s", v) + "\n"); res.append(any(x["rule"] in rules for x in findings(q, tmp, tm, bib)[1]))
        mt[name] = {"error_detected": res[1], "correct_version_flagged": res[0]}
    return {"text_and_code": out, "mathematics": mt, "mathematics_detected": f(sum(x["error_detected"] for x in mt.values()), len(mt)), "correct_formulas_flagged": f(sum(x["correct_version_flagged"] for x in mt.values()), len(mt))}


def translation_faults(tm, sample):
    """Damage the Japanese drafts of the sample project in five ways."""
    pj = Project(sample); cur = list(J.current(pj).values()); rng = random.Random(7)
    zf, jf = T.matcher(tm, "zh"), T.matcher(tm, "ja")
    rules = lambda a, b: {x["rule"] for x in J.integrity(a, b) + J.lint(b, PROF) + T.check_pair(tm, a, b, jf, zf)}
    kinds = {"formula altered": (lambda s: re.sub(r"\$([^$]+)\$", r"$\1'$", s, count=1), lambda s: "$" in s, {"integrity-math"}), "number altered": (lambda s: re.sub(r"\d{2,}", lambda m: str(int(m.group()) + 1), s, count=1), lambda s: re.search(r"\d{2,}", J.prose(s)), {"integrity-numbers"}),
             "simplified character": (lambda s: s.replace("学習", "学习", 1), lambda s: "学習" in s, {"simplified-character"}), "register changed": (lambda s: re.sub(r"である。", "です。", s, count=1), lambda s: "である。" in s, {"register-mix"}),
             "discouraged term": (lambda s: s.replace("エンコーダ", "符号化器", 1).replace("ノイズ水準", "ノイズレベル", 1), lambda s: re.search("(?<!オート)エンコーダ|ノイズ水準", s), {"term-variant"}),
             "second half dropped": (lambda s: s[: len(s) // 2], lambda s: len(s) > 120, {"possible-omission", "integrity-math", "integrity-numbers", "integrity-code", "unbalanced-brackets", "term-missing"})}
    out = {}
    for k, (fn, ok, want) in kinds.items():
        pool = [c for c in cur if ok(c["proposed"])]; rng.shuffle(pool); n = h = 0
        for c in pool[:15]:
            b = fn(c["proposed"])
            if b == c["proposed"]: continue
            n += 1; h += bool((rules(c["original"], b) - rules(c["original"], c["proposed"])) & want)
        out[k] = f(h, n)
    return out


t0 = time.time(); R = {}
with tempfile.TemporaryDirectory() as d:
    tmp = Path(d); d2l, tf = sorted((C / "d2l-zh").glob("*.md")), sorted((C / "tf-zh").glob("*.ipynb"))
    R["structure_d2l_zh"] = structure(d2l, tmp); R["structure_tf_zh"] = structure(tf, tmp); R["structure_d2l_ja"] = structure([C / "d2l-ja/gan.md"], tmp)
    R["roundtrip"] = roundtrip(random.Random(1).sample(d2l, 15), tmp)
    ox = {}
    for p in sorted((C / "openintro").glob("*.tex")):
        s = p.read_text(); ref = {"heading": len(re.findall(r"^\s*\\(?:chapter|section|subsection)\*?\{", s, re.M)), "display": len(re.findall(r"\\begin\{(?:align\*?|equation\*?|eqnarray\*?)\}|\\\[", s))}
        try: ch = parse(p, "c", tmp / "m"); k = collections.Counter(e.kind for e in ch.elements); ox[p.name] = {"heading": f(k["heading"], ref["heading"]), "display_equations": f(k["equation"], ref["display"])}
        except Exception as e: ox[p.name] = f"import failed: {str(e)[:200]}"
    R["native_latex_openintro"] = ox
    pj = Project.init(tmp / "terms"); T.load(pj, here.parent / "sample/terms.yaml"); T.add(pj, "gradient", {"zh_alt": ["斜率"]}, "evaluation", "automation"); tm = T.all_terms(pj)
    bib = claims.parse_bib((here.parent / "sample/assets/d2l.bib").read_text())
    R["planted"] = plant(d2l, tmp, tm, bib)
    R["planted_translation"] = translation_faults(tm, here.parent / "sample/project")
    if A.code:
        ch = parse(C / "d2l-ja/gan.md", "c", tmp / "m"); cd = codeaudit.audit(ch, {"python": A.code, "cell_timeout": 200})
        R["code_d2l_ja_gan"] = {"status": collections.Counter(v["status"] for v in cd.values()), "listings": {k: [v["status"], v["detail"][:200], v.get("run", {}).get("stdout", "")[-120:]] for k, v in cd.items()}}
    # material for judging false alarms: every medium-or-higher finding on 12 unseen chapters
    rng = random.Random(99); fs = []
    for p in rng.sample([q for q in d2l if "softmax-regression.md" not in q.name], 12): fs += [{"file": p.name, **{k: x[k] for k in ("rule", "severity", "method", "eid", "message", "evidence")}} for x in findings(p, tmp, tm, bib)[1] if x["severity"] != "low"]
    (here / "unseen-findings.json").write_text(json.dumps(fs, ensure_ascii=False, indent=1))
    R["unseen_chapter_findings"] = collections.Counter(x["rule"] for x in fs)
R["seconds"] = round(time.time() - t0)
(here / "results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1)); print(json.dumps(R, ensure_ascii=False, indent=1))
