"""Proofs: the edition with every proposed change visible, its reason and its evidence.

DOCX  real Word revisions and comments; an editor accepts or rejects them in Word, and
      `read_back` turns the returned file into recorded decisions under the editor's name.
PDF   the affected pages, corrections in red, notes in the margin, a list of changes in front."""
from __future__ import annotations
import copy, difflib, json, re, subprocess, zipfile
from pathlib import Path
from lxml import etree
from . import pandoc as P, export as X, figures, japanese as J
from .ingest import number, get_at
from .store import now

W, M = X.W, X.M
RED = "C1121F"


def propose_source(pj, path):
    """Load proposed corrections of the source text (same file format as Japanese drafts)."""
    els = {e.eid: e for c in pj.chapters() for e in c.elements if e.translatable}
    cur = {c["eid"]: c for c in pj.changes("source") if c["status"] != "rejected"}; n = 0
    for eid, d in J.FileAdapter(path).draft([{"eid": k} for k in els]).items():
        if eid in cur and (cur[eid]["proposed"] == d["ja"] or cur[eid]["reviewer_type"] == "human"): continue
        c = d["corrections"]
        pj.propose(eid, els[eid].md, d["ja"], "; ".join(x["reason"] for x in c), "; ".join(x["evidence"] for x in c), d["actor"], "automation", "source", c[0]["kind"] if c else "correction"); n += 1
    return n


# ---------------------------------------------------------------- inline diff
def atoms(inl):
    """Characters of plain text one by one, everything else (formula, code, link) as one unit."""
    out = []
    for x in inl:
        if x["t"] == "Str": out += [{"t": "Str", "c": w} for w in re.findall(r"[A-Za-z0-9_.\-']+|.", x["c"], re.S)]
        else: out.append({"t": "Space"} if x["t"] == "SoftBreak" else x)
    return out


def diff(a, b):
    """[(op, inlines)] with op in = - +; equal islands shorter than three characters are absorbed."""
    a, b = atoms(a), atoms(b); k = lambda s: [json.dumps(x, sort_keys=True, ensure_ascii=False) for x in s]
    ops = []
    for tag, i, j, m, n in difflib.SequenceMatcher(None, k(a), k(b), autojunk=False).get_opcodes():
        small = tag == "equal" and j - i < 3 and i and j < len(a) and all(x["t"] in ("Str", "Space") for x in a[i:j]) 
        if tag != "equal" and ops and ops[-1][0] == "x": ops[-1][1].extend(a[i:j]); ops[-1][2].extend(b[m:n])
        elif small and ops and ops[-1][0] == "x": ops[-1][1].extend(a[i:j]); ops[-1][2].extend(b[m:n])
        else: ops.append(["=" if tag == "equal" else "x", a[i:j], b[m:n]])
    out = []
    for op, x, y in ops:
        if op == "=": out.append(("=", x))
        else: out += [(s, z) for s, z in (("-", x), ("+", y)) if z]
    return out


def changes_for(pj, lang):
    """Changes to show: source corrections, or passages of the Japanese edition a person has reworded."""
    if lang == pj.config["source_lang"]: return [c for c in pj.changes("source") if c["status"] in ("pending", "deferred", "accepted")]
    out = []
    for c in J.current(pj).values():
        first = c["history"][0]["proposed"]
        if first != c["proposed"]: out.append(c | {"original": first})
    return out


# ---------------------------------------------------------------- DOCX
def build(pj, prof, lang, fmt, mark, outdir):
    """Assemble the edition, with `mark(change, number, old, new)` supplying the marked inlines."""
    prof = prof | X.ZH if lang == "zh" else prof
    chs, num, reg = pj.chapters(), number(pj.chapters()), figures.assets(pj.root, lang)
    cs = changes_for(pj, lang); els = {e.eid: (c, e) for c in chs for e in c.elements}
    cs = sorted((c for c in cs if c["eid"] in els), key=lambda c: (els[c["eid"]][0].cid, els[c["eid"]][1].order))
    new = P.md_to_inlines([c["proposed"] for c in cs]); old = P.md_to_inlines([c["original"] for c in cs])
    for i, (c, a, b) in enumerate(zip(cs, old, new), 1):
        ch, e = els[c["eid"]]; get_at(ch.ast, e.path)[:] = mark(c, i, a, b)
    blocks = []
    for c in chs: blocks += X.transform(c, num, prof, fmt, pj.root, outdir, reg)[0]
    return chs, cs, blocks, prof, num, els


def docx_proof(pj, prof, lang, path):
    out = path.parent; out.mkdir(parents=True, exist_ok=True); stamp = now()[:19] + "Z"
    who = "Scientific Publishing Studio"
    sp = lambda cls, inl, **kv: {"t": "Span", "c": [[kv.pop("id_", ""), cls, [[k, v] for k, v in kv.items()]], inl]}

    def mark(c, i, a, b):
        note = f"【{c['id']}】{'请确认：' if c['category'] == 'query' else ''}{c['reason']}" + (f"　依据：{c['evidence']}" if c["evidence"] and not c["evidence"].startswith("{") else "")
        meta = {"author": who, "date": stamp}
        body = [{"=": lambda x: x, "-": lambda x: [sp(["deletion"], x, **meta)], "+": lambda x: [sp(["insertion"], x, **meta)]}[op](x) for op, x in diff(a, b)]
        return [sp(["comment-start"], [X.S(note)], id=str(i), **meta), sp([], [], id_=c["id"]), *[y for x in body for y in x], sp(["comment-end"], [], id=str(i))]

    chs, cs, blocks, prof, num, els = build(pj, prof, lang, "docx", mark, out)
    ref = out / "_reference.docx"; X.reference_docx(ref, prof)
    bibs = sum((["--bibliography", str((pj.root / b).resolve())] for b in pj.config.get("bibliography", [])), [])
    ast = P.wrap(blocks, chs[0].ast, {"title": {"t": "MetaInlines", "c": [X.S((pj.config.get("titles") or {}).get(lang, pj.config["title"]) + ("（修订稿）" if lang == "zh" else "（修正履歴付き）"))]}, "lang": {"t": "MetaString", "c": "zh-Hans" if lang == "zh" else "ja"}})
    P.run(["-f", "json", "-t", "docx", "--reference-doc", ref.resolve(), "-o", path.resolve(), "--citeproc", *bibs], json.dumps(ast), cwd=out); ref.unlink()
    X.finish_docx(path, prof, lang)
    state = paragraphs(path)
    pj.put(f"proof-{lang}", {c["id"]: {"eid": c["eid"], "original": state[c["id"]]["original"], "proposed": state[c["id"]]["proposed"]} for c in cs if c["id"] in state})
    with zipfile.ZipFile(path) as z: ncom = len(list(etree.fromstring(z.read("word/comments.xml")).iter(W + "comment")))
    marked = sum(state[c["id"]]["open"] for c in cs if c["id"] in state)
    return {"path": path.name, "changes": len(cs), "located": len([c for c in cs if c["id"] in state]), "comments": ncom, "passages_with_revisions": marked,
            "ok": ncom == len(cs) == len([c for c in cs if c["id"] in state]) and marked == sum(c["original"] != c["proposed"] for c in cs)}


def paragraphs(path):
    """change id -> text with all revisions rejected / accepted, and whether any revision is still open."""
    import docx
    root, out = docx.Document(str(path)).element, {}
    for b in root.iter(W + "bookmarkStart"):
        if not re.fullmatch(r"CH-\d+", b.get(W + "name") or ""): continue
        p = next(a for a in b.iterancestors() if a.tag == W + "p")
        r = {"original": "", "proposed": "", "open": False}
        shape = {M + "rad": "√", M + "f": "÷", M + "sSup": "^", M + "sSub": "_", M + "bar": "¯", M + "acc": "ˆ"}   # a formula is more than its letters
        for t in p.iter(W + "t", W + "delText", M + "t", *shape):
            up = {a.tag for a in t.iterancestors()}; s = shape.get(t.tag) or t.text or ""
            if W + "ins" in up: r["open"] = True; r["proposed"] += s
            elif W + "del" in up: r["open"] = True; r["original"] += s
            else: r["original"] += s; r["proposed"] += s
        out[b.get(W + "name")] = r
    return out


def read_back(pj, path, by, lang=None):
    """Record what an editor did in Word. Passages with revisions still open are left undecided."""
    lang = lang or pj.config["source_lang"]; ref, got = pj.get(f"proof-{lang}"), paragraphs(path)
    if not ref: raise ValueError("no proof was exported from this project")
    sq, res = lambda s: re.sub(r"\s", "", s), {}
    for cid, r in ref.items():
        if pj.change(cid)["status"] in ("accepted", "rejected"): res[cid] = "already decided"; continue
        g = got.get(cid)
        if not g: res[cid] = "not found: passage or its marker was deleted; decide by hand"; continue
        if g["open"]: res[cid] = "undecided"; continue
        t = sq(g["proposed"])
        if sq(r["original"]) == sq(r["proposed"]): res[cid] = "query: answer it by hand" if t == sq(r["original"]) else f"query answered in Word: {g['proposed'][:80]}"; continue
        if t == sq(r["proposed"]): pj.decide(cid, "accept", by, reason="accepted in Word"); res[cid] = "accepted"
        elif t == sq(r["original"]): pj.decide(cid, "reject", by, reason="rejected in Word"); res[cid] = "rejected"
        else: res[cid] = f"reworded in Word; enter the final wording with `sps change revise {cid}`: {g['proposed'][:80]}"
    return res


# ---------------------------------------------------------------- PDF
def tex(blocks_or_inl):
    b = [{"t": "Plain", "c": blocks_or_inl}]
    return P.write(P.wrap(b), "latex").decode().strip()


GLYPH = {"α": r"\alpha ", "β": r"\beta ", "μ": r"\mu ", "σ": r"\sigma ", "ᾱ": r"\bar{\alpha}", "ŷ": r"\hat{y}", "−": "-"}


def esc(s):
    """Plain text of a note -> LaTeX; small formulas such as √(1−ᾱ_t) are typeset as mathematics."""
    keep = []
    def root(m):
        keep.append(r"$\sqrt{" + "".join(GLYPH.get(x, x) for x in (m.group(1) or m.group(2))) + "}$"); return f"\x01{len(keep) - 1}\x02"
    s = re.sub(r"√(?:\(([^()]*)\)|([^\s，。；、(]_?[a-z]?))", root, s)
    return re.sub("\x01(\\d+)\x02", lambda m: keep[int(m.group(1))], esc_text(s))


def esc_text(s):
    s = re.sub(r"([\\{}$&#%_^~])", lambda m: {"\\": r"\textbackslash{}", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"}.get(m.group(1), "\\" + m.group(1)), s)
    s = re.sub(r"([\w./:\-\\]{18,})", lambda m: r"\seqsplit{" + m.group(1) + "}" if "\\" not in m.group(1).replace(r"\_", "") else m.group(1), s)
    s = re.sub(r"\\_([a-z])(?![a-zA-Z.])", r"$_{\1}$", s)
    return re.sub(r"√", r"$\\surd$", re.sub(r"([a-zA-Zαβ])\u0304", r"$\\bar{\1}$", s)).replace("ᾱ", r"$\bar{\alpha}$").replace("β", r"$\beta$").replace("μ", r"$\mu$").replace("σ", r"$\sigma$").replace("ŷ", r"$\hat{y}$").replace("−", "$-$")


def pdf_proof(pj, prof, lang, path):
    out = path.parent; out.mkdir(parents=True, exist_ok=True); raw = lambda s: {"t": "RawInline", "c": ["latex", s]}; rows = []
    def piece(op, inl):
        body = tex(inl)
        math = all(x["t"] in ("Math", "Space") for x in inl)
        if op == "-": return raw((r"\pdelm{%s}" if any(x["t"] in ("Math", "Code") for x in inl) else r"\pdel{%s}") % body) if not math else raw(r"\pdelm{%s}\allowbreak{}" % body)
        return raw((r"\newline{}" if math and len(body) > 60 else r"\allowbreak{}" if math else "") + r"\padd{%s}" % body)

    def mark(c, i, a, b):
        q = c["category"] == "query"; d = diff(a, b); rows.append((i, c, d))
        note = raw((r"\pnotef" if ".caption." in c["eid"] else r"\pnote") + r"{%d}{%s}{%s}{%s}" % (i, "query" if q else "fix", esc(c["reason"]), esc(c["evidence"])))
        body = []; put = False
        for op, x in d:
            if op != "=" and not put: body.append(note); put = True
            if op == "=": body += x
            else: body += [y for x2 in split_plain(x) for y in [piece(op, x2)]]
        return body if put else [note, *body]

    chs, cs, blocks, prof, num, els = build(pj, prof, lang, "latex", mark, out)
    for b in blocks:                      # titles go to the running head and contents without the marks
        if b["t"] == "Header" and any(n["t"] == "RawInline" and r"\pnote" in n["c"][1] for n in P.walk(b["c"][2])):
            t = "".join(n["c"][1] for n in b["c"][2] if n["t"] == "RawInline")
            o = "".join(re.findall(r"\\pdel\{([^{}]*)\}", t)) or "—"; lvl = {1: "chapter", 2: "section", 3: "subsection", 4: "subsubsection"}[b["c"][0]]
            b.update({"t": "RawBlock", "c": ["latex", "\\%s[%s]{%s}\\label{%s}" % (lvl, o, "".join(n["c"][1] if n["t"] == "RawInline" else tex([n]) for n in b["c"][2]).replace("\\pnote", "\\protect\\pnote").replace("\\pdel", "\\protect\\pdel").replace("\\padd", "\\protect\\padd"), b["c"][1][0])]})
    pg, side = prof["page"], 78
    hdr = X.latex_header(prof, lang)
    hdr = re.sub(r"\\usepackage\[paperwidth.*?\{geometry\}", lambda _: r"\usepackage[paperwidth=%dmm,paperheight=%dmm,left=18mm,textwidth=%dmm,top=20mm,bottom=20mm,marginparwidth=%dmm,marginparsep=8mm]{geometry}" % (pg["width_mm"] + side - 12, pg["height_mm"], pg["width_mm"] - 2 * pg["margin_mm"], side - 6), hdr)
    hdr += r"""\usepackage{longtable,booktabs}\usepackage{lua-ul}\usepackage{seqsplit}\usepackage{marginnote}\usepackage{tikz}
\definecolor{proof}{HTML}{""" + RED + r"""}
\newunderlinetype\proofstrike{\cleaders\hbox{\begingroup\color{proof}\vrule height .72ex depth -.58ex width .6pt\endgroup}}
\DeclareRobustCommand\pdel[1]{{\color{black!55}\proofstrike#1}}
\DeclareRobustCommand\pdelm[1]{\tikz[baseline=(a.base)]{\node[inner sep=0,text=black!55](a){#1};\draw[proof,line width=.7pt](a.west)--(a.east);}}
\DeclareRobustCommand\padd[1]{{\color{proof}#1}}
\DeclareRobustCommand\pnum[1]{\tikz[baseline=(a.base)]{\node[circle,fill=proof,text=white,inner sep=.9pt,minimum size=3.6mm,font=\sffamily\bfseries\scriptsize](a){#1};}}
\DeclareRobustCommand\pnote[4]{\leavevmode{\normalcolor\pnum{#1}}\label{proof#1}\marginpar{\normalcolor\raggedright\small\setlength\parskip{1pt}\pnum{#1}\ {\color{proof}\sffamily\bfseries\csname plab#2\endcsname}\ #3\par{\footnotesize\color{black!60}依据：#4\par}\vspace{5pt}}}
\DeclareRobustCommand\pnotef[4]{\leavevmode{\normalcolor\pnum{#1}}\label{proof#1}\marginnote{\normalcolor\raggedright\small\setlength\parskip{1pt}\pnum{#1}\ {\color{proof}\sffamily\bfseries\csname plab#2\endcsname}\ #3\par{\footnotesize\color{black!60}依据：#4\par}\vspace{5pt}}}
\newcommand\plabfix{更正}\newcommand\plabquery{请确认}
"""
    lab = lambda c: {"pending": "待审", "accepted": "已接受", "deferred": "暂缓"}[c["status"]]
    human = sum(c["status"] == "accepted" for c in cs)
    lines = []
    for i, c, d in rows:
        z = [("", x) if op == "=" else (op, x) for op, x in d]
        first = next((k for k, (op, _) in enumerate(z) if op), None)
        def clip(x, tail=False):
            s = atoms(x); return tex(s[-7:] if tail else s[:6])
        frag = "（仅提问，未改动）" if first is None else "".join([clip(z[first - 1][1], True) if first else "", *[(r"\pdelm{%s}" if any(y["t"] in ("Math", "Code") for y in x) else r"\pdel{%s}") % tex(x[:26]) + (r"\pdel{…}" if len(x) > 26 else "") if op == "-" else r"\padd{%s}" % (tex(x[:34]) + ("…" if len(x) > 34 else "")) for op, x in z[first:first + 2] if op], *[tex(atoms(z[k][1])[:5]) for k in range(first + 1, min(first + 3, len(z))) if not z[k][0]][:1]])
        kind, n = num.get(els[c["eid"]][1].section, ("", "")) ; 
        lines.append(r"\pnum{%d} & %s & \leavevmode %s & \pageref{proof%d}\\[3pt]" % (i, esc(n), frag, i))
    front = (r"\begingroup\thispagestyle{empty}\newgeometry{left=20mm,right=20mm,top=20mm,bottom=16mm}" "\n" r"{\sffamily\bfseries\LARGE 红字校样\par}\vspace{2mm}{\large %s\par}\vspace{4mm}" % esc((pj.config.get("titles") or {}).get(lang, pj.config["title"]))
             + "\n" r"\noindent 共 %d 处：更正 %d 处，请作者确认 %d 处。经人审定 %d 处。\hspace{1em}\pdel{删除}\hspace{1em}\padd{增补}\hspace{1em}\pnum{1} 对应页边说明\par\vspace{1mm}{\small 更正由 Claude 提出，不是专家审定意见。本校样只收录有改动的页，页码与全稿一致。\par}\vspace{3mm}" % (len(cs), sum(c["category"] != "query" for c in cs), sum(c["category"] == "query" for c in cs), human)
             + "\n" r"{\small\setlength\LTleft{0pt}\begin{longtable}{@{}p{7mm}p{13mm}p{176mm}r@{}}\toprule & 小节 & 改动 & 页\\\midrule\endhead " + "\n".join(lines) + "\n" r"\bottomrule\end{longtable}}\restoregeometry\clearpage\endgroup")
    ast = P.wrap([{"t": "RawBlock", "c": ["latex", front]}, *blocks], chs[0].ast)
    h = out / "_h.tex"; h.write_text(hdr); t = out / "_proof.tex"
    bibs = sum((["--bibliography", str((pj.root / b).resolve())] for b in pj.config.get("bibliography", [])), [])
    P.run(["-f", "json", "-t", "latex", "-s", "--top-level-division=chapter", "--number-sections", "-V", f"documentclass={prof['latex']['class']}", "-V", f"classoption={prof['latex']['options']}", "-V", "colorlinks=true", "-V", "linkcolor=black", "-V", "urlcolor=black", "-H", h.resolve(), "-o", t.resolve(), "--citeproc", *bibs], json.dumps(ast), cwd=out); h.unlink()
    r = X.compile_pdf(t, [], num, lang)
    if not r.get("pages"): return r
    from pypdf import PdfReader, PdfWriter
    full = t.with_suffix(".pdf"); rd = PdfReader(str(full)); w = PdfWriter(); dest = rd.named_destinations
    fronts = 0
    keep = set()
    for i, _, _ in rows:
        k = next((d for n, d in dest.items() if n == f"proof{i}"), None)
        if k is not None: keep.add(rd.get_destination_page_number(k))
    import pdfplumber
    with pdfplumber.open(str(full)) as pdf:
        red = tuple(round(int(RED[j:j + 2], 16) / 255, 2) for j in (0, 2, 4))
        for n, p in enumerate(pdf.pages):
            if any(ch.get("non_stroking_color") and len(ch["non_stroking_color"]) == 3 and all(abs(a - b) < .02 for a, b in zip(ch["non_stroking_color"], red)) for ch in p.chars): keep.add(n)
    for n in sorted(keep | {0}): w.add_page(rd.pages[n])
    w.write(str(path)); t.unlink(); full.unlink()
    return {"path": path.name, "changes": len(cs), "pages": len(w.pages), "pages_of_full_text": len(rd.pages), "missing_glyphs": r["missing_glyphs"], "undefined_references": r["undefined_references"], "ok": not r["missing_glyphs"] and not r["undefined_references"]}


def split_plain(inl):
    """Runs of plain text apart from formulas and code, so each can be struck through properly."""
    out = []
    for x in inl:
        k = x["t"] in ("Str", "Space")
        if out and out[-1][0] == k and k: out[-1][1].append(x)
        else: out.append((k, [x]))
    return [x for _, x in out]
