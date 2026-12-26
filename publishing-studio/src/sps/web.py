"""Browser edition of the checker: no pandoc, no subprocess, no network.

`load` reads a manuscript with small parsers that keep the position of every passage in the source,
`check` runs the same audits as the desktop pipeline plus a few proofreading rules, and `annotate_docx`
returns the author's own Word file with comments added."""
from __future__ import annotations
import contextlib, io, json, re, zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from . import mathaudit as M, codeaudit as K, claims as C, review as R, terms as T, japanese as J
from .ingest import Chapter, Element, notebook_to_md

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
O = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


# ---------------------------------------------------------------- blocks: (kind, text, start, end, extra)
def md_blocks(s):
    out, pos, buf, b0 = [], 0, [], 0
    lines = s.splitlines(keepends=True); i = 0
    def flush(end):
        nonlocal buf
        t = "".join(buf)
        if t.strip(): out.append(("para", t, b0, end, {}))
        buf = []
    while i < len(lines):
        l = lines[i]; st = l.strip()
        m = re.match(r"\s*(`{3,}|~{3,})(.*)", l)
        if m:
            flush(pos); j, n = i + 1, len(l)
            while j < len(lines) and not (lines[j].strip().startswith(m.group(1)) and not lines[j].strip().strip("`~")): n += len(lines[j]); j += 1
            body = "".join(lines[i + 1:j]); n += len(lines[j]) if j < len(lines) else 0
            out.append(("code", body.rstrip("\n"), pos, pos + n, {"info": m.group(2)})); pos += n; i = j + 1; continue
        h = re.match(r"(#{1,6})\s+(.*?)\s*#*\s*$", l)
        if h:
            flush(pos); out.append(("heading", h.group(2), pos, pos + len(l), {"level": len(h.group(1))}))
        elif st.startswith("$$") and not re.search(r"\$\$.+\$\$", st) and "$$" not in "".join(buf).replace("$$", "", 2 * ("".join(buf).count("$$") // 2)):
            if not buf: b0 = pos
            j, n = i + 1, len(l); t = l                       # display formula over several lines stays together
            while j < len(lines): t += lines[j]; n += len(lines[j]); j += 1; 
            k = t.find("$$", t.find("$$") + 2); k = len(t) if k < 0 else (t.find("\n", k) + 1 or len(t))
            buf.append(t[:k]); n = k; pos += n; i += t[:k].count("\n") or 1; continue
        elif st.startswith("|") or re.match(r"!\[", st) or re.match(r"\s*(?:[-*+]|\d+[.)、])\s+\S", l) or re.match(r":(?:label|eqlabel|width):", st):
            if re.match(r":(?:label|eqlabel|width):", st) and (buf or out):
                if buf: buf.append(l); flush(pos + len(l))
                k = out[-1]; out[-1] = (k[0], k[1], k[2], pos + len(l), k[4] | ({"label": re.search(r"`([^`]+)`", st).group(1)} if "width" not in st and "`" in st else {}))
            else:
                flush(pos); b0 = pos
                if st.startswith("|"):
                    j, n = i, 0
                    while j < len(lines) and lines[j].strip().startswith("|"): n += len(lines[j]); j += 1
                    out.append(("table", "".join(lines[i:j]), pos, pos + n, {})); pos += n; i = j; continue
                if st.startswith("!["):
                    m = re.match(r"!\[((?:[^\[\]]|\[[^\]]*\])*)\]\(([^)]*)\)(?:\{#([^\s}]+))?", st)
                    if m: out.append(("figure", m.group(1), pos, pos + len(l), {"src": m.group(2)[:200], "label": m.group(3) or ""})); pos += len(l); i += 1; continue
                buf = [l]
        elif not st: flush(pos)
        else:
            if not buf: b0 = pos
            buf.append(l)
        pos += len(l); i += 1
    flush(pos); return out


ENV = r"\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?|figure\*?|table\*?|verbatim|lstlisting|minted|Verbatim|Shaded|Highlighting|thebibliography|CSLReferences)\}(?:\[[^\]]*\])?"


def tex_blocks(s):
    a = s.find(r"\begin{document}"); base = a + 16 if a >= 0 else 0
    z = s.find(r"\end{document}"); z = z if z > 0 else len(s); out = []
    def text(lo, hi):
        for m in re.finditer(r"(?:(?!\n[ \t]*\n).)+", s[lo:hi], re.S):
            t, st = m.group(0), lo + m.start()
            t = re.sub(r"\\(?:hypertarget|phantomsection|protect)(?:\{[^}]*\})?|\\texorpdfstring", lambda q: " " * len(q.group(0)), t)      # same length: positions stay valid
            for h in re.finditer(r"\\(chapter|section|subsection|subsubsection|paragraph)\*?(?:\[[^\]]*\])?\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}(?:\s*\\label\{([^}]*)\})?|((?:(?!\\(?:chapter|section|subsection|subsubsection|paragraph)\*?[\[{]|\\item\b).|(?<!.)\\item\b)+)|(\\item\b(?:(?!\\item\b).)*)", t, re.S):
                if h.group(1): out.append(("heading", h.group(2), st + h.start(), st + h.end(), {"level": {"chapter": 1, "section": 1, "subsection": 2, "subsubsection": 3, "paragraph": 4}[h.group(1)], "label": h.group(3) or "", "cmd": h.group(1)}))
                elif h.group(0).strip(): out.append(("para", h.group(0), st + h.start(), st + h.end(), {}))
    pos = base
    for m in re.finditer(ENV, s[:z]):
        if m.start() < pos: continue
        e = s.find("\\end{" + m.group(1) + "}", m.end()); e = z if e < 0 else e
        text(pos, m.start()); body, end = s[m.end():e], min(z, e + len(m.group(1)) + 6); n = m.group(1).rstrip("*")
        lab = re.search(r"\\label\{([^}]*)\}", body); x = {"label": lab.group(1) if lab else ""}
        if n in ("thebibliography", "CSLReferences"): pass
        elif n in ("verbatim", "lstlisting", "minted", "Verbatim", "Shaded", "Highlighting"): out.append(("code", body.strip("\n"), m.start(), end, {"info": "python" if "ython" in m.group(0) + body[:12] else ""}))
        elif n in ("figure", "table"):
            c = re.search(r"\\caption\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", body); g = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", body)
            out.append((n, c.group(1) if c else "", m.start(), end, x | {"src": g.group(1) if g else "", "caption": c.group(1) if c else ""}))
        else:
            b = re.sub(r"\\label\{[^}]*\}", "", body).strip()
            out.append(("equation", (r"\begin{aligned}" + b + r"\end{aligned}") if n in ("align", "eqnarray", "gather") else b, m.start(), end, x))
        pos = end
    text(pos, z)
    if any(b[4].get("cmd") == "chapter" for b in out): out = [(b[0], b[1], b[2], b[3], b[4] | {"level": b[4]["level"] + (b[4].get("cmd") != "chapter")}) if b[0] == "heading" else b for b in out]
    return out


def clean_pdf(s):
    """Drop contents lines with dot leaders, bare page numbers and running heads, then join broken lines."""
    lines = [l.strip() for l in s.replace("\f", "\n\n").split("\n")]; n = Counter(re.sub(r"\d+", "#", l) for l in lines if 3 < len(l) < 60)
    out = []
    for l in lines:
        if l.startswith(("$$", "⟦")): out.append(l); continue
        if re.search(r"(?:[.·…]\s?){5,}", l) or re.fullmatch(r"[-–\s]*\d{1,4}[-–\s]*", l) or n[re.sub(r"\d+", "#", l)] >= 4 and not re.search(r"[。！？]$", l): continue
        if out and out[-1] and l and not re.search(r"[。！？!?：:；;.]$", out[-1]) and re.search(r"[\u3040-\u9fff，、\w]$", out[-1]) and len(out[-1]) > 18 and not re.match(r"\d+(?:\.\d+)+\s|第.{1,4}[章节]", l):
            out[-1] += ("" if re.search(r"[\u3040-\u9fff，、（）]$", out[-1]) or re.match(r"[\u3040-\u9fff]", l) else " ") + l
        elif out and out[-1] and l: out += ["", l]
        else: out.append(l)
    return "\n".join(out)


def txt_blocks(s, pdf=False):
    out = []
    for m in re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*" if pdf else r"[^\n]+", s):
        t = m.group(0); l = t.strip()
        if not l: continue
        if pdf and re.fullmatch(r"\$\$[^$]+\$\$", l): out.append(("equation", l[2:-2].strip(), m.start(), m.end(), {})); continue
        if pdf and l.startswith("⟦pic:"): out.append(("para", l, m.start(), m.end(), {})); continue
        h = re.match(r"(第[一二三四五六七八九十百\d]+[章节])[\s　]*(\S.{0,40})?$", l) or re.match(r"(\d{1,2}(?:\.\d{1,2}){0,3})[.、]?[\s　]+(?=[^\d\s])(\S.{0,45})$", l)
        if h and not re.search(r"[。；;，,.？?：:]$", l) and not (h.group(1).isdigit() and int(h.group(1)) > 40):
            out.append(("heading", l, m.start(), m.end(), {"level": 1 if "章" in h.group(1) else min(4, h.group(1).count(".") + 1)}))
        elif pdf and len(l) < 130 and re.search(r"[=_{}\[\]]|\w\(|^\W*(?:for|def|import|from|return|if|class|print)\b", l) and not re.search(r"[\u3040-\u9fff]|\. [A-Z]", l): out.append(("code", l, m.start(), m.end(), {"info": ""}))
        else: out.append(("para", t, m.start(), m.end(), {}))
    return out


# ---------------------------------------------------------------- Word
def omml(n):
    """Office Math -> LaTeX for the constructs textbooks use; unknown elements fall back to their text."""
    t = n.tag.replace(O, ""); kids = lambda x: "".join(omml(k) for k in x) if x is not None else ""; g = lambda k: kids(n.find(O + k))
    val = lambda pr, k, d="": (lambda e: e.get(O + "val", d) if e is not None else d)(n.find(f"{O}{pr}/{O}{k}"))
    if t == "r":
        s = "".join(x.text or "" for x in n.iter(O + "t")); st = n.find(f"{O}rPr/{O}sty"); bold = st is not None and st.get(O + "val") in ("b", "bi")
        s = "".join(MAP.get(c, c) for c in s)
        scr = n.find(f"{O}rPr/{O}scr"); scr = scr.get(O + "val") if scr is not None else ""
        if scr in ("script", "double-struck") and re.fullmatch(r"[A-Z]", s.strip()): return (r"\mathcal{%s}" if scr == "script" else r"\mathbb{%s}") % s.strip()
        if re.fullmatch(r"(?:log|exp|sin|cos|tanh|max|min|ln|lim)", s.strip()): return "\\" + s.strip() + " "
        if re.fullmatch(r"argmax|argmin", s.strip()): return r"\operatorname*{%s}" % s.strip()
        if re.fullmatch(r"[A-Za-z]{2,}", s.strip()) and st is not None and st.get(O + "val") == "p": return r"\mathrm{%s}" % s.strip()
        return r"\mathbf{%s}" % s if bold and re.fullmatch(r"[A-Za-z]", s) else s
    if t == "f": return r"\frac{%s}{%s}" % (g("num"), g("den"))
    if t == "rad": return (r"\sqrt[%s]{%s}" % (g("deg"), g("e"))) if g("deg") else r"\sqrt{%s}" % g("e")
    if t == "sSup": return "{%s}^{%s}" % (g("e"), g("sup"))
    if t == "sSub": return "%s_{%s}" % (g("e"), g("sub"))
    if t == "sSubSup": return "%s_{%s}^{%s}" % (g("e"), g("sub"), g("sup"))
    if t == "nary":
        c = {"∑": r"\sum", "∏": r"\prod", "∫": r"\int", "": r"\int"}.get(val("naryPr", "chr"), r"\int"); a, b = g("sub"), g("sup")
        return c + (f"_{{{a}}}" if a else "") + (f"^{{{b}}}" if b else "") + " " + g("e")
    if t == "d":
        o, c, sep = val("dPr", "begChr", "("), val("dPr", "endChr", ")"), val("dPr", "sepChr", "|")
        return {"{": r"\{"}.get(o, o) + sep.join(kids(e) for e in n.findall(O + "e")) + {"}": r"\}"}.get(c, c)
    if t in ("acc", "bar"):
        c = val("accPr", "chr", "\u0302") if t == "acc" else "\u0304"
        return {"\u0302": r"\hat", "^": r"\hat", "\u0303": r"\tilde", "~": r"\tilde", "\u0304": r"\bar", "¯": r"\bar", "‾": r"\bar"}.get(c, r"\hat") + "{%s}" % g("e")
    if t == "func": return g("fName") + " " + g("e")
    if t in ("limLow",): return "%s_{%s}" % (g("e"), g("lim"))
    if t == "eqArr": return r"\begin{aligned}" + r"\\".join(kids(e) for e in n.findall(O + "e")) + r"\end{aligned}"
    if t == "m": return r"\begin{aligned}" + r"\\".join("&".join(kids(e) for e in r.findall(O + "e")) for r in n.findall(O + "mr")) + r"\end{aligned}"
    if t.endswith("Pr"): return ""
    return kids(n)


GREEK = dict(zip("αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ", "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Phi Psi Omega".split()))
MAP = {k: "\\" + v + " " for k, v in GREEK.items()} | {"−": "-", "·": r"\cdot ", "×": r"\times ", "≈": r"\approx ", "≥": r"\geq ", "≤": r"\leq ", "∈": r"\in ", "∣": "|", "⊙": r"\odot ", "ℝ": r"\mathbb{R}", "𝒩": r"\mathcal{N}", "∂": r"\partial ", "ϵ": r"\epsilon ", "∑": r"\sum ", "∏": r"\prod ", "′": "'", "𝔼": r"\mathbb{E}", "∞": r"\infty "}


def docx_blocks(raw):
    """Paragraph index is kept in extra["p"], so that comments can be put back on the right paragraph."""
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        body = ET.fromstring(z.read("word/document.xml")).find(W + "body"); names = {}
        if "word/styles.xml" in z.namelist():
            for s in ET.fromstring(z.read("word/styles.xml")).iter(W + "style"):
                n, ol = s.find(W + "name"), s.find(f"{W}pPr/{W}outlineLvl"); names[s.get(W + "styleId")] = ((n.get(W + "val") if n is not None else "").lower(), int(ol.get(W + "val")) + 1 if ol is not None else 0)
    out, text, tables = [], "", {id(p) for t in body.iter(W + "tbl") for p in t.iter(W + "p")}
    for i, p in enumerate(body.iter(W + "p")):
        s, code = "", False
        def rec(n):
            nonlocal s
            if n.tag in (W + "del", W + "moveFrom"): return
            if n.tag == O + "oMathPara": s += "$$" + "".join(omml(k) for k in n.iter(O + "oMath")) + "$$"; return
            if n.tag == O + "oMath": s += "$" + omml(n).strip() + "$"; return
            if n.tag == W + "t": s += n.text or ""
            elif n.tag in (W + "br", W + "tab"): s += "\n" if n.tag == W + "br" else " "
            for k in n: rec(k)
        for k in p:
            if k.tag != W + "pPr": rec(k)
        st = p.find(f"{W}pPr/{W}pStyle"); name, lvl = names.get(st.get(W + "val"), ("", 0)) if st is not None else ("", 0)
        m = re.match(r"(?:heading|标题|見出し)\s*(\d)", name); kind, x = "para", {"p": i}
        if name.startswith("toc") or not s.strip():
            continue
        if m or lvl and lvl < 7: kind, x["level"] = "heading", int(m.group(1)) if m else lvl
        elif "code" in name: kind = "code"
        elif "caption" in name: kind = "caption"
        start = len(text); text += s + "\n\n"; x["intable"] = id(p) in tables
        out.append((kind, s, start, start + len(s), x))
    # captions after an image paragraph become figures without needing the image itself
    return text, [("para" if b[0] == "caption" else b[0], *b[1:]) for b in out]


# ---------------------------------------------------------------- blocks -> chapters
XREF = [(r":numref:`([^`]+)`", "x"), (r":eqref:`([^`]+)`", "x"), (r"~?\\(?:eq|auto|c|C|page)?ref\{([^}]*)\}", "x"), (r"\[[^\]]*\]\(#([^)]+)\)", "x")]


def inline(t, tex):
    refs = [m.group(1).strip() for p, _ in XREF for m in re.finditer(p, t)]
    cites = [k.strip() for m in re.finditer(r":cite[tp]?:`([^`]+)`|\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}|\[@([^\]]+)\]", t) for k in re.split(r"[,;]", next(g for g in m.groups() if g)) if k.strip()]
    if tex:
        t = re.sub(r"(?<!\\)%[^\n]*", "", t); t = re.sub(r"\\\((.+?)\\\)", r"$\1$", t, flags=re.S); t = re.sub(r"\\\[(.+?)\\\]", r"$$\1$$", t, flags=re.S)
        parts = re.split(r"(\$\$.+?\$\$|\$[^$]+\$)", t, flags=re.S)
        for i in range(0, len(parts), 2):
            q = re.sub(r"~?\\(?:eq|auto|c|C|page)?ref\{[^}]*\}|~?\\cite[a-z]*\*?(?:\[[^\]]*\])*\{[^}]*\}", " ▢", parts[i])
            q = re.sub(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?|\\(?:item|label\{[^}]*\}|noindent|centering|maketitle|tableofcontents|newpage|clearpage)\b\*?", " ", q)
            for _ in range(3): q = re.sub(r"\\(?:text(?:bf|it|tt|rm|sf)|emph|underline|footnote|url|href\{[^}]*\})\{([^{}]*)\}", r"\1", q)
            parts[i] = re.sub(r"\\([%&_#$])", r"\1", re.sub(r"``|''", '"', q))
        t = "".join(parts)
    else:
        safe = []                                                     # formulas and code are never touched
        t = re.sub(r":(?:numref|eqref):`[^`]*`", "▢", t); t = re.sub(r":cite[tp]?:`[^`]*`", "", t); t = re.sub(r"(?m)^:\w+:.*$", "", t)
        t = re.sub(r"\$\$.*?\$\$|\$[^$\n]+(?:\n[^$\n]+)?\$|`[^`\n]+`", lambda m: (safe.append(m.group(0)), f"\x02{len(safe) - 1}\x03")[1], t, flags=re.S)
        t = re.sub(r":cite[tp]?:`[^`]*`|\[@[^\]]+\]", "", t)
        t = re.sub(r"(?m)^:\w+:.*$", "", t); t = re.sub(r"(?<!!)\[([^\]]*)\]\([^)]*\)", r"\1", t); t = re.sub(r"!\[[^\]]*\]\([^)]*\)|</?[a-zA-Z][^>\n]*>", " ", t); t = re.sub(r"\*\*|(?<!\w)\*(?=\S)|(?<=\S)\*(?!\w)", "", t)
        t = re.sub(r"^\s*(?:[-*+>]|\d+[.)])\s+", "", t); t = re.sub("\x02(\\d+)\x03", lambda m: safe[int(m.group(1))], t)
    t = re.sub(r"(?<=[\u3040-\u9fff，。；：、）])[ \t]*\n[ \t]*(?=[\u3040-\u9fff（])", "", t)
    return re.sub(r"[ \t]*\n[ \t]*", " ", t).strip(), refs, cites


def build(blocks, tex, notebook=False):
    chs, els, nodes, cnt = [], [], [], Counter()
    title = lambda: chs.append(Chapter(f"c{len(chs) + 1:02d}", [], [], {}))
    top = min((b[4]["level"] for b in blocks if b[0] == "heading"), default=1); sec = ""
    if sum(b[0] == "heading" and b[4]["level"] == top for b in blocks) > 60: top = 0          # flat headings: keep one chapter
    title()
    for kind, t, a, b, x in blocks:
        if kind == "heading" and x["level"] == top and any(e.kind != "heading" for e in chs[-1].elements): title(); sec = ""
        ch = chs[-1]
        def add(k, text, md="", parent="", **kw):
            cnt[k] += 1; e = Element(f"{ch.cid}.{k}.{cnt[k]:04d}", k, len(ch.elements), ch.cid, [len(ch.elements)], text, md, kw.pop("label", ""), kw.pop("level", 0), sec, parent, kw.pop("attrs", {}) | {"a": a, "b": b, **({"p": x["p"]} if "p" in x else {})}, kw.pop("tr", False))
            ch.elements.append(e); ch.ast.append(kw.get("node", [])); return e
        if kind == "code":
            py = "python" in x.get("info", "") or notebook; add("code", t, attrs={"classes": ["python", "input"] if py else [], "lang": "python" if py else "", "py": py})
        elif kind == "equation": add("equation", t, label=x.get("label", ""))
        elif kind in ("figure", "table"): add(kind, t if kind == "figure" else "", label=x.get("label", ""), attrs={"caption": inline(x.get("caption", t if kind == "figure" else ""), tex)[0], "src": x.get("src", ""), "raw": t if kind == "table" else ""})
        else:
            s, rf, ci = inline(t, tex)
            if not s: continue
            node = [{"t": "Link", "c": [["", ["xref"], []], [], ["#" + r, ""]]} for r in rf] + [{"t": "Cite", "c": [[{"citationId": c} for c in ci], []]}] * bool(ci)
            lab = x.get("label", "") or (re.search(r"\\label\{([^}]*)\}", t) or [None, ""])[1] or (re.search(r"\{#([^\s}]+)[^}]*\}\s*$", t) or [None, ""])[1]
            if kind == "heading" and tex: s = re.sub(r"^\s*\{([^{}]*)\}\s*\{.*\}\s*$", r"\1", s); s = re.sub(r"\\[a-zA-Z]+\s*|[{}]", "", s) if "$" not in s else s
            if kind == "heading": s = re.sub(r"\s*\{#[^}]*\}\s*$", "", s)
            e = add("heading" if kind == "heading" else "para", s, s, level=x.get("level", 0), label=lab if kind == "heading" else "", node=node, tr=bool(re.search(r"[^\W_]", re.sub(r"\$[^$]*\$|`[^`]*`", "", s))))
            if kind == "heading": sec = e.eid; e.section = sec
            for m in re.finditer(r"\$\$(.+?)\$\$", s, re.S): add("equation", m.group(1).strip(), parent=e.eid, label=lab if kind != "heading" else "")
    return [c for c in chs if c.elements]


def load(name, raw):
    ext = Path(name).suffix.lower(); tex = nb = False
    if ext == ".docx": src, bl = docx_blocks(raw)
    else:
        src = raw.decode("utf-8-sig", errors="strict") if _utf8(raw) else raw.decode("gb18030", errors="replace")
        src = src.replace("\r\n", "\n")
        if ext == ".ipynb": src = notebook_to_md(src.encode(), Path("/tmp/sps-media"))[0]; bl, nb = md_blocks(src), True
        elif ext == ".tex": bl, tex = tex_blocks(src), True
        elif ext == ".pdftext": src = clean_pdf(src); bl = txt_blocks(src, True)
        elif ext == ".txt" and not re.search(r"(?m)^#{1,4} \S|\$\$", src): bl = txt_blocks(src)
        else: bl = md_blocks(src)
    return src, build(bl, tex, nb)


def _utf8(b):
    try: b.decode("utf-8"); return True
    except UnicodeDecodeError: return False


# ---------------------------------------------------------------- proofreading rules of the browser edition
TYPO = {"阀值": "阈值", "拟和": "拟合", "收剑": "收敛", "以经": "已经", "既使": "即使", "按装": "安装", "帐号": "账号", "帐户": "账户", "反向传到": "反向传播", "前向传到": "前向传播", "梯度下将": "梯度下降", "回规": "回归", "概律": "概率", "矩陈": "矩阵", "侯选": "候选", "渡过难关": "渡过难关", "遗传取样器": "祖先采样器", "遗传采样器": "祖先采样器", "过似合": "过拟合", "过拟和": "过拟合", "做为一": "作为一", "象素": "像素", "图象": "图像", "精减": "精简", "重迭": "重叠", "迭加": "叠加", "松驰": "松弛", "幅射": "辐射", "座标": "坐标", "函数据": "函数据", "登陆系统": "登录系统", "登陆账号": "登录账号", "必需要": "必须要", "部份": "部分", "身分验证": "身份验证"}
TYPO = {k: v for k, v in TYPO.items() if k != v}
DOUBLE = re.compile(r"(我们|可以|这个|一个|需要|通过|如果|因此|但是|以及|的|是|在|和|与|就|把|被|为|而|也|会)(?<!现在)(?<!正在)(?<!存在)(?<!好的)\1(?!确|非|否)")
HALF = {",": "，", ";": "；", ":": "：", "?": "？", "!": "！"}


def prose_rules(ch, lang):
    out = []; add = lambda e, rule, sev, what, fix=None, m="mechanical": out.append(R.F("production", rule, sev, e.eid, what, "", m, key=what + rule) | {"what": what, "fix": fix})
    for e in ch.elements:
        if not e.translatable: continue
        s = re.sub(r"\$\$.*?\$\$|\$[^$]*\$|`[^`]*`|https?://\S+", "▢", e.md, flags=re.S)
        if lang == "zh":
            for k, v in TYPO.items():
                if k in s: add(e, "typo", "medium", f"{k} → {v}", [[k, v]])
            for m in DOUBLE.finditer(s): add(e, "doubled-word", "medium", s[max(0, m.start() - 5):m.end() + 5], [[m.group(0), m.group(1)]])
        for m in re.finditer(r"\b(the|a|an|of|to|is|in|and|that|for|with) \1\b", s, re.I): add(e, "doubled-word", "medium", m.group(0), [[m.group(0), m.group(1)]])
        if lang in ("zh", "ja"):
            hits = re.findall(r"[\u4e00-\u9fff\u3040-\u30ff▢]?[\u4e00-\u9fff\u3040-\u30ff][,;:?!](?![/\d])", s)
            if hits: add(e, "halfwidth-punctuation", "low", "　".join(hits[:4]), [[h[-2:], h[-2] + HALF[h[-1]]] for h in dict.fromkeys(hits)])
            m = re.search(r"。{2,}|，{2,}|、{2,}|，。|。，", s)
            if m and m.group(0) not in ("。。。", "。。。。。。"): add(e, "double-punctuation", "low", s[max(0, m.start() - 6):m.end() + 4], [[m.group(0), m.group(0)[0] if len(set(m.group(0))) == 1 else "。"]])
        s = re.sub(r"(?:^|(?<=[\s。；，、：]))[\da-zA-Z一二三四五六七八九十]{1,2}[）)]", "", s)      # list labels such as 1）
        for a, b in (("（", "）"), ("“", "”"), ("「", "」"), ("『", "』"), ("《", "》")):
            if s.count(a) != s.count(b) and not (a in "（" and s.count("(") + s.count(")")): add(e, "unbalanced-brackets", "medium", f"{a} ×{s.count(a)}　{b} ×{s.count(b)}")
    return out


def numbering(chs):
    """Printed numbers: figures, tables and headings that are cited but absent, repeated or skipped."""
    out, cap, use, first = [], defaultdict(dict), [], {}
    K0 = {"图": "图", "表": "表", "図": "図", "Figure": "Figure", "Table": "Table"}
    for c in chs:
        prev = None
        for e in c.elements:
            if e.kind not in ("para", "heading"): continue
            m = re.match(r"\s*(图|表|図|Figure|Table)\s*(\d+(?:[-.–]\d+)*)[\s　:：.]\s*\S", e.md)
            if m and len(e.md) < 160 and not re.search(r"^(?:\S+\s*[\d.\-–]+)\s*(?:展示|显示|给出|是|中|所示|描绘|说明|列出|に|は|の|shows|is )", e.md.strip()):
                k = (K0[m.group(1)], m.group(2).replace("–", "-").replace("-", "."))
                if k in first: out.append(R.F("production", "number-repeated", "high", e.eid, "", key=str(k)) | {"what": f"{k[0]}{k[1]}", "other": first[k]})
                else: first[k] = e.eid
            else:
                for m in re.finditer(r"(图|表|図|Figure|Table|Fig\.)\s*(\d+(?:[-.–]\d+)+)", e.md): use.append((K0.get(m.group(1), "Figure"), m.group(2).replace("–", "-").replace("-", "."), e.eid))
            h = re.match(r"\s*(\d+(?:\.\d+)+)[\s　]", e.md) if e.kind == "heading" else None
            if h:
                n = [int(x) for x in h.group(1).split(".")]
                if prev and len(prev) == len(n) and prev[:-1] == n[:-1] and n[-1] != prev[-1] + 1: out.append(R.F("production", "section-number", "medium", e.eid, "", key=h.group(1)) | {"what": f"{'.'.join(map(str, prev))} → {h.group(1)}"})
                prev = n
    kinds = Counter(k for k, _ in first)
    for k, n, eid in dict.fromkeys(use):
        if kinds[k] >= 2 and (k, n) not in first: out.append(R.F("production", "number-missing", "high", eid, "", key=k + n) | {"what": f"{k}{n}"})
    return out


# ---------------------------------------------------------------- suggested formula corrections, re-checked before they are offered
def braces(s, i):
    d, j = 0, i
    while j < len(s): d += (s[j] == "{") - (s[j] == "}"); j += 1; 
    return j


def group_end(s, i):
    d = 0
    for j in range(i, len(s)):
        d += (s[j] == "{") - (s[j] == "}")
        if d == 0: return j + 1
    return len(s)


def math_fix(f, tex, eqs):
    if f["rule"] == "gaussian-chain":
        for m in reversed(list(re.finditer(r"\\sqrt\s*\{", tex))):
            j = group_end(tex, m.end() - 1); tail = tex[j:j + 24]
            if not re.match(r"\s*(?:\\mathbf\{\s*I\s*\}|\\boldsymbol\{\s*I\s*\}|\\mathbf\s*I|I\b)", tail): continue
            inner = tex[m.end():j - 1].strip(); new = inner if inner.startswith("(") and inner.endswith(")") else f"({inner})"
            fixed = tex[:m.start()] + new + tex[j:]
            again = M.pack_gaussian_chain([q | {"tex": fixed if q["tex"] == tex else q["tex"]} for q in eqs])
            if again and M.run_script_text(again[0]["script"])[0].get("covariance") == "verified": return [[tex[m.start():j], new]]
    if f["rule"] == "free-index":
        idx = re.search(r"depends on (\w)", f["message"]); 
        for m in re.finditer(r"(\\(?:prod|sum)_\{?[a-z]\s*=\s*\d+\}?\^)(\{?)([A-Z])(\}?)", tex):
            if not idx: break
            new = m.group(1) + m.group(2) + idx.group(1) + m.group(4); fixed = tex.replace(m.group(0), new, 1)
            if not any(M.check_free_index(c) for c in M.statements(fixed)): return [[m.group(0), new]]
    if f["rule"] == "argmax-target":
        m = re.search(r"argmax\}?_\{?([a-z])\}?\s*([a-z])_\1", tex)
        if m: return [[f"{m.group(2)}_{m.group(1)}", rf"\hat{{{m.group(2)}}}_{m.group(1)}"]] if tex.count(f"{m.group(2)}_{m.group(1)}") == 1 else None
    if f["rule"] == "numeric-constant":
        m, v = re.search(r"\\approx\s*(-?\d+(?:\.\d+)?)", tex), re.search(r"value (-?[\d.]+)", f["message"])
        if m and v: d = len(m.group(1).split(".")[1]) if "." in m.group(1) else 0; return [[m.group(0), m.group(0).replace(m.group(1), f"{float(v.group(1)):.{d}f}")]]


# ---------------------------------------------------------------- run everything
def language(chs):
    s = "".join(e.md for c in chs for e in c.elements)[:60000]; k = len(re.findall(r"[\u3040-\u30ff]", s)); h = len(re.findall(r"[\u4e00-\u9fff]", s))
    return "ja" if k > 0.15 * (h + k) and k > 20 else "zh" if h > 0.05 * len(s) else "en"


def check(chs, term_list, own_terms=(), word=False, pdf=False, progress=lambda *_: None):
    lang = language(chs); terms = {}
    for t in term_list: terms[t["id"]] = {k: t.get(k) or ([] if k.endswith("_alt") else "") for k in T.FIELDS}
    lt = "ja" if lang == "ja" else "zh"
    items = [(e.chapter, e.eid, e.md) for c in chs for e in c.elements if e.translatable]
    tis = T.inconsistencies(terms, T.usage(terms, chs, lt, items), lt) if lang != "en" else []
    reg = "dearu"
    if lang == "ja":
        ends = [x for c in chs for e in c.elements for x in re.split(r"(?<=。)", e.md) if x.endswith("。")]
        reg = "desumasu" if sum(bool(J.POLITE.search(x)) for x in ends) * 2 > len(ends) else "dearu"
    prof = {"register": reg, "punctuation": "，．" if lang == "ja" and sum(e.md.count("，") for c in chs for e in c.elements) > sum(e.md.count("、") for c in chs for e in c.elements) else "、。"}
    labels = {e.label for c in chs for e in c.elements if e.label}; used = {n["c"][2][0][1:] for c in chs for nodes in c.ast for n in nodes if n["t"] == "Link"}
    out, stats, stats_dup, tex_ = [], Counter(), set(), False
    for n, ch in enumerate(chs):
        progress(n, len(chs), next((e.text for e in ch.elements if e.kind == "heading"), ""))
        m = M.audit(ch, Path("/tmp/sps-ver")); tex = {q["id"]: q["tex"] for q in m["equations"]}
        for x in m["checks"]:
            if x["rule"] != "undefined-symbol" and x["status"] in ("verified", "verified_with_assumption"): stats["verified"] += 1
        stats["formulas"] += len(m["equations"])
        cells = [{"id": e.eid, "code": e.text, "runnable": True} for e in ch.elements if e.kind == "code" and e.attrs.get("py")]; stats["code"] += len(cells)
        code = {k: {"static": v, "status": "not_executed", "detail": ""} for k, v in K.static(cells).items()}
        fig = []
        for e in ch.elements:
            if e.kind != "figure": continue
            cap = e.attrs["caption"].strip(); iss = []
            if not cap: iss.append({"rule": "missing-caption", "severity": "medium", "detail": e.attrs["src"][-60:]})
            elif re.fullmatch(r"[\w\-. ]+\.(?:png|jpe?g|svg|gif|pdf)", cap): iss.append({"rule": "placeholder-caption", "severity": "medium", "detail": cap})
            if e.label and e.label not in used: iss.append({"rule": "unreferenced", "severity": "low", "detail": e.label})
            fig.append({"eid": e.eid, "issues": iss})
        cl = [c for c in C.ledger(ch, m, code, [], [])]; stats["claims"] += len(cl)
        ctx = {"translations": {}, "profile": prof, "labels": labels if labels else used, "lang": lang, "source_ja": lang == "ja", "term_issues": [], "term_check": lambda a, b: []}
        fs = R.run(ch, {"math": m, "code": code, "citations": [], "claims": cl, "figures": fig}, ctx)
        step = {}
        for x in m["checks"]: step.setdefault((x["id"].split("#")[0], x["rule"]), []).append(x)
        text = {e.eid: e for e in ch.elements}
        for f in fs:
            if f["rule"] in SKIP or (f["rule"] == "claim-needs-source" and f["severity"] == "low") or (f["rule"] == "undefined-symbol" and lang == "en"): continue
            if f["rule"] == "nondeterministic":
                if stats["random"]: continue
                stats["random"] += 1
            if f["rule"] == "cjk-in-math" and word: continue        # Word sets such text correctly
            if f["rule"] == "near-duplicate":
                a, b = (re.sub(r"\$[^$]*\$|[\W\d_]", "", x) for x in (f["evidence"].split(" ⟷ ") + [""])[:2])
                if min(len(a), len(b)) < 22 or f["eid"] in stats_dup or a[:90] == b[:90] and tex_: continue
                stats_dup.add(f["eid"])
            f["fix"] = None; f["what"] = f["evidence"][:200] if f["reviewer"] in ("mathematical", "scientific", "pedagogical") else f["message"]
            for x in step.get((f["eid"], f["rule"]), []):
                if x["step"] in f["evidence"]: f["tex"] = tex.get(x["id"], ""); f["log"] = x["detail"][-600:]; f["fix"] = math_fix(f, f["tex"], [q for q in m["equations"]]) if f["tex"] else None; break
            if f["rule"] == "claim-needs-source": f["what"] = f["message"].split(": ", 1)[-1]
            if f["rule"] == "encoder-decoder-swapped": f["what"] = text[f["eid"]].text
            out.append(f)
        out += [f for f in prose_rules(ch, lang) if not (pdf and f["rule"] == "unbalanced-brackets")]; stats["passages"] += sum(e.translatable for e in ch.elements); stats["chars"] += sum(len(e.md) for e in ch.elements if e.kind in ("para", "heading"))
    out += numbering(chs)
    mine = {w for bad, good in own_terms for w in (*bad, good)}        # the author's own wording rules beat the built-in list
    for bad, good in own_terms:
        for w in bad:
            if w in good: continue
            rx = re.compile((r"(?<![A-Za-z])" if re.match("[A-Za-z]", w) else "") + re.escape(w) + (r"(?![A-Za-z])" if re.search("[A-Za-z]$", w) else ""))
            out += [R.F("production", "own-term", "medium", eid, "", key=w) | {"what": f"{w} → {good}", "fix": [[w, good]], "group": f"{w}→{good}"} for _, eid, md in items if rx.search(re.sub(r"\$[^$]*\$|`[^`]*`|\]\([^)]*\)", " ", md))]
    for t in tis:
        if mine & {*t["elements"], t["preferred"]}: continue
        for w, els in t["elements"].items():
            for e in els: out.append(R.F("production", "term-inconsistency", "medium" if t["counts"][t["preferred"]] else "low", e, "", key=w) | {"what": f"{w} → {t['preferred']}", "fix": [[w, t["preferred"]]], "group": f"{w}→{t['preferred']}", "counts": t["counts"]} if t["preferred"] in t["counts"] else None)
    seen, res = set(), []
    for f in out:
        if f and f["id"] not in seen: seen.add(f["id"]); res.append(f)
    order = {e.eid: (i, e.order) for i, c in enumerate(chs) for e in c.elements}
    return {"language": lang, "stats": dict(stats), "findings": sorted(res, key=lambda f: order[f["eid"]])}


SKIP = {"raw-markup", "halfwidth-punctuation", "double-punctuation", "unused-equation-label", "unexpanded-acronym", "undefined-symbol", "long-listing", "unpinned-dependency", "equation-before-text", "wordy", "no-chain", "possible-omission"}


def document(chs):
    return [{"id": e.eid, "kind": e.kind, "level": e.level, "text": e.md if e.kind in ("para", "heading") else e.text, "a": e.attrs["a"], "b": e.attrs["b"], "parent": e.parent, "label": e.label, "p": e.attrs.get("p"), **({"caption": e.attrs.get("caption", ""), "raw": e.attrs.get("raw", "")} if e.kind in ("figure", "table") else {})} for c in chs for e in c.elements]


# ---------------------------------------------------------------- comments in the author's Word file
def annotate_docx(raw, notes, author="Scientific Publishing Studio"):
    """notes: [{"p": paragraph index, "text": comment}]. Everything else in the package is copied byte for byte."""
    from xml.sax.saxutils import escape
    zi = zipfile.ZipFile(io.BytesIO(raw)); doc = zi.read("word/document.xml").decode("utf-8"); names = zi.namelist()
    old = zi.read("word/comments.xml").decode("utf-8") if "word/comments.xml" in names else None
    if old: old = re.sub(r"<w:comments\b([^>]*)/>\s*$", r"<w:comments\1></w:comments>", old.strip())
    ids = [int(x) for x in re.findall(r'<w:comment [^>]*w:id="(\d+)"', old or "")]; nid = max(ids, default=-1) + 1
    by, new = defaultdict(list), ""
    for n in notes: by[n["p"]].append(n["text"])
    # paragraph spans in document order (nested paragraphs in text boxes are counted the way ElementTree does)
    spans, stack = {}, []; k = 0
    for m in re.finditer(r"<w:p(?=[ >/])[^>]*?(/?)>|</w:p>", doc):
        if m.group(0) == "</w:p>": i, s = stack.pop(); spans[i] = (s, m.start())
        elif m.group(1): k += 1
        else: stack.append((k, m.end())); k += 1
    edits = []
    for p, ts in by.items():
        if p not in spans: continue
        s, e = spans[p]; pp = re.match(r"\s*<w:pPr(?:/>|>.*?</w:pPr>)", doc[s:e], re.S); s += pp.end() if pp else 0; a = b = ""
        for t in ts:
            a += f'<w:commentRangeStart w:id="{nid}"/>'; b += f'<w:commentRangeEnd w:id="{nid}"/><w:r><w:commentReference w:id="{nid}"/></w:r>'
            new += f'<w:comment w:id="{nid}" w:author="{escape(author)}" w:initials="SPS">' + "".join(f'<w:p><w:r><w:t xml:space="preserve">{escape(l)}</w:t></w:r></w:p>' for l in t.split("\n")) + "</w:comment>"; nid += 1
        edits += [(s, a), (e, b)]
    for i, t in sorted(edits, reverse=True): doc = doc[:i] + t + doc[i:]
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    com = old.replace("</w:comments>", new + "</w:comments>") if old else f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:comments xmlns:w="{ns}">{new}</w:comments>'
    ct, rel = zi.read("[Content_Types].xml").decode(), zi.read("word/_rels/document.xml.rels").decode()
    if not old:
        ct = ct.replace("</Types>", '<Override PartName="/word/comments.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml"/></Types>')
        rel = rel.replace("</Relationships>", '<Relationship Id="rIdSpsComments" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/comments" Target="comments.xml"/></Relationships>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zo:
        for i in zi.infolist():
            zo.writestr(i, {"word/document.xml": doc, "word/comments.xml": com, "[Content_Types].xml": ct, "word/_rels/document.xml.rels": rel}.get(i.filename, zi.read(i.filename)))
        if not old: zo.writestr("word/comments.xml", com)
    return buf.getvalue()
