"""Manuscript ingestion: any supported format -> normalized document (pandoc AST + element index).

The original file is copied byte for byte into the project and never modified. Every dialect
rewrite applied before parsing is recorded in the provenance record.
"""
from __future__ import annotations
import base64, hashlib, json, re, shutil
from dataclasses import dataclass, field, asdict
from pathlib import Path
from . import pandoc as P

FORMATS = {".md": "markdown", ".markdown": "markdown", ".docx": "docx", ".tex": "latex",
           ".txt": "text", ".ipynb": "notebook"}


@dataclass
class Element:
    eid: str
    kind: str            # heading para equation figure table code footnote raw caption cell
    order: int
    chapter: str
    path: list           # path into the AST of the chapter
    text: str = ""       # plain text (math as $..$) or source code / LaTeX
    md: str = ""         # Markdown of a translatable segment
    label: str = ""
    level: int = 0
    section: str = ""    # eid of the enclosing heading
    parent: str = ""     # eid of the enclosing element
    attrs: dict = field(default_factory=dict)
    translatable: bool = False

    @property
    def sha(self):
        return hashlib.sha256(f"{self.kind}\0{self.md or self.text}".encode()).hexdigest()[:16]

    def to_dict(self):
        return asdict(self) | {"sha": self.sha}


@dataclass
class Chapter:
    cid: str
    ast: dict
    elements: list
    provenance: dict


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------ dialect rewriting

def d2l_to_pandoc(s: str, tabs=("pytorch", "all")) -> tuple[str, dict]:
    """Rewrite d2l-book directives (:label:, :eqlabel:, :numref:, :eqref:, :cite:) to pandoc syntax."""
    log = {}

    def sub(name, pat, rep, s, flags=re.M):
        s, n = re.subn(pat, rep, s, flags=flags)
        if n: log[name] = log.get(name, 0) + n
        return s

    # code is shielded so directives inside listings are never touched
    codes = []
    tabbed = "#@tab" in s
    def stash(m):
        body = m.group(0)
        tab = re.search(r"^#@tab (.+)$", body, re.M)
        if tab and not ({t.strip() for t in tab.group(1).split(",")} & set(tabs)):
            log["code_tab_other_framework"] = log.get("code_tab_other_framework", 0) + 1
            cls = "python .other-tab"
        elif tabbed and not tab and ".input" in body.split("\n", 1)[0] and "mxnet" not in tabs:
            cls = "python .other-tab"; log["code_tab_other_framework"] = log.get("code_tab_other_framework", 0) + 1   # d2l convention: untagged = MXNet
        else:
            cls = "python .input" if ".input" in body.split("\n", 1)[0] else None
        if cls:
            body = re.sub(r"^```\{?[^\n]*", "```{." + cls + "}", body, count=1)
        codes.append(body)
        return f"\x00{len(codes)-1}\x00"
    s = re.sub(r"^```.*?^```[ \t]*$", stash, s, flags=re.M | re.S)
    def tab(m):
        names = {t.strip() for t in m.group(1).split(",")}
        return m.group(2).strip() + "\n" if names & set(tabs) else f"\n\n::: {{.other-tab}}\n{m.group(2).strip()}\n:::\n\n"
    s = sub("text_tabs", r":begin_tab:`([^`]+)`(.*?):end_tab:", tab, s, re.S)
    s = sub("image_width", r"(!\[(?:[^\[\]]|\[[^\]]*\])*\]\([^)]*\))[ \t]*\n+:width:`([^`]+)`", r'\1{width=\2}', s)
    s = sub("label:heading", r"^(#{1,6} .*?)[ \t]*\n+:label:`([^`]+)`", r"\1 {#\2}", s)
    s = sub("label:figure", r"(!\[(?:[^\[\]]|\[[^\]]*\])*\]\([^)]*\))(?:\{([^}]*)\})?[ \t]*\n+:label:`([^`]+)`", lambda m: f"{m.group(1)}{{#{m.group(3)} {m.group(2) or ''}}}", s)
    s = sub("label:table", r"((?:^:(?!label|eqlabel|width)[^\n]+\n+)?(?:^[ \t]*\|[^\n]*\n)+)[ \t]*\n*:label:`([^`]+)`", r"\n::: {#\2 .table-label}\n\1:::\n", s)
    s = sub("label:equation", r"\$\$((?:(?!\$\$).)+)\$\$(?:\*\*\))?[ \t]*\n+:eqlabel:`([^`]+)`",
            lambda m: f"[$${m.group(1).strip()}$$]{{id=\"{m.group(2)}\" .eq}}" + ("**)" if "$$**)" in m.group(0) else ""), s, re.S)
    s = sub("ref:number", r"[ \t]?:numref:`([^`]+)`", r"[\1](#\1){.xref}", s)
    s = sub("ref:equation", r"[ \t]?:eqref:`([^`]+)`", r"[\1](#\1){.eqref}", s)
    s = sub("cite", r"[ \t]?:cite[tp]?:`([^`]+)`",
            lambda m: "[" + "; ".join("@" + k.strip() for k in m.group(1).split(",")) + "]", s)
    s = re.sub(r"(?<=[\])])\[(?=[^\]]*\](?:\(#[^)]*\)\{\.(?:xref|eqref)\}|(?!\()))(?=@|[^\]]*\]\(#)", " [", s)   # "](x)[y](#y)" would parse as a reference link
    left = re.findall(r":(?:label|eqlabel|numref|eqref|cite[tp]?):`[^`]*`", s)
    if left: log["unconverted_directives"] = left
    s = re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], s)
    return s, log


def normalize_md(s: str) -> tuple[str, dict]:
    """Fix two syntax habits pandoc would otherwise read as literal text."""
    log = {}
    parts = re.split(r"(^```.*?^```[ \t]*$|`[^`\n]+`)", s, flags=re.M | re.S)
    for i in range(0, len(parts), 2):
        # inline math padded with spaces:  $ x $  ->  $x$ ; dollars are paired left to right
        n = 0
        def tight(m):
            nonlocal n
            if m.group(1) is None or m.group(1) == m.group(1).strip(): return m.group(0)
            n += 1; return f"${m.group(1).strip()}$"
        parts[i] = re.sub(r"\$\$.*?\$\$|\\\$|\$((?:\\.|[^$\\\n])+?)\$", tight, parts[i], flags=re.S)
        if n: log["padded_inline_math"] = log.get("padded_inline_math", 0) + n
        parts[i], n = re.subn(r"(<br\s*/?>)+", "\n\n", parts[i])
        if n: log["html_breaks"] = log.get("html_breaks", 0) + n
    return "".join(parts), log


def notebook_to_md(raw: bytes, media: Path) -> tuple[str, dict, dict]:
    nb = json.loads(raw)
    out, outputs, log = [], {}, {"cells": len(nb["cells"]), "embedded_images": 0}

    def img(m):
        ext, data = m.group(2), base64.b64decode(re.sub(r"\s", "", m.group(3)))
        media.mkdir(parents=True, exist_ok=True)
        f = media / f"embedded-{sha256(data)[:10]}.{ext.replace('jpeg', 'jpg').replace('svg+xml', 'svg')}"
        f.write_bytes(data); log["embedded_images"] += 1
        return f"![{m.group(1)}]({f})"

    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"])
        if c["cell_type"] == "markdown":
            src = re.sub(r"!\[([^\]]*)\]\(data:image/([\w+]+);base64,([^)]+)\)", img, src)
            # layout tables (site navigation) are kept as one raw block instead of being split up
            src, n = re.subn(r"<table.*?</table>", lambda m: "\n\n```{=html}\n" + m.group(0) + "\n```\n\n", src, flags=re.S)
            log["html_tables_kept_raw"] = log.get("html_tables_kept_raw", 0) + n
            out.append(src)
        elif c["cell_type"] == "code" and src.strip():
            fence = "`" * max(3, *(len(x) + 1 for x in re.findall(r"`+", src)), 3)
            out.append(f"{fence}{{.python .input cell={i}}}\n{src}\n{fence}")
            outs = []
            for o in c.get("outputs", []):
                if o["output_type"] == "error":
                    outs.append({"type": "error", "text": o.get("ename", "")})
                else:
                    t = o.get("text") or (o.get("data") or {}).get("text/plain")
                    if t: outs.append({"type": o["output_type"], "text": "".join(t)})
            if outs: outputs[str(i)] = outs
    return "\n\n".join(out), outputs, log


def text_to_md(s: str) -> tuple[str, dict]:
    """Plain text: numbered/`第N章` headings are recognised, all markup characters are escaped."""
    out, log = [], {"headings_recognised": 0}
    for para in re.split(r"\n\s*\n", s.replace("\r\n", "\n")):
        line = para.strip()
        if not line: continue
        m = (re.match(r"^(第[一二三四五六七八九十百\d]+章)\s*(.*)$", line)
             or re.match(r"^(\d+(?:\.\d+)*)[.、]?\s+(\S.{0,60})$", line))
        if m and "\n" not in line and not re.search(r"[。；;]$", line):
            depth = 1 if "章" in m.group(1) else m.group(1).count(".") + 1
            out.append("#" * min(depth, 6) + " " + (m.group(2) or m.group(1)))
            log["headings_recognised"] += 1
        else:
            out.append(re.sub(r"([\\`*_{}\[\]<>#|~^@])", r"\\\1", line) if "$" not in line else line)
    return "\n\n".join(out), log


# ------------------------------------------------------------------ parsing

def parse(path: Path, cid: str, media: Path, tabs=("pytorch", "all")) -> Chapter:
    raw = path.read_bytes()
    fmt = FORMATS.get(path.suffix.lower())
    if not fmt:
        raise ValueError(f"unsupported manuscript format: {path.name}")
    prov = {"source_file": path.name, "format": fmt, "sha256": sha256(raw), "bytes": len(raw), "rewrites": {}}
    outputs = {}
    if fmt in ("docx", "latex"):
        extra = [f"--extract-media={media.resolve()}"]
        if fmt == "docx": extra.append("--track-changes=accept")
        ast = json.loads(P.run(["-f", fmt, "-t", "json", *extra, path.resolve()],
                               cwd=path.resolve().parent))
    else:
        s = raw.decode("utf-8-sig")
        if fmt == "notebook":
            s, outputs, prov["rewrites"]["notebook"] = notebook_to_md(raw, media)
        if fmt == "text":
            s, prov["rewrites"]["text"] = text_to_md(s)
        if re.search(r":(?:label|numref|eqref|eqlabel|cite[tp]?|begin_tab):`", s):
            s, prov["rewrites"]["d2l"] = d2l_to_pandoc(s, tabs)
        s, prov["rewrites"]["markdown"] = normalize_md(s)
        ast = P.read_text(s)
    if fmt == "docx": code_paragraphs(ast["blocks"])
    fix_equation_labels(ast)
    ast["blocks"] = [x for b in ast["blocks"] for x in unwrap_table(b)]
    if not any(b["t"] == "Header" and b["c"][0] == 1 for b in ast["blocks"]):
        demote(ast, path.stem)
    ch = Chapter(cid, ast, [], prov)
    ch.elements = index(ch, outputs)
    prov["pandoc"] = P.run(["--version"]).decode().split("\n")[0]
    return ch


def demote(ast, title):
    """A chapter needs one level-1 heading; promote the first heading level if none exists."""
    lv = [b["c"][0] for b in ast["blocks"] if b["t"] == "Header"]
    if lv:
        d = min(lv) - 1
        for b in ast["blocks"]:
            if b["t"] == "Header": b["c"][0] -= d


def code_paragraphs(blocks):
    """Word has no code block: a paragraph made only of code runs with line breaks is one."""
    for i, b in enumerate(blocks):
        if b["t"] == "Div": code_paragraphs(b["c"][1])
        elif b["t"] in ("Para", "Plain") and b["c"] and all(x["t"] in ("Code", "LineBreak", "SoftBreak", "Space") for x in b["c"]) and (len(b["c"]) > 1 or "\n" in b["c"][0]["c"][1] or b["t"] == "Para"):
            blocks[i] = {"t": "CodeBlock", "c": [["", [], []], "".join(x["c"][1] if x["t"] == "Code" else " " if x["t"] == "Space" else "\n" for x in b["c"])]}


def unwrap_table(b):
    """Move the label of a wrapper onto the table it contains."""
    if b["t"] == "Div" and "table-label" in b["c"][0][1]:
        for x in b["c"][1]:
            if x["t"] == "Table": x["c"][0][0] = b["c"][0][0]
        return b["c"][1]
    return [b]


def fix_equation_labels(ast):
    """LaTeX \\label inside display math becomes a span id, matching the d2l representation."""
    def rec(n):
        if isinstance(n, list):
            for i, x in enumerate(n):
                if isinstance(x, dict) and x.get("t") == "Math" and x["c"][0]["t"] == "DisplayMath":
                    m = re.search(r"\\label\{([^}]+)\}", x["c"][1])
                    if m:
                        x["c"][1] = x["c"][1].replace(m.group(0), "").strip()
                        n[i] = {"t": "Span", "c": [[m.group(1), ["eq"], []], [x]]}
                        continue
                if isinstance(x, dict) and x.get("t") == "Link":
                    kv = dict(x["c"][0][2])
                    if kv.get("reference-type"):
                        x["c"][0] = ["", ["eqref" if kv["reference-type"] == "eqref" else "xref"], []]
                        x["c"][2][0] = "#" + kv["reference"]
                rec(x)
        elif isinstance(n, dict):
            for v in n.values(): rec(v)
    rec(ast["blocks"])


def get_at(root, path):
    for p in path: root = root[p]
    return root


def index(ch: Chapter, outputs: dict) -> list[Element]:
    els: list[Element] = []
    counters: dict = {}
    state = {"section": ""}
    seg_nodes = []

    def add(kind, path, parent="", **kw):
        counters[kind] = counters.get(kind, 0) + 1
        e = Element(f"{ch.cid}.{kind}.{counters[kind]:04d}", kind, len(els), ch.cid, path,
                    section=state["section"], parent=parent, **kw)
        els.append(e); return e

    def inline_children(inl, path, parent):
        def rec(n, p, label=""):
            if isinstance(n, dict):
                t = n.get("t")
                if t == "Span": label = n["c"][0][0]
                if t == "Math":
                    if n["c"][0]["t"] == "DisplayMath":
                        add("equation", p, parent, text=n["c"][1].strip(), label=label)
                    return
                if t == "Note":
                    f = add("footnote", p, parent, text=P.plain(n["c"]))
                    blocks(n["c"], p + ["c"], f.eid); return
                if t == "Image":
                    a = n["c"][0]
                    if not (parent and next(e for e in els if e.eid == parent).kind == "figure"):
                        add("figure", p, parent, label=a[0], text=P.plain(n["c"][1]),
                            attrs={"src": n["c"][2][0], "caption": P.plain(n["c"][1]), "inline": True})
                    return
                rec(n.get("c"), p + ["c"], label)
            elif isinstance(n, list):
                for i, x in enumerate(n): rec(x, p + [i], label)
        rec(inl, path)

    def leaf(kind, inl, path, parent="", **kw):
        only_media = inl and all(x["t"] in ("Image", "Space", "SoftBreak") for x in inl)
        e = add(kind, path, parent, text=P.plain(inl).strip(), **kw)
        words = "".join(P.plain(x) for x in inl if not (x["t"] in ("Math", "Code") or
                        (x["t"] == "Span" and "eq" in x["c"][0][1])))
        e.translatable = bool(re.search(r"\w", words)) and not only_media
        e.attrs["has_display_math"] = any(n["t"] == "Math" and n["c"][0]["t"] == "DisplayMath" for n in P.walk(inl))
        seg_nodes.append((e, inl))
        inline_children(inl, path, e.eid)
        return e

    def blocks(bs, path, parent=""):
        for i, b in enumerate(bs):
            p, t, c = path + [i], b["t"], b.get("c")
            if t == "Header":
                h = leaf("heading", c[2], p + ["c", 2], "", level=c[0], label=c[1][0])
                state["section"] = h.eid
            elif t in ("Para", "Plain"):
                leaf("para", c, p + ["c"], parent)
            elif t == "CodeBlock":
                a = c[0]; kv = dict(a[2])
                e = add("code", p, parent, text=c[1], label=a[0],
                        attrs={"classes": a[1], "lang": a[1][0] if a[1] else "", **kv})
                if kv.get("cell") in outputs: e.attrs["expected_outputs"] = outputs[kv["cell"]]
            elif t == "Figure":
                imgs = [n for n in P.walk(c[2]) if n["t"] == "Image"]
                f = add("figure", p, parent, label=c[0][0] or (imgs[0]["c"][0][0] if imgs else ""),
                        text=" ".join(P.plain(x["c"]) for x in c[1][1] if x["t"] in ("Para", "Plain")),
                        attrs={"src": imgs[0]["c"][2][0] if imgs else "", "inline": False})
                f.attrs["caption"] = f.text
                for j, x in enumerate(c[1][1]):
                    if x["t"] in ("Para", "Plain"): leaf("caption", x["c"], p + ["c", 1, 1, j, "c"], f.eid)
            elif t == "Table":
                tb = add("table", p, parent, label=c[0][0], text="",
                         attrs={"caption": " ".join(P.plain(x["c"]) for x in c[1][1]), "cols": len(c[2])})
                for j, x in enumerate(c[1][1]): leaf("caption", x["c"], p + ["c", 1, 1, j, "c"], tb.eid)
                rows = [(["c", 3, 1, r], row) for r, row in enumerate(c[3][1])]
                for bi, body in enumerate(c[4]):
                    rows += [(["c", 4, bi, k, r], row) for k in (2, 3) for r, row in enumerate(body[k])]
                tb.attrs["rows"] = len(rows)
                for rp, row in rows:
                    for ci, cell in enumerate(row[1]):
                        for k, x in enumerate(cell[4]):
                            if x["t"] in ("Para", "Plain"):
                                leaf("cell", x["c"], p + rp + [1, ci, 4, k, "c"], tb.eid)
            elif t in ("BulletList",):
                for j, it in enumerate(c): blocks(it, p + ["c", j], parent)
            elif t == "OrderedList":
                for j, it in enumerate(c[1]): blocks(it, p + ["c", 1, j], parent)
            elif t == "DefinitionList":
                for j, (term, defs) in enumerate(c):
                    leaf("para", term, p + ["c", j, 0], parent)
                    for k, d in enumerate(defs): blocks(d, p + ["c", j, 1, k], parent)
            elif t == "BlockQuote":
                blocks(c, p + ["c"], parent)
            elif t == "Div" and "other-tab" in c[0][1]:
                add("raw", p, parent, text=P.plain(c[1]), attrs={"format": "text for another framework"})
            elif t == "Div":
                blocks(c[1], p + ["c", 1], parent)
            elif t == "LineBlock":
                for j, l in enumerate(c): leaf("para", l, p + ["c", j], parent)
            elif t == "RawBlock":
                add("raw", p, parent, text=c[1], attrs={"format": c[0]})

    blocks(ch.ast["blocks"], ["blocks"])
    for (e, _), md in zip(seg_nodes, P.inlines_to_md([n for _, n in seg_nodes])):
        e.md = md
    return els


# ------------------------------------------------------------------ structure helpers

def number(chapters: list[Chapter]) -> dict:
    """label/eid -> (kind, printed number). Only labelled equations are numbered."""
    out = {}
    for ci, ch in enumerate(chapters, 1):
        sec, fig, tab, eq = [0] * 6, 0, 0, 0
        titled = False
        for e in ch.elements:
            if e.kind == "heading":
                titled |= e.level == 1
                if not titled: continue        # e.g. a copyright line set as a heading above the title
                if e.level == 1: val = f"{ci}"
                else:
                    sec[e.level - 2] += 1
                    for k in range(e.level - 1, 6): sec[k] = 0
                    val = ".".join([str(ci), *map(str, sec[: e.level - 1])])
                kind = "chapter" if e.level == 1 else "section"
            elif e.kind == "figure" and not e.attrs.get("inline"): fig += 1; kind, val = "figure", f"{ci}.{fig}"
            elif e.kind == "table": tab += 1; kind, val = "table", f"{ci}.{tab}"
            elif e.kind == "equation" and e.label: eq += 1; kind, val = "equation", f"{ci}.{eq}"
            else: continue
            out[e.eid] = (kind, val)
            if e.label: out.setdefault(e.label, (kind, val))
    return out


def discover(path: Path) -> list[Path]:
    """A structured directory: explicit order in book.yaml, or files sorted by name."""
    if path.is_file(): return [path]
    cfg = path / "book.yaml"
    if cfg.exists():
        import yaml
        ch = (yaml.safe_load(cfg.read_text()) or {}).get("chapters")
        if ch: return [path / c for c in ch]
    files = sorted(p for p in path.rglob("*") if p.suffix.lower() in FORMATS and not re.match(r"readme|licen[sc]e|notice", p.name.lower()))
    if not files: raise ValueError(f"no manuscript files in {path}")
    return files


def refs(ch: Chapter):
    """All cross-references and citations with the element that contains them."""
    xr, cites, links = [], [], []
    for e in ch.elements:
        if e.kind not in ("para", "heading", "caption", "cell"): continue
        for n in P.walk(get_at(ch.ast, e.path)):
            if n["t"] == "Link":
                tgt = n["c"][2][0]
                if tgt.startswith("#"): xr.append((e.eid, tgt[1:], n["c"][0][1]))
                else: links.append((e.eid, tgt, P.plain(n["c"][1])))
            elif n["t"] == "Cite":
                cites += [(e.eid, c["citationId"]) for c in n["c"][0]]
    return xr, cites, links
