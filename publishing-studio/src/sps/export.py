"""Export: assembled document -> DOCX (editable OMML equations), LaTeX, PDF, Markdown, then validation
by reopening every file. The author's text is only ever read."""
from __future__ import annotations
import copy, csv, json, re, shutil, subprocess, zipfile
from pathlib import Path
from . import pandoc as P, japanese as J, figures
from .ingest import number, get_at, refs

S = lambda t: {"t": "Str", "c": t}


class NotApproved(RuntimeError):
    pass


def assemble(pj, lang, prof, chapters=None, draft=False):
    """Return (chapters with target text inserted, statistics)."""
    chs = [c for c in pj.chapters() if not chapters or c.cid in chapters]
    st = {"segments": 0, "accepted": 0, "pending": 0, "deferred": 0, "missing": []}
    if lang == pj.config.get("source_lang"):      # the source edition carries only corrections a person has accepted
        acc = [(c, e, x["proposed"]) for x in pj.changes("source") if x["status"] == "accepted" for c in chs for e in c.elements if e.eid == x["eid"]]
        for (c, e, _), inl in zip(acc, P.md_to_inlines([a[2] for a in acc])): get_at(c.ast, e.path)[:] = inl
        return chs, st | {"accepted_source_corrections": len(acc)}
    cur = J.current(pj); jobs = []
    for c in chs:
        skip = set()
        for e in c.elements:
            if e.parent in skip: skip.add(e.eid); continue
            if not e.translatable: continue
            st["segments"] += 1
            t = cur.get(e.eid)
            if not t: st["missing"].append(e.eid); continue
            st[t["status"]] += 1
            jobs.append((c, e, t["proposed"]))
            if any(n["t"] == "Note" for n in P.walk(get_at(c.ast, e.path))): skip.add(e.eid)
    ok = not st["missing"] and st["accepted"] == st["segments"]
    if not draft and prof.get("require_approval", True) and not ok:
        raise NotApproved(f"{st['accepted']} of {st['segments']} segments accepted, {len(st['missing'])} without a draft. "
                          "Approve them in the review interface, or export with --draft.")
    for (c, e, _), inl in zip(jobs, P.md_to_inlines([j[2] for j in jobs])):
        node = get_at(c.ast, e.path)
        old = [n for n in P.walk(node) if n["t"] == "Span" and "eq" in n["c"][0][1]]
        new = [n for n in P.walk(inl) if n["t"] == "Math" and n["c"][0]["t"] == "DisplayMath"]
        if old and new and not any(n["t"] == "Span" and "eq" in n["c"][0][1] for n in P.walk(inl)):   # keep equation labels
            i = next(k for k, x in enumerate(inl) if x is new[0]); inl[i] = {"t": "Span", "c": [old[0]["c"][0], [new[0]]]}
        node[:] = inl
    return chs, st


def label_text(prof, kind, n): return prof["labels"].get(kind, "{n}").format(n=n)


def transform(ch, num, prof, fmt, root, workdir, reg):
    """Numbers, references, figures and equations for one output format."""
    latex, docx = fmt == "latex", fmt == "docx"
    unresolved = []
    heads = {id(get_at(ch.ast, e.path)): e for e in ch.elements if e.kind == "heading"}
    figs = {e.eid: e for e in ch.elements if e.kind in ("figure", "table") and not e.attrs.get("inline") and not e.parent}
    fig_nodes = {}
    for e in figs.values():
        n = get_at(ch.ast, e.path)
        if isinstance(n, dict) and n.get("t") in ("Figure", "Table"): fig_nodes[id(n)] = e
    raw = lambda s: {"t": "RawInline", "c": ["latex", s]}

    def inl(node):
        t = node["t"]
        if t == "Link":
            cls, tgt = node["c"][0][1], node["c"][2][0]
            if tgt.startswith("#") and ({"xref", "eqref"} & set(cls)):
                k = tgt[1:]
                if k not in num: unresolved.append(k); return S(f"【{prof.get('missing_ref', '参照先なし')}：{k}】")
                kind, n = num[k]
                txt = label_text(prof, kind, n)
                if latex:
                    pre, post = prof["labels"][kind].split("{n}")
                    r = f"\\ref{{{k}}}"
                    return raw(f"\\hyperref[{k}]{{{pre}{r}{post}}}")
                return {"t": "Link", "c": [["", [], []], [S(txt)], ["#" + k, ""]]}
            return node
        if t == "Span" and "eq" in node["c"][0][1]:
            k, m = node["c"][0][0], next(n for n in P.walk(node["c"][1]) if n["t"] == "Math")
            tex = m["c"][1].strip()
            if latex: return raw(f"\\begin{{equation}}\\label{{{k}}}\n{tex}\n\\end{{equation}}")
            if docx: return {"t": "Span", "c": [[k, [], []], [m, S(f"SPSEQNO({num[k][1]})")]]}
            return {"t": "Span", "c": [[k, [], []], [{"t": "Math", "c": [{"t": "DisplayMath"}, tex + f" \\tag{{{num[k][1]}}}"]}]]}
        if t == "Image":
            f, _ = figures.locate(root, ch, node["c"][2][0], reg)
            if not f or not f.exists(): return S(f"【{prof.get('missing_fig', '図版ファイルなし')}：{Path(node['c'][2][0]).name}】")
            media = workdir / "figures"; media.mkdir(exist_ok=True)
            dst = media / f.name
            if f.suffix.lower() == ".svg":
                dst = media / (f.stem + (".pdf" if latex else ".png"))
                subprocess.run(["rsvg-convert", "-f", "pdf" if latex else "png", *([] if latex else ["-d", "400", "-p", "400", "-z", "4"]), "-o", str(dst), str(f)], check=True)
            else: shutil.copyfile(f, dst)
            kv = [["width", "80%"]] if fmt != "md" else []
            return {"t": "Image", "c": [["", [], kv], node["c"][1], [f"figures/{dst.name}", ""]]}
        return node

    def rec(n):
        if isinstance(n, list): return [rec(x) for x in n]
        if isinstance(n, dict):
            if "t" not in n: return {k: rec(v) for k, v in n.items()}
            if n["t"] in ("Link", "Span", "Image"):
                r = inl(n)
                if r is not n: return r
            return {k: rec(v) for k, v in n.items()}
        return n

    blocks, notes = [], []
    for b in ch.ast["blocks"]:
        if b["t"] == "RawBlock" or b["t"] == "Div" and "other-tab" in b["c"][0][1]: continue
        if b["t"] == "CodeBlock" and "other-tab" in b["c"][0][1]: continue
        if b["t"] == "Header":
            e = heads.get(id(b["c"][2])); b = rec(b)
            if e.eid not in num: notes.append({"t": "Para", "c": b["c"][2]}); continue
            kind, n = num[e.eid]
            b["c"][1][0] = e.label or e.eid.replace(".", "-")
            if not latex: b["c"][2] = [S((prof["labels"]["chapter"].format(n=n) if kind == "chapter" else n) + "　")] + b["c"][2]
        elif id(b) in fig_nodes:
            e = fig_nodes[id(b)]; b = rec(b); kind, n = num[e.eid]
            b["c"][0][0] = e.label or e.eid.replace(".", "-")
            cap = b["c"][1][1]
            for im in (n for n in P.walk(b["c"][2]) if n["t"] == "Image"): im["c"][1] = copy.deepcopy(cap[0]["c"]) if cap else []   # alternative text = caption
            if not latex and cap:
                lead = S(label_text(prof, kind, n) + "　")
                if docx: lead = {"t": "Span", "c": [[b["c"][0][0], [], []], [lead]]}; b["c"][0][0] = ""   # this pandoc writes no bookmark for figures
                cap[0]["c"] = [lead] + cap[0]["c"]
        elif b["t"] == "CodeBlock":
            b = copy.deepcopy(b); b["c"][0] = ["", [c for c in b["c"][0][1] if c != "input"][:1], []]
        else: b = rec(b)
        blocks.append(b)
        if notes and b["t"] == "Header" and b["c"][0] == 1: blocks += notes; notes = []
    t = next((i for i, b in enumerate(blocks) if b["t"] == "Header" and b["c"][0] == 1), 0)
    return [blocks[t], *blocks[:t], *blocks[t + 1:]], unresolved    # notices printed above the title move below it


ZH = {"labels": {"chapter": "第{n}章", "section": "{n}节", "figure": "图{n}", "table": "表{n}", "equation": "式({n})"}, "bibliography_title": "参考文献", "missing_ref": "未收录的引用目标", "missing_fig": "图片文件缺失", "toc": "目录"}


def export(pj, prof, lang="ja", formats=None, chapters=None, draft=False, outdir=None, name="book"):
    if lang == "zh": prof = prof | ZH          # wording that must follow the language of the edition
    chs, st = assemble(pj, lang, prof, chapters, draft)
    num = number(chs); reg = figures.assets(pj.root, lang)
    out = Path(outdir or pj.root / "output" / f"{lang}{'-draft' if draft else ''}"); out.mkdir(parents=True, exist_ok=True)
    bibs = [str((pj.root / b).resolve()) for b in pj.config.get("bibliography", [])]
    title = (pj.config.get("titles") or {}).get(lang, pj.config.get("title", name))
    has_cites = any(n["t"] == "Cite" for c in chs for n in P.walk(c.ast["blocks"]))   # element paths may be stale after substitution
    front = front_matter(pj, chs, st, draft, lang)
    report = {"language": lang, "draft": draft, "segments": st, "unresolved_references": [], "files": {}}
    expected = {"display": 0, "inline": 0, "headings": sum(e.kind == "heading" and e.eid in num for c in chs for e in c.elements)}
    for fmt in formats or prof["formats"]:
        if fmt == "pdf": continue
        blocks = list(P.read_text(front)["blocks"]) if front else []
        for c in chs:
            b, un = transform(copy_chapter(c), num, prof, fmt, pj.root, out, reg)
            blocks += b; report["unresolved_references"] = sorted(set(report["unresolved_references"]) | set(un))
        ast = P.wrap(blocks, chs[0].ast, {"title": {"t": "MetaInlines", "c": [S(title)]}, "lang": {"t": "MetaString", "c": "ja" if lang == "ja" else "zh-Hans"},
                                          "reference-section-title": {"t": "MetaString", "c": prof.get("bibliography_title", "References")}})
        if fmt == "docx":
            ms = [n["c"][0]["t"] for n in P.walk(blocks) if n["t"] == "Math"]
            expected |= {"display": ms.count("DisplayMath"), "inline": ms.count("InlineMath")}
        cite = ["--citeproc", *sum((["--bibliography", b] for b in bibs), [])] if has_cites and bibs else []
        if fmt == "docx":
            ref = out / "_reference.docx"; reference_docx(ref, prof)
            f = out / f"{name}.docx"
            P.run(["-f", "json", "-t", "docx", "--reference-doc", ref.resolve(), "--toc", "--toc-depth=2", "-M", f"toc-title={prof.get('toc', '目次')}", "-o", f.resolve(), *cite], json.dumps(ast), cwd=out)
            ref.unlink(); finish_docx(f, prof, lang)
            report["files"]["docx"] = validate_docx(f, expected)
            if prof["equations"].get("mathtype_handoff"): equation_manifest(chs, num, out / "equations.csv")
        elif fmt == "latex":
            ast["meta"].pop("lang")        # babel would load; luatexja handles CJK line breaking itself
            f = out / f"{name}.tex"; hdr = out / "_h.tex"; hdr.write_text(latex_header(prof, lang))
            cls = prof["latex"]
            P.run(["-f", "json", "-t", "latex", "-s", "--top-level-division=chapter", "--number-sections", "--toc", "--toc-depth=2", "-V", f"documentclass={cls['class']}", "-V", f"classoption={cls['options']}", "-V", "colorlinks=true", "-V", "linkcolor=black", "-V", "urlcolor=blue",
                   "-H", hdr.resolve(), "-o", f.resolve(), *cite], json.dumps(ast), cwd=out); hdr.unlink()
            report["files"]["latex"] = {"path": f.name, "ok": True}
            if "pdf" in (formats or prof["formats"]):
                report["files"]["pdf"] = compile_pdf(f, chs, num, lang)
                report["files"]["latex"] = {"path": f.name, "ok": report["files"]["pdf"]["ok"], "check": "compiled with LuaLaTeX"}
        elif fmt == "md":
            f = out / f"{name}.md"; f.write_bytes(P.write(ast, P.MD_OUT, ["-s", *cite], cwd=out))
            report["files"]["md"] = validate_md(f, ast, bool(cite))
    (out / "export-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    return report


def copy_chapter(c):
    from .ingest import Chapter
    return Chapter(c.cid, copy.deepcopy(c.ast), c.elements, c.provenance)


def front_matter(pj, chs, st, draft, lang):
    if lang == pj.config.get("source_lang"): return ""
    l = []
    if draft: l.append(f"**校閲前ドラフト**：本文 {st['segments']} 区分のうち，人による承認済み {st['accepted']}，未承認 {st['pending'] + st['deferred']}，未訳 {len(st['missing'])}。出版用原稿ではない。".replace("，", "、"))
    l.append("**出典と改変の表示**：本書は次の公開資料を翻訳し、数式・用語・記述の一部を修正したものである。")
    for c in chs:
        p = c.provenance; l.append(f"- {p['source_file']}（ライセンス：{p['license']}）" + (f" <{p['source_url']}>" if p.get("source_url") else ""))
    return "\n\n".join(l[:2 if draft else 1]) + "\n\n" + "\n".join(l[2 if draft else 1:])


# ------------------------------------------------------------------ DOCX

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def reference_docx(path, prof):
    path.write_bytes(P.run(["--print-default-data-file", "reference.docx"]))
    import docx
    from docx.shared import Mm, Pt, RGBColor
    from docx.oxml.ns import qn
    d = docx.Document(str(path)); fo, pg = prof["fonts"], prof["page"]
    for s in d.sections:
        s.page_width, s.page_height = Mm(pg["width_mm"]), Mm(pg["height_mm"])
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Mm(pg["margin_mm"])
    for st in d.styles:
        if st.type not in (1, 2): continue
        head = st.name.startswith(("Heading", "Title", "TOC Heading")); mono = st.name in ("Verbatim Char", "Source Code")
        rpr = st.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
        if rf is None: rf = rpr.makeelement(qn("w:rFonts"), {}); rpr.insert(0, rf)
        for a in list(rf.attrib): del rf.attrib[a]
        rf.set(qn("w:ascii"), fo["mono"] if mono else fo["latin"]); rf.set(qn("w:hAnsi"), fo["mono"] if mono else fo["latin"])
        rf.set(qn("w:eastAsia"), fo["gothic"] if head else fo["mincho"])
        if st.type == 1 and (head or st.name in ("Author", "Date", "Image Caption", "Table Caption")): st.font.color.rgb = RGBColor(0, 0, 0)
        if st.type == 1 and st.name in ("Normal", "Body Text", "First Paragraph", "Compact"): st.font.size = Pt(10.5)
        if st.type == 1 and st.name in ("Body Text", "First Paragraph"):
            st.paragraph_format.first_line_indent = Pt(10.5); st.paragraph_format.space_before = st.paragraph_format.space_after = Pt(3)
            st.paragraph_format.line_spacing = 1.35
    d.save(str(path))


def finish_docx(path, prof, lang):
    """Right-aligned equation numbers in a borderless table row, East Asian language tags, code line style."""
    import docx
    from docx.oxml import OxmlElement, parse_xml
    from docx.oxml.ns import qn, nsdecls
    from docx.shared import Pt
    d = docx.Document(str(path)); body = d.element.body
    total = int((prof["page"]["width_mm"] - 2 * prof["page"]["margin_mm"]) / 25.4 * 1440); side = int(total * .12)
    for p in list(body.iter(W + "p")):
        ts = [t for t in p.iter(W + "t") if t.text and "SPSEQNO(" in t.text]
        if not ts: continue
        no = re.search(r"SPSEQNO(\([\d.]+\))", ts[0].text).group(1)
        ts[0].text = re.sub(r"SPSEQNO\([\d.]+\)", "", ts[0].text)
        kids = list(p); om = next(k for k in kids if k.tag in (M + "oMathPara",) or k.find(".//" + M + "oMathPara") is not None or k.tag == M + "oMath")
        i = kids.index(om); after = [k for k in kids[i + 1:] if (k.tag == W + "r" and "".join(t.text or "" for t in k.iter(W + "t")).strip()) or k.tag in (M + "oMath", W + "hyperlink")]
        marks = [k for k in kids if k.tag in (W + "bookmarkStart", W + "bookmarkEnd")]
        cell = lambda w, inner: f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>{inner}</w:tc>'
        tbl = parse_xml(f'<w:tbl {nsdecls("w")}><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar><w:tblDescription w:val="SPS numbered equation"/></w:tblPr>'
                        f'<w:tblGrid><w:gridCol w:w="{side}"/><w:gridCol w:w="{total-2*side}"/><w:gridCol w:w="{side}"/></w:tblGrid><w:tr>{cell(side, "<w:p/>")}{cell(total-2*side, "<w:p/>")}{cell(side, f"""<w:p><w:pPr><w:jc w:val="right"/></w:pPr><w:r><w:t>{no}</w:t></w:r></w:p>""")}</w:tr></w:tbl>')
        mid = list(tbl.iter(W + "p"))[1]
        for k in marks: mid.append(k)
        mid.append(om)
        p.addprevious(tbl)
        rest = [k for k in kids if k not in marks and k is not om and k.tag != W + "pPr"]
        before = [k for k in rest if kids.index(k) < i and ("".join(t.text or "" for t in k.iter(W + "t")).strip() or k.tag == M + "oMath")]
        if before:
            q = OxmlElement("w:p"); 
            if p.find(W + "pPr") is not None: q.append(copy.deepcopy(p.find(W + "pPr")))
            for k in rest:
                if kids.index(k) < i: q.append(k)
            tbl.addprevious(q)
        if not after: 
            sp = parse_xml(f'<w:p {nsdecls("w")}><w:pPr><w:spacing w:before="0" w:after="0" w:line="120" w:lineRule="exact"/></w:pPr></w:p>'); tbl.addnext(sp); body_remove(p)
    for st in ("Source Code",):
        if st in [s.name for s in d.styles]: d.styles[st].font.size = Pt(8.5)
    for r in d.element.iter(W + "tbl"):   # data tables get plain rules
        if r.find(".//" + W + "tblDescription") is None and r.tblPr.find(W + "tblBorders") is None:
            r.tblPr.append(parse_xml(f'<w:tblBorders {nsdecls("w")}><w:top w:val="single" w:sz="8"/><w:bottom w:val="single" w:sz="8"/><w:insideH w:val="single" w:sz="4"/></w:tblBorders>'))
    rpd = d.styles.element.find(W + "docDefaults").find(W + "rPrDefault").find(W + "rPr"); lg = rpd.find(W + "lang")
    if lg is None: lg = OxmlElement("w:lang"); rpd.append(lg)
    lg.set(qn("w:eastAsia"), "ja-JP" if lang == "ja" else "zh-CN")
    d.save(str(path))


def body_remove(p): p.getparent().remove(p)


def validate_docx(path, expected):
    """Reopen with python-docx, parse the XML, then have LibreOffice load it as a second reader."""
    import docx
    d = docx.Document(str(path)); el = d.element
    om, omp = len(list(el.iter(M + "oMath"))), len(list(el.iter(M + "oMathPara")))
    text = "\n".join(t.text or "" for t in el.iter(W + "t"))
    heads = sum(p.style.name.startswith("Heading") for p in d.paragraphs)
    with zipfile.ZipFile(path) as z: bad = z.testzip(); media = [n for n in z.namelist() if n.startswith("word/media/")]
    links = {h.get(W + "anchor") for h in el.iter(W + "hyperlink")} - {None}; marks = {b.get(W + "name") for b in el.iter(W + "bookmarkStart")}
    r = {"path": path.name, "zip_ok": bad is None, "equations_omml": om, "equations_expected": expected["display"] + expected["inline"], "display_equations": omp, "headings": heads, "headings_expected": expected["headings"],
         "images": len(media), "dangling_internal_links": sorted(links - marks), "leftover_markers": len(re.findall(r"SPSEQNO|\$\$|\\(?:frac|mathbf)", text)), "mathtype_ole_objects": len(list(el.iter("{urn:schemas-microsoft-com:office:office}OLEObject")))}
    try:
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(path.parent / "_lo"), str(path)], capture_output=True, timeout=240, check=True)
        from pypdf import PdfReader
        r["libreoffice_pages"] = len(PdfReader(str(path.parent / "_lo" / (path.stem + ".pdf"))).pages)
    except (OSError, subprocess.SubprocessError) as e: r["libreoffice_pages"] = f"not checked: {e}"
    try:   # LibreOffice as an independent reader: how many equations does it load as math objects?
        subprocess.run(["soffice", "--headless", "--convert-to", "odt", "--outdir", str(path.parent / "_lo"), str(path)], capture_output=True, timeout=240, check=True)
        with zipfile.ZipFile(path.parent / "_lo" / (path.stem + ".odt")) as z:
            r["libreoffice_math_objects"] = sum(b"<math" in z.read(n) or b":math" in z.read(n) for n in z.namelist() if re.fullmatch(r"Object \d+/content.xml", n))
    except (OSError, subprocess.SubprocessError) as e: r["libreoffice_math_objects"] = f"not checked: {e}"
    if om and r["libreoffice_math_objects"] == 0: r["libreoffice_math_objects"] = "not checked: LibreOffice has no Math component"
    shutil.rmtree(path.parent / "_lo", ignore_errors=True)
    r["ok"] = bool(r["zip_ok"] and om == r["equations_expected"] and heads >= expected["headings"] and not r["dangling_internal_links"] and not r["leftover_markers"] and isinstance(r["libreoffice_pages"], int) and r["libreoffice_math_objects"] == om)
    return r


def equation_manifest(chs, num, path):
    """Hand-off list for MathType operators: LaTeX and MathML can both be pasted into MathType."""
    rows = []      # every formula of the assembled edition, in reading order, so the list matches the DOCX
    for c in chs:
        def rec(x, label, sec):
            if isinstance(x, list):
                for y in x: rec(y, label, sec)
            elif isinstance(x, dict):
                if x.get("t") == "Image": return       # the alternative text repeats the caption
                if x.get("t") == "Span" and "eq" in x["c"][0][1]: label = x["c"][0][0]
                if x.get("t") == "Math": rows.append((sec[0], num.get(label, ("", ""))[1], x["c"][0]["t"] == "DisplayMath", x["c"][1])); return
                if x.get("t") == "Header": sec[0] = P.plain(x["c"][2])
                for y in x.values(): rec(y, label, sec)
        rec([b for b in c.ast["blocks"] if not (b["t"] == "Div" and "other-tab" in b["c"][0][1])], "", [""])
    h = P.write(P.wrap([{"t": "Para", "c": [{"t": "Math", "c": [{"t": "DisplayMath" if d else "InlineMath"}, t]}]} for _, _, d, t in rows]), "html", ["--mathml"]).decode()
    ml = re.findall(r"<math.*?</math>", h, re.S)
    if len(ml) != len(rows): ml = [""] * len(rows)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["no.", "section", "printed number", "display/inline", "latex", "mathml", "converted to MathType?", "checked by"])
        for i, ((s, n, d, t), m) in enumerate(zip(rows, ml), 1): w.writerow([i, s, n, "display" if d else "inline", t, m, "", ""])


# ------------------------------------------------------------------ LaTeX / PDF / Markdown

def latex_header(prof, lang):
    p = prof["page"]; font = "HaranoAji" if lang == "ja" else None
    fonts = ("\\usepackage[haranoaji]{luatexja-preset}\n" if font else "\\usepackage{luatexja-fontspec}\n\\setmainjfont{Noto Serif CJK SC}[BoldFont=Noto Sans CJK SC]\n\\setsansjfont{Noto Sans CJK SC}\n\\setmonojfont{Noto Sans CJK SC}\n")
    return (fonts + f"\\usepackage[paperwidth={p['width_mm']}mm,paperheight={p['height_mm']}mm,margin={p['margin_mm']}mm]{{geometry}}\n"
            "\\usepackage{fvextra}\n\\AtBeginDocument{\\@ifundefined{Highlighting}{}{\\RecustomVerbatimEnvironment{Highlighting}{Verbatim}{breaklines,breakanywhere,commandchars=\\\\\\{\\},fontsize=\\footnotesize}}}\n"
            "\\RecustomVerbatimEnvironment{verbatim}{Verbatim}{breaklines,breakanywhere,fontsize=\\footnotesize}\n\\setkeys{Gin}{width=0.8\\linewidth,keepaspectratio}\n\\emergencystretch=3em\n").replace("\\AtBeginDocument", "\\makeatletter\\AtBeginDocument", 1) + "\\makeatother\n"


def compile_pdf(tex, chs, num, lang):
    log = ""
    for _ in range(3):
        p = subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape", tex.name], cwd=tex.parent, capture_output=True, timeout=600)
        log = p.stdout.decode(errors="replace")
        if p.returncode or "Rerun to get" not in log and _ >= 1: break
    pdf = tex.with_suffix(".pdf")
    full = tex.with_suffix(".log").read_text(errors="replace") if tex.with_suffix(".log").exists() else log
    for x in (".aux", ".log", ".toc", ".out"): tex.with_suffix(x).unlink(missing_ok=True)
    if p.returncode or not pdf.exists():
        return {"path": pdf.name, "ok": False, "error": "\n".join(re.findall(r"^!.*\n.*", log, re.M))[:1500] or log[-1500:]}
    from pypdf import PdfReader
    rd = PdfReader(str(pdf)); text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True).stdout
    sq = lambda s: re.sub(r"[\s\u3000]", "", s)
    flat = sq(text)
    heads = [e for c in chs for e in c.elements if e.kind == "heading" and e.eid in num]
    # headings are compared as printed: number + the title in the assembled language
    seen = [e.eid for e in heads if sq(num[e.eid][1] + first_words(P.plain(get_at(chapter_of(chs, e).ast, e.path)))) in flat or sq(first_words(P.plain(get_at(chapter_of(chs, e).ast, e.path)))) in flat]
    r = {"path": pdf.name, "pages": len(rd.pages), "missing_glyphs": sorted(set(re.findall(r"Missing character: There is no (.) ", full))), "undefined_references": len(re.findall(r"Reference `[^']*' on page", full)),
         "headings_found": len(seen), "headings_expected": len(heads), "overfull_boxes_over_20pt": sum(float(x) > 20 for x in re.findall(r"Overfull \\hbox \(([\d.]+)pt", full))}
    r["ok"] = bool(r["pages"] and not r["missing_glyphs"] and not r["undefined_references"] and r["headings_found"] == r["headings_expected"])
    return r


def chapter_of(chs, e): return next(c for c in chs if c.cid == e.chapter)
def first_words(s): return re.split(r"[`$（(]", s.strip())[0][:14] or s[:6]


def validate_md(path, ast, cited):
    back = P.read_text(path.read_text())
    cnt = lambda a, t: sum(n["t"] == t for n in P.walk(a["blocks"]))
    same = {t: (cnt(ast, t), cnt(back, t)) for t in ("Math", "Header", "CodeBlock", "Figure", "Table")}
    same["Figure"] = (same["Figure"][0], same["Figure"][1] + path.read_text().count("<figure "))   # figures with ids are written as HTML
    same["Header"] = (same["Header"][0] + bool(cited), same["Header"][1])      # citeproc adds the reference heading
    return {"path": path.name, "counts_written_vs_reparsed": same, "ok": all(a == b for a, b in same.values())}
