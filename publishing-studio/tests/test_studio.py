import json, os, shutil, sqlite3, urllib.error, urllib.request
from pathlib import Path
import pytest
from sps import claims, codeaudit, export, figures, japanese as J, latexmath as L, mathaudit as M, pandoc as P, pipeline as PL, terms as T
from sps.ingest import parse, number, refs, d2l_to_pandoc
from sps.server import serve
from sps.store import Project

BOOK = r"""# 生成模型 {#ch}

设 $x$ 为输入。见[f](#fig1){.xref}和[e](#eq1){.eqref}，参考 [@k2020]。脚注^[说明文字。]。

## 损失 {#sec}

$$L = \sum_{i=1}^n x_i$$

[$$y = 2x$$]{#eq1 .eq}

![网络结构](net.png){#fig1}

| a | b |
|---|---|
| 1 | 2 |

: 参数表

```{.python .input}
print(1 + 1)
```
"""


@pytest.fixture
def pj(tmp_path):
    from PIL import Image
    src = tmp_path / "src"; src.mkdir(); (src / "01.md").write_text(BOOK); Image.new("RGB", (1600, 800), "white").save(src / "net.png")
    p = Project.init(tmp_path / "p", profile="jp-book", bibliography=["b.bib"])
    (tmp_path / "p/b.bib").write_text("@article{k2020, title={T}, author={A, B}, journal={J}, year={2020}}")
    (tmp_path / "p/assets.yaml").write_text("- {src: net.png, file: net.png, license: test}"); shutil.copy(src / "net.png", tmp_path / "p/net.png")
    p.import_path(src / "01.md", license="CC0"); p.src = src
    return p


def kinds(ch): 
    from collections import Counter
    return Counter(e.kind for e in ch.elements)


# ---- ingestion
def test_markdown_structure(pj):
    c = pj.chapters()[0]; k = kinds(c)
    assert (k["heading"], k["equation"], k["figure"], k["table"], k["code"], k["footnote"]) == (2, 2, 1, 1, 1, 1)
    x, ci, _ = refs(c); assert {t for _, t, _ in x} == {"fig1", "eq1"} and ci[0][1] == "k2020"
    n = number([c]); assert n["fig1"] == ("figure", "1.1") and n["eq1"] == ("equation", "1.1") and n["sec"] == ("section", "1.1")


@pytest.mark.parametrize("fmt,ext", [("docx", ".docx"), ("latex", ".tex")])
def test_docx_and_latex_import(pj, tmp_path, fmt, ext):
    a = pj.chapters()[0]; f = tmp_path / ("x" + ext)
    P.run(["-f", "json", "-t", fmt, "-s", "--no-highlight", "-o", f], json.dumps(a.ast), cwd=pj.src)
    k, b = kinds(a), kinds(parse(f, "c", tmp_path / "m"))
    for x in ("heading", "equation", "table", "code", "footnote"): assert b[x] == k[x], x


def test_plain_text_and_directory(tmp_path):
    d = tmp_path / "d"; d.mkdir(); (d / "a.txt").write_text("第一章 绪论\n\n正文 *不是* 强调。\n\n1.1 背景\n\n内容。"); (d / "b.md").write_text("# B\n\n文"); (d / "LICENSE.txt").write_text("x")
    p = Project.init(tmp_path / "p"); cs = p.import_path(d)
    assert len(cs) == 2 and kinds(cs[0])["heading"] == 2 and "*不是*" in cs[0].elements[1].text


def test_d2l_directives_leave_code_alone():
    s, log = d2l_to_pandoc("# T\n:label:`s`\n\n见 :numref:`s`。\n\n```\n:label:`x`\n```\n")
    assert "{#s}" in s and "[s](#s){.xref}" in s and ":label:`x`" in s


def test_padded_math_pairs_correctly(tmp_path):
    f = tmp_path / "a.md"; f.write_text("# T\n\n用 $ x $ 和 $z$ 表示。"); e = parse(f, "c", tmp_path).elements[1]
    assert e.md == "用 $x$ 和 $z$ 表示。"


def test_ids_survive_edits_and_original_is_untouched(pj):
    before = {e.text: e.eid for e in pj.chapters()[0].elements}
    f = pj.src / "01.md"; f.write_text(BOOK.replace("## 损失", "新增一段说明文字。\n\n## 损失")); pj.import_path(f)
    c = pj.chapters()[0]; after = {e.text: e.eid for e in c.elements}
    assert all(after[t] == i for t, i in before.items()) and after["新增一段说明文字。"] not in before.values()
    assert pj.chapter("ch01", 1).elements[0].text == "生成模型" and c.provenance["seq"] == 2
    for v in (1, 2):
        o = pj.root / pj.chapter("ch01", v).provenance["original_copy"]; assert oct(o.stat().st_mode)[-3:] == "444"


# ---- mathematics
def md(tmp_path, s): f = tmp_path / "m.md"; f.write_text("# T\n\n" + s); return M.audit(parse(f, "c", tmp_path), tmp_path / "v")["checks"]
def status(cs, rule): return {c["status"] for c in cs if c["rule"] == rule}


def test_diffusion_variance(tmp_path):
    s = r"$q(x_t|x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t} x_{t-1}, \beta_t I)$ $q(x_t|x_0) = \mathcal{N}(x_t; \sqrt{\bar{\alpha}_t} x_0, %s I)$"
    assert status(md(tmp_path, s % r"(1-\bar{\alpha}_t)"), "gaussian-chain") == {"verified"}
    assert "contradicted" in status(md(tmp_path, s % r"\sqrt{1-\bar{\alpha}_t}"), "gaussian-chain")


def test_chain_reports_the_assumption(tmp_path):
    cs = [c for c in md(tmp_path, r"$$\sum_{j=1}^q y_j \log \sum_{k=1}^q \exp(o_k) = \log \sum_{k=1}^q \exp(o_k)$$") if c["rule"] == "derivation-step"]
    assert cs[0]["status"] == "verified_with_assumption" and cs[0]["assumption"] == ["y"]


def test_free_index_and_multi_index(tmp_path):
    assert status(md(tmp_path, r"$$a_t = \prod_{i=1}^T b_i$$"), "free-index") == {"contradicted"}
    assert not status(md(tmp_path, r"$$g_i = \sum_k \sum_j g_{ijk}$$"), "free-index")


def test_shapes(tmp_path):
    s = r"$\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W} \in \mathbb{R}^{%s}$" "\n\n" r"$$\mathbf{O} = \mathbf{X} \mathbf{W}$$"
    assert status(md(tmp_path, s % r"d \times q"), "shape") == {"verified"} and status(md(tmp_path, s % r"q \times d"), "shape-mismatch") == {"contradicted"}


def test_unsupported_math_is_never_a_pass(tmp_path):
    cs = [c for c in md(tmp_path, r"$$\int_0^1 f(x) dx = \oint g$$") if c["rule"] == "derivation-step"]
    assert cs and all(c["status"] == "not_checked" for c in cs)


# ---- code
def cells(tmp_path, *src):
    f = tmp_path / "c.md"; f.write_text("# T\n\n" + "\n\n".join(f"```python\n{s}\n```" for s in src)); return parse(f, "c", tmp_path)


def test_unexecuted_code_is_marked(tmp_path):
    r = codeaudit.audit(cells(tmp_path, "print(np.zeros(2))"), {})["c.code.0001"]
    assert r["status"] == "not_executed" and r["static"][0]["rule"] == "undefined-name"


def test_question_mark_comment_is_kept(): assert "loss = 1" in codeaudit.clean_cell("loss = 1 # is this x?")[0].split("pass")[0]


@pytest.mark.skipif(not shutil.which("bwrap"), reason="needs bubblewrap")
def test_sandbox_blocks_network_and_home(tmp_path):
    secret = Path.home() / ".sps-test"; secret.write_text("s")
    try:
        r = codeaudit.audit(cells(tmp_path, "x = 1 + 1\nx", "import socket\nsocket.create_connection(('1.1.1.1', 53), 3)", f"open({str(secret)!r}).read()", "while True: pass"), {"python": "/usr/bin/python3", "cell_timeout": 3})
    finally: secret.unlink()
    s = [v["status"] for v in r.values()]; assert s == ["passed_no_expected_output", "failed", "failed", "timeout"], r


def test_output_comparison():
    e = [{"type": "stream", "text": "loss 0.50\n"}]
    assert codeaudit.compare(e, "", "loss 0.50", False)[0] is True and codeaudit.compare(e, "", "loss 0.90", False)[0] is False and codeaudit.compare(e, "", "loss 0.90", True)[0] is None


# ---- terminology, claims, Japanese
def test_term_approval_is_human_and_persistent(pj, tmp_path):
    f = tmp_path / "t.yaml"; f.write_text("- {id: enc, zh: 编码器, ja: エンコーダ, ja_alt: [符号化器], en: encoder, status: approved}\n- {id: ae, zh: 自编码器, zh_alt: [自动编码器], ja: オートエンコーダ, en: autoencoder}")
    T.load(pj, f); assert T.all_terms(pj)["enc"]["status"] == "proposed"
    with pytest.raises(PermissionError): T.add(pj, "enc", {"status": "approved"}, "bot", "automation")
    T.approve(pj, "enc", "Editor", ja="符号化器"); T.load(pj, f); t = T.all_terms(pj)
    assert t["enc"]["ja"] == "符号化器" and "エンコーダ" in t["enc"]["ja_alt"]
    assert [i for _, i, _ in T.matcher(t, "zh")("自动编码器与编码器")] == ["ae", "enc"]
    assert T.check_pair(t, "编码器", "エンコーダ")[0]["rule"] == "term-variant"


def test_citation_without_source_is_not_verified(pj):
    r = claims.audit_citations(pj.chapters()[0], claims.parse_bib((pj.root / "b.bib").read_text()), []); assert r[0]["status"] == "source_not_consulted"


def test_integrity_and_lint():
    r = lambda a, b: {x["rule"] for x in J.integrity(a, b)}
    assert not r("用 $x$ 表示两个值", "2 つの値を $x$ で表す") and r("共 $x$ 个", "$y$ 個") == {"integrity-math"} and r("60000 个", "50000 個") == {"integrity-numbers"}
    l = lambda s: {x["rule"] for x in J.lint(s)}
    assert "simplified-character" in l("学习する。") and "register-mix" in l("これは例です。") and not l("動的な手法である。")


def test_remote_model_host_is_refused():
    with pytest.raises(ValueError): J.LocalHTTPAdapter(url="https://example.com/v1")


# ---- changes, export, review interface
def draft_all(pj):
    f = pj.root / "d.txt"; f.write_text("%% actor: test\n" + "\n".join(f"== {e.eid}\n{e.md.replace('为', 'は')}" for e in pj.chapters()[0].elements if e.translatable)); return J.run_adapter(pj, J.FileAdapter(f))


def test_change_history_is_append_only(pj):
    draft_all(pj); c = pj.changes()[0]
    with pytest.raises(PermissionError): pj.decide(c["id"], "accept", "bot", "automation")
    pj.decide(c["id"], "revise", "Ed", proposed="改訂"); pj.decide(c["id"], "defer", "Ed"); pj.decide(c["id"], "accept", "Ed", reason="ok")
    x = pj.change(c["id"]); assert x["status"] == "accepted" and x["proposed"] == "改訂" and x["original"] == c["original"] and len(x["history"]) == 4
    for q in ("UPDATE change_event SET actor='x'", "DELETE FROM change", "DELETE FROM version"):
        with pytest.raises(sqlite3.IntegrityError): pj.db.execute(q)


def test_export_needs_approval_then_validates(pj):
    draft_all(pj); prof = PL.profile(pj)
    with pytest.raises(export.NotApproved): export.export(pj, prof)
    for c in pj.changes(): pj.decide(c["id"], "accept", "Test reviewer")
    r = export.export(pj, prof, formats=["docx", "md"]); d = r["files"]["docx"]
    assert r["segments"]["accepted"] == r["segments"]["segments"] and r["files"]["md"]["ok"]
    assert d["equations_omml"] == d["equations_expected"] == 3 and not d["dangling_internal_links"] and d["mathtype_ole_objects"] == 0
    import csv
    rows = list(csv.DictReader(open(pj.root / "output/ja/equations.csv", encoding="utf-8-sig"))); assert len(rows) == d["equations_omml"] and all(r["mathml"] for r in rows)


@pytest.mark.skipif(not shutil.which("lualatex"), reason="needs LuaLaTeX")
def test_pdf(pj):
    r = export.export(pj, PL.profile(pj), "zh", ["latex", "pdf"]); assert r["files"]["pdf"]["ok"], r


def test_audit_runs_without_code_environment(pj):
    r, f = PL.audit(pj, log=lambda *_: None); assert all(v["status"] == "not_executed" for v in r["ch01"]["code"].values()) and len({x["id"] for x in f.values()}) == len(f)
    pj.triage(next(iter(f)), "dismissed", "Ed"); assert PL.findings(pj)[0]["triage"] == "dismissed"
    from sps.report import write; assert write(pj).exists()


def test_review_interface_requires_token(pj):
    draft_all(pj); s, tok = serve(pj, 8799, block=False); cid = pj.changes()[0]["id"]
    def post(h, by="Ed"):
        q = urllib.request.Request("http://127.0.0.1:8799/api/decide", json.dumps({"id": cid, "action": "accept", "by": by}).encode(), h)
        return json.load(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(q))
    try:
        with pytest.raises(urllib.error.HTTPError): post({})
        assert "error" in post({"X-SPS": tok}, "") and post({"X-SPS": tok})["status"] == "accepted"
    finally: s.shutdown()


# ---- proofs
def test_word_proof_round_trip(tmp_path):
    import docx, zipfile
    from sps import proof as R
    (tmp_path / "m.md").write_text("# 标题\n\n第一段讲解码器的输出。\n\n方差是 $\\sqrt{v}$ 倍的噪声。\n\n第三段不改。\n\n第四段有错字。\n\n第五段待处理的内容。\n")
    p = Project.init(tmp_path / "p"); c = p.import_path(tmp_path / "m.md")[0]; ids = [e.eid for e in c.elements if e.kind == "para"]
    new = ["第一段讲编码器的输出。", "方差是 $v$ 倍的噪声。", "第三段不改。", "第四段没有错别字。", "第五段已处理的内容。"]
    f = tmp_path / "c.txt"; f.write_text("%% actor: test\n" + "".join(f"== {i}\n{t}\n!! {'query' if '三' in t else 'correction'} | 理由 | 依据\n" for i, t in zip(ids, new)))
    assert R.propose_source(p, f) == 5 and R.propose_source(p, f) == 0
    d = tmp_path / "proof.docx"; r = R.docx_proof(p, PL.profile(p), "zh", d); assert r["ok"] and r["passages_with_revisions"] == 4, r
    doc = docx.Document(str(d)); w = R.W
    def para(n): return next(a for b in doc.element.iter(w + "bookmarkStart") if b.get(w + "name") == f"CH-{n:04d}" for a in b.iterancestors() if a.tag == w + "p")
    def settle(q, accept):
        for t, keep in (("ins", accept), ("del", not accept)):
            for x in list(q.iter(w + t)):
                if keep:
                    for k in list(x):
                        for y in k.iter(w + "delText"): y.tag = w + "t"
                        x.addprevious(k)
                x.getparent().remove(x)
    settle(para(1), True); settle(para(2), True); settle(para(4), False)
    q = para(4); next(q.iter(w + "t")).text += "（编辑改写）"
    doc.save(str(d)); got = R.read_back(p, d, "Editor", "zh")
    assert got["CH-0001"] == got["CH-0002"] == "accepted" and got["CH-0003"].startswith("query") and got["CH-0004"].startswith("reworded") and got["CH-0005"] == "undecided", got
    assert p.change("CH-0002")["reviewer"] == "Editor" and p.change("CH-0005")["status"] == "pending"
    chs, _ = export.assemble(p, "zh", PL.profile(p)); txt = P.plain(chs[0].ast["blocks"])
    assert "编码器" in P.plain(chs[0].ast["blocks"][1]) and "错字" in P.plain(chs[0].ast["blocks"][4])   # accepted applied, undecided not
    assert "解码器" in p.chapters()[0].elements[1].text


@pytest.mark.skipif(not shutil.which("lualatex"), reason="needs LuaLaTeX")
def test_pdf_proof(pj, tmp_path):
    from sps import proof as R
    e = pj.chapters()[0].elements[1]; pj.propose(e.eid, e.md, e.md.replace("输入", "观测值"), "理由 √(1−ᾱ_t)", "依据", "t", "automation", "source", "correction")
    r = R.pdf_proof(pj, PL.profile(pj), "zh", tmp_path / "proof.pdf"); assert r["ok"] and (tmp_path / "proof.pdf").exists(), r


# ---- browser edition
from sps import web as B

DIFF = r"""# 扩散

每步 $q(x_t|x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t} x_{t-1}, \beta_t I)$，于是 $q(x_t|x_0) = \mathcal{N}(x_t; \sqrt{\bar{\alpha}_t} x_0, \sqrt{1-\bar{\alpha}_t} I)$，其中 $\bar{\alpha}_t = \prod_{i=1}^T \alpha_i$。

反向传到需要梯度。这是是对的,没错。见 $a*b*c$ 与 `x*y*z`。
"""


def test_browser_edition_fixes_and_offsets():
    src, chs = B.load("a.md", DIFF.encode()); r = B.check(chs, []); els = {e["id"]: e for e in B.document(chs)}
    f = {x["rule"]: x for x in r["findings"]}
    assert f["gaussian-chain"]["fix"] == [[r"\sqrt{1-\bar{\alpha}_t}", r"(1-\bar{\alpha}_t)"]] and f["free-index"]["fix"][0][1].endswith("^t") and f["typo"]["fix"] == [["反向传到", "反向传播"]] and "doubled-word" in f and "halfwidth-punctuation" in f
    for x in r["findings"]:
        e = els[x["eid"]]
        assert all(o in src[e["a"]:e["b"]] for o, _ in x["fix"] or [])
    assert "$a*b*c$" in chs[0].elements[-1].md and "`x*y*z`" in chs[0].elements[-1].md
    ok = B.check(B.load("a.md", DIFF.replace(r"\sqrt{1-\bar{\alpha}_t} I", r"(1-\bar{\alpha}_t) I").replace("^T", "^t").encode())[1], [])["findings"]
    assert not {"gaussian-chain", "free-index"} & {x["rule"] for x in ok}


def test_browser_numbering():
    r = B.check(B.load("a.txt", "第一章 绪论\n\n图1.1 结构\n\n图1.2 流程\n\n图1.2 结果\n\n如图1.3所示，效果很好。\n\n1.1 甲\n\n文字\n\n1.3 乙\n\n文字".encode())[1], [])["findings"]
    assert {"number-repeated", "number-missing", "section-number"} <= {x["rule"] for x in r}


def test_word_comments_leave_the_text_alone(tmp_path):
    import docx, io, zipfile
    d = docx.Document(); d.add_heading("第一章 绪论", 1); d.add_paragraph("反向传到需要梯度。"); d.add_table(1, 1).cell(0, 0).text = "表格"; d.add_paragraph("最后一段"); b = io.BytesIO(); d.save(b); raw = b.getvalue()
    _, chs = B.load("a.docx", raw); f = next(x for x in B.check(chs, [], word=True)["findings"] if x["rule"] == "typo"); p = next(e["p"] for e in B.document(chs) if e["id"] == f["eid"])
    one = B.annotate_docx(raw, [{"p": p, "text": "a < b\n第二行"}]); two = B.annotate_docx(one, [{"p": p, "text": "再一条"}]); x = docx.Document(io.BytesIO(two))
    assert [q.text for q in x.paragraphs] == [q.text for q in d.paragraphs]
    c = zipfile.ZipFile(io.BytesIO(two)).read("word/comments.xml").decode(); assert c.count("<w:comment ") == 2 and 'w:id="1"' in c
    m = next(q for q in x.paragraphs if "反向传到" in q.text)._p.xml; assert "commentRangeStart" in m and m.count("commentReference") == 2


def test_own_terms_always_apply_and_win():
    T_ = [{"id": "s", "en": "sampling", "zh": "采样", "zh_alt": ["抽样"], "ja": "", "ja_alt": []}]
    r = B.check(B.load("a.md", "# 甲\n\n先取样，用 DM 模型和 ADM。见 $DM$。\n\n采样与抽样。".encode())[1], T_, [[["取样", "采样"], "抽样"], [["DM"], "扩散模型"]])["findings"]
    assert {tuple(x["fix"][0]) for x in r if x["rule"] == "own-term"} == {("取样", "抽样"), ("采样", "抽样"), ("DM", "扩散模型")} and not any(x["rule"] == "term-inconsistency" for x in r)


def test_formulas_read_from_a_pdf_page_are_checked():
    s = "3.7 损坏过程\n\n$$q(\\mathbf{x}_{t}|\\mathbf{x}_{t-1})=\\mathcal{N}(\\mathbf{x}_{t};\\sqrt{1-\\beta_{t}}\\mathbf{x}_{t-1},\\beta_{t}\\mathbf{I})$$\n\n我们用另一个公式：\n\n$$q(\\mathbf{x}_{t}|\\mathbf{x}_{0})=\\mathcal{N}(\\mathbf{x}_{t};\\sqrt{\\bar{\\alpha}_{t}}\\mathbf{x}_{0},\\sqrt{(1-\\bar{\\alpha}_{t})}\\mathbf{I})$$\n\n$$\\bar{\\alpha}_{t}=\\prod_{i=1}^{T}\\alpha_{i}$$\n\n⟦pic:3⟧\n\n效果会是什么样子？\n"
    _, chs = B.load("a.pdftext", s.encode()); els = [e for c in chs for e in c.elements]
    assert sum(e.kind == "equation" for e in els) == 3 and any(e.md == "⟦pic:3⟧" for e in els)
    assert {"gaussian-chain", "free-index"} <= {x["rule"] for x in B.check(chs, [], pdf=True)["findings"]}
