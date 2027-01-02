"""Autonomous Research: from a question to evidence, gaps and a testable plan."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

from engine.analyze import analyze
from engine import sources
from engine.errors import SearchError as ArxivError
from engine.export import load_project
from engine.query import extract_concepts, format_concepts, has_cjk, parse_concepts
from engine.retrieve import retrieve
from ui import views
from ui.common import CSS, cached_citations, clock, decide, embedder, error_text, forget_answers, live, live_search, rich, secret, t, where

st.set_page_config(page_title="Autonomous Research", page_icon="🔎", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)

EXAMPLES = Path(__file__).with_name("examples")
S = st.session_state
for name, value in {"lang": "中文", "question": "", "concepts": "", "k": 30, "result": None, "log": None, "starred": set(), "notes": {},
                    "counts": {}, "brief": "", "plan": "", "view": "read", "hypothesis": "", "origin": "", "scans": {}, "scan": None, "asked_at": None, "checked": {},
                    "searched": None, "source": "arxiv", "library": "Auto", "weighed": {}}.items():
    S.setdefault(name, value)
# Streamlit drops the value of any widget that is not on screen; writing it back keeps the other views' inputs.
for name in ("hypothesis", "arm_a", "arm_b", "metric", "better", "effect", "runs_a", "runs_b"):
    if name in S:
        S[name] = S[name]

if "booted" not in S:  # links such as ?lang=en&q=...
    S.booted = True
    if st.query_params.get("lang") == "en":
        S.lang = "English"
    if st.query_params.get("q"):
        S.question = st.query_params["q"][:500]
        S.concepts = st.query_params.get("c", "")[:300] or format_concepts(extract_concepts(S.question))


def on_question() -> None:
    S.concepts = format_concepts(extract_concepts(S.question))


def show(result, origin: str, log=None, starred=(), notes=None) -> None:
    S.update(result=result, origin=origin, log=log, starred=set(starred), notes=dict(notes or {}), counts={}, brief="", plan="",
             view="read", more=10, scans={}, scan=None, searched=None, hypothesis="", scope="all", group=0, checked={})
    S.pop("problem", None)
    for key in [k for k in S if str(k).startswith(("star_", "note_"))]:
        del S[key]


def open_project(raw: bytes, origin: str) -> None:
    d = load_project(raw)
    S.pending = (d["question"], format_concepts(d["concepts"]), d["k"])
    with st.spinner(t("正在读摘要并分组…", "Reading and grouping the abstracts…")):
        show(analyze(d["question"], d["concepts"], d["papers"], embedder(), k=d["k"]), origin or d["saved"], None, d["starred"], d["notes"])


def restart() -> None:
    show(None, "")
    S.pending = ("", "", 30)
    st.query_params.clear()


if "pending" in S:  # fill the form before its widgets exist
    S.question, S.concepts, S.k = S.pop("pending")

head, switch = st.columns([0.68, 0.32], vertical_alignment="center")
head.title("Autonomous Research", anchor=False)
switch.segmented_control("Language", ["中文", "English"], key="lang", required=True, label_visibility="collapsed")
# Once there are results they come first; the form folds away above them.
if S.result is None:
    st.markdown(t("写下一个研究问题。这里会从 arXiv 或 Europe PMC 找论文，标出作者说了什么、承认什么没解决，再帮你把下一步变成能跑的实验。",
                  "Write a research question. This finds papers on arXiv or Europe PMC, marks what the authors say and what they admit "
                  "is unsolved, and helps turn the next step into an experiment you can run."))
    form = st.container()
else:
    form = st.expander(t("改一改问题，重新检索", "Change the question and search again"))
with form:
    st.text_area(t("研究问题", "Research question"), key="question", on_change=on_question, height=90,
                 placeholder=t("例如：检索增强能减少大语言模型的幻觉吗？", "For example: does retrieval reduce hallucination in language models?"))
    st.text_input(t("检索概念（英文，逗号分隔，同义词用 | 连接）", "Concepts to search (commas between ideas, | between synonyms)"), key="concepts",
                  placeholder="retrieval augmented generation | RAG, hallucination")
    if S.question and has_cjk(S.question) and not S.concepts.strip():
        st.warning(t("没认出对应的英文术语。这些文献库以英文为主，请在上面用英文写两三个关键概念。",
                     "No English terms were recognised. Please type two or three key concepts in English above."))

    with st.expander(t("更多选项", "More options")):
        # The options are the same words in both languages, so switching language cannot strand the stored choice.
        st.radio(t("文献库", "Library"), ["Auto", "arXiv", "Europe PMC"], key="library", horizontal=True)
        st.caption(t("arXiv 收物理、数学、计算机、统计；Europe PMC 收医学、生物、化学。自动会先问两边哪个收得多。",
                     "arXiv holds physics, maths, computing and statistics; Europe PMC holds medicine, biology and chemistry. "
                     "Automatic asks both which holds more."))
        cats = st.multiselect(t("限定学科（只对 arXiv 有效，不选就是全部）", "Limit to fields (arXiv only; none means all)"),
                              ["cs.LG", "cs.CL", "cs.CV", "cs.AI", "cs.RO", "stat.ML", "math", "physics", "q-bio", "q-fin", "econ", "eess", "astro-ph",
                               "cond-mat", "quant-ph"], key="cats", placeholder=t("全部学科", "All fields"))
        this_year = datetime.now(timezone.utc).year
        since = st.select_slider(t("最早年份", "Published since"), ["all"] + list(range(2000, this_year + 1)), value="all", key="since",
                                 format_func=lambda v: t("不限", "Any year") if v == "all" else str(v))
        st.slider(t("选出多少篇细读", "Papers to select"), 10, 60, key="k", step=5)

    # Never disabled: on a phone the text is only sent when the tap on this button ends the editing.
    go = st.button(t("找论文", "Find papers"), type="primary")
if S.pop("again", False):  # asked for from the results below
    forget_answers()
    go = True
if go:
    wanted = parse_concepts(S.concepts) or extract_concepts(S.question)
    if not wanted and has_cjk(S.question):
        pass  # the form already asks for English terms
    elif not wanted:
        st.warning(t("先写下研究问题，或者直接填一个英文概念。", "Write a question first, or type a concept."))
    else:
        scope = [c + ".*" if "." not in c and c in {"math", "physics", "q-bio", "q-fin", "econ", "eess", "astro-ph", "cond-mat"} else c for c in cats]
        try:
            S.asked_at = None
            with st.status(t("正在检索…", "Searching…"), expanded=True) as status:
                note = st.empty()
                if S.library == "Auto":
                    note.markdown(t("正在比较 arXiv 与 Europe PMC 哪边论文更多…", "Checking which of arXiv and Europe PMC holds more…"))
                    src = decide(wanted)
                else:
                    src = live({"arXiv": "arxiv", "Europe PMC": "europepmc"}[S.library])
                S.source = src.key
                here = where()
                status.update(label=t(f"正在检索 {here}…", f"Searching {here}…"))
                got = retrieve(wanted, scope, None if since == "all" else since, search=src, progress=lambda i, n: note.markdown(
                    t(f"在 {here} 第 {i + 1} 次检索，共 {n} 次。", f"Search {i + 1} of {n} on {here}.")))
                if got.papers:
                    note.markdown(t(f"取回 {len(got.papers)} 篇，正在读摘要并分组…", f"{len(got.papers)} papers retrieved. Reading and grouping…"))
                    found = analyze(S.question.strip() or format_concepts(got.concepts), got.concepts, got.papers, embedder(), k=S.k,
                                    background=src.key)
                    # Europe PMC reports its own citation counts; only arXiv ids mean anything to Semantic Scholar.
                    if src.key == "arxiv":
                        try:
                            cites = cached_citations(tuple(it.paper.arxiv_id for it in found.items), secret("S2_API_KEY"))
                            for it in found.items:
                                it.paper.citations = cites.get(it.paper.arxiv_id)
                        except LookupError:
                            pass
                    asked = S.asked_at
                    show(found, "", got)
                    S.searched = asked
                    st.query_params.update({"q": found.question[:500], "c": format_concepts(wanted)[:300], "lang": "zh" if S.lang == "中文" else "en"})
                else:
                    S.result = None
                status.update(label=t("完成", "Done"), state="complete", expanded=False)
            if got.papers:
                st.rerun()
            else:
                st.warning(t("一篇都没找到。减少概念、换常见说法，或放宽学科和年份。",
                             "No papers matched. Use fewer concepts, more common wording, or wider fields and years."))
        except ArxivError as exc:
            st.error(error_text(exc.kind))

result = S.result
if result is None or not result.items:
    st.subheader(t("先看一个现成的例子", "Or open a finished example"), anchor=False)
    names = {"rag-hallucination": t("检索增强能减少大模型的幻觉吗？", "Does retrieval reduce hallucination in LLMs?"),
             "protein-gnn": t("用图神经网络预测蛋白质结构", "Graph neural networks for protein structure"),
             "flow-matching": t("流匹配与扩散模型：小批量下谁更稳？", "Flow matching vs diffusion at small batch sizes")}
    for stem, label in names.items():
        if st.button(label, key=f"ex_{stem}", width="stretch"):
            open_project((EXAMPLES / f"{stem}.json").read_bytes(), "example")
            st.rerun()
    upload = st.file_uploader(t("或继续上次的研究：打开项目文件 (.json)", "Or continue earlier work: open a project file (.json)"), type="json")
    if upload is not None:
        try:
            open_project(upload.getvalue(), "")
        except ValueError:
            st.error(t("这不是本应用导出的项目文件。", "This is not a project file exported from this app."))
        else:
            st.rerun()
    st.stop()

st.divider()
st.header(rich(result.question), anchor=False)
parts = [t(f"取回 {len(result.pool)} 篇，选出最值得看的 {len(result.items)} 篇，分成 {len(result.clusters)} 组。",
           f"{len(result.pool)} papers retrieved, {len(result.items)} selected, in {len(result.clusters)} groups.")]
if S.origin:
    parts.append(t("这是示例，论文截至 2026 年 10 月；“方向”一栏仍会实时查询。", "An example with papers up to October 2026; Directions still queries live.")
                 if S.origin == "example" else t(f"项目保存于 {S.origin}。", f"Project saved {S.origin}."))
if S.searched:
    day = S.searched.date().isoformat()
    newest = max((p.asof(day) for p in result.pool), default="") or max(p.published for p in result.pool)
    parts.append(t(f"检索于 {clock(S.searched)}，最新一篇 {newest}。", f"Searched {clock(S.searched)}; newest paper {newest}."))
if result.embedder == "TF-IDF":
    parts.append(t("语义模型没能加载，这次按词语重合排序，结果会粗糙一些。", "The semantic model did not load, so papers are ranked by shared words, which is rougher."))
st.markdown(" ".join(parts))


def search_again() -> None:
    S.again = True


_where = where()
st.button(t(f"用 {_where} 现在的数据重搜", f"Search {_where} again now"), on_click=search_again, type="tertiary")
if S.log:
    if S.log.failed:
        st.warning(t("有些检索没有成功，结果可能不全。过几分钟再搜一次会更完整。", "Some searches failed, so results may be incomplete. Searching again later may fill them in."))
    if S.log.relaxed:
        st.info(t("原来的概念太具体，几乎没有结果，已自动放宽为更短的词组。", "The original concepts matched almost nothing, so they were widened to shorter phrases."))
    with st.expander(t("这次检索了什么", "What was searched")):
        for query, total in S.log.log:
            st.code(query, language=None, wrap_lines=True)
            st.caption(t(f"{_where} 共 {total:,} 篇", f"{total:,} on {_where}"))

labels = {"read": t("论文", "Papers"), "map": t("地图", "Map"), "evidence": t("证据", "Evidence"), "gaps": t("方向", "Directions"),
          "test": t("实验", "Test"), "report": t("导出", "Export")}
view = st.segmented_control(t("视图", "View"), list(labels), format_func=labels.get, key="view", required=True, label_visibility="collapsed")
today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
{"read": views.reading, "map": views.landscape, "evidence": views.evidence, "gaps": views.directions, "test": views.experiment,
 "report": lambda r: views.report(r, today)}[view](result)

st.divider()
st.button(t("换一个问题", "Start over"), on_click=restart)
credit = t(sources.get(S.source).credit_zh, sources.get(S.source).credit_en)
if S.source == "arxiv" and any(it.paper.citations is not None for it in result.items):
    credit += t(" 被引数来自 [Semantic Scholar](https://www.semanticscholar.org/?utm_source=api)。",
                " Citation counts from [Semantic Scholar](https://www.semanticscholar.org/?utm_source=api).")
st.caption(credit)
