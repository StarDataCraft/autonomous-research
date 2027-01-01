"""The six views of a finished search."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from engine import export, gaps, llm, stats
from engine.analyze import second_cluster, top_bridges
from engine.arxiv import ArxivError
from engine.models import Result
from engine.query import pair_query
from engine.report import lead_text, markdown

from .common import cached_search, cite_link, embedder, error_text, group_name, highlight, legend, paper_card, plain, rich, secret, t, zh


def _palette() -> dict:
    dark = False
    try:
        dark = st.context.theme.type == "dark"
    except Exception:
        pass
    return {"on": "#338ced", "off": "#5A6472", "ink": "#E8ECF2", "grid": "#323A46", "bg": "#161A20"} if dark else \
        {"on": "#257de0", "off": "#B4BDC9", "ink": "#1B2330", "grid": "#E3E8EE", "bg": "#FFFFFF"}


def _style(chart: alt.Chart, height: int) -> alt.Chart:
    c = _palette()
    return (chart.properties(height=height, width="container").configure_view(strokeWidth=0)
            .configure_axis(labelColor=c["ink"], titleColor=c["ink"], gridColor=c["grid"], domainColor=c["grid"], tickColor=c["grid"],
                            labelFontSize=12, titleFontSize=12, titleFontWeight="normal"))


# ---------------------------------------------------------------- reading list

def reading(result: Result) -> None:
    legend()
    a, b = st.columns(2)
    order = a.selectbox(t("排序", "Sort by"), ["rel", "new", "cite"], key="order", format_func={
        "rel": t("最相关", "Most relevant"), "new": t("最新", "Newest"), "cite": t("被引最多", "Most cited")}.get)
    options = ["all", "star"] + [c.id for c in result.clusters]
    names = {"all": t("全部", "All papers"), "star": t("只看收藏", "Starred only"), **{c.id: group_name(c) for c in result.clusters}}
    only = b.selectbox(t("范围", "Show"), options, key="scope", format_func=names.get)
    items = [it for it in result.items if only == "all" or it.cluster == only
             or only == "star" and it.paper.arxiv_id in st.session_state.starred]
    if order == "new":
        items.sort(key=lambda it: it.paper.published, reverse=True)
    elif order == "cite":
        if all(it.paper.citations is None for it in items):
            st.caption(t("这次没有取到被引数，先按相关度排列。", "No citation counts were available, so this stays in relevance order."))
        items.sort(key=lambda it: -(it.paper.citations if it.paper.citations is not None else -1))
    if not items:
        st.info(t("还没有收藏。点标题右边的 ☆ 就能加进来。", "Nothing starred yet. Use the ☆ beside a title to add a paper."))
        return
    shown = items[: st.session_state.get("more", 10)]
    for it in shown:
        with st.container(border=False):
            paper_card(result, it, "read")
        st.divider()
    if len(items) > len(shown) and st.button(t(f"再看 {min(10, len(items) - len(shown))} 篇", f"Show {min(10, len(items) - len(shown))} more")):
        st.session_state.more = len(shown) + 10
        st.rerun()


# ---------------------------------------------------------------- map

def landscape(result: Result) -> None:
    c = _palette()
    names = {k.id: group_name(k) for k in result.clusters}
    st.markdown(t("每个点是一篇论文，离得近表示摘要内容相似。选一组看它的位置。",
                  "Each dot is a paper. Dots close together have similar abstracts. Pick a group to see where it sits."))
    pick = st.pills(t("分组", "Group"), list(names), format_func=names.get, default=0, key="group", label_visibility="collapsed")
    frame = pd.DataFrame([{"x": it.x, "y": it.y, "n": str(it.n), "title": plain(it.paper.title), "year": it.paper.year,
                           "group": names[it.cluster], "on": it.cluster == pick} for it in result.items])
    base = alt.Chart(frame).encode(x=alt.X("x:Q", axis=None, scale=alt.Scale(padding=18)), y=alt.Y("y:Q", axis=None, scale=alt.Scale(padding=18)))
    tip = [alt.Tooltip("title:N", title=t("论文", "Paper")), alt.Tooltip("year:O", title=t("年份", "Year")),
           alt.Tooltip("group:N", title=t("分组", "Group"))]
    dots = base.mark_circle(size=130, stroke=c["bg"], strokeWidth=2, opacity=1).encode(
        color=alt.condition("datum.on", alt.value(c["on"]), alt.value(c["off"])), tooltip=tip)
    text = base.transform_filter("datum.on").mark_text(dy=-13, fontSize=12, color=c["ink"]).encode(text="n:N", tooltip=tip)
    st.altair_chart(_style(dots + text, 340), theme=None)
    chosen = next((k for k in result.clusters if k.id == pick), None)
    if chosen:
        st.subheader(group_name(chosen))
        st.markdown("\n".join(f"- {cite_link(result.item(n))}" + (t("　代表论文", " (most typical)") if n == chosen.representative else "")
                              for n in chosen.members))

    bridges = top_bridges(result, 4)
    if bridges:
        st.subheader(t("夹在两组之间的论文", "Papers between two groups"))
        st.caption(t("它们与另一组的距离，几乎和自己组一样近。想把两条思路接起来，可以从这里读起。",
                     "These sit almost as close to another group as to their own. Start here to connect two lines of work."))
        for it in bridges:
            other = second_cluster(result, it)
            st.markdown(f"- {cite_link(it)}  \n  {rich(names[it.cluster])} ↔ {rich(names[other])}")

    years = gaps.by_year(result.pool)
    if len(years) > 1:
        st.subheader(t("取回论文的年份", "Papers retrieved, by year"))
        data = pd.DataFrame(years, columns=["year", "papers"])
        bars = alt.Chart(data).mark_bar(color=c["on"], cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=min(22, 260 // len(years))).encode(
            x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True)),
            y=alt.Y("papers:Q", title=t("篇数", "Papers"), axis=alt.Axis(tickMinStep=1, tickCount=4)),
            tooltip=[alt.Tooltip("year:O", title=t("年份", "Year")), alt.Tooltip("papers:Q", title=t("篇数", "Papers"))])
        st.altair_chart(_style(bars, 190), theme=None)
        st.caption(t("只统计这次取回的论文，不代表整个领域的发文量。", "Counts only the papers retrieved here, not the whole field."))


# ---------------------------------------------------------------- evidence

def evidence(result: Result) -> None:
    kinds = {"problem": t("指出的问题", "Problems"), "open": t("悬而未决", "Open questions"), "number": t("报告的数字", "Numbers"),
             "claim": t("结论与做法", "Claims")}
    counts = {k: len(gaps.tagged(result, k)) for k in kinds}
    kind = st.segmented_control(t("看哪类句子", "Sentence type"), list(kinds), format_func=lambda k: f"{kinds[k]} {counts[k]}",
                                default="problem", key="kind", label_visibility="collapsed") or "problem"
    st.caption({
        "problem": t("摘要里的“问题”多数在说前人工作的不足，不一定是这篇论文自己的缺陷。",
                     "Problems in abstracts mostly describe earlier work, not flaws in the paper itself."),
        "open": t("作者明说还不清楚、还没人研究的事。写作时成立，现在未必。",
                  "Things authors say are unclear or unstudied. True when written, perhaps not now."),
        "number": t("数据集和指标各不相同，数字之间不能直接比较。", "Datasets and metrics differ, so these numbers are not directly comparable."),
        "claim": t("作者自己的说法，没有经过核实。", "The authors' own statements, not verified here."),
    }[kind])
    word = st.text_input(t("筛选", "Filter"), placeholder=t("输入英文词，例如 latency", "Type a word, for example latency"), key="word").strip().lower()
    any_row = False
    for c in result.clusters:
        rows = [(result.item(n), s) for n in c.members for s in result.item(n).sentences
                if kind in s.tags and (not word or word in s.text.lower() or word in result.item(n).paper.title.lower())]
        if not rows:
            continue
        any_row = True
        st.subheader(group_name(c))
        for it, s in rows[:12]:
            st.markdown(f'{highlight(s)}  \n<span class="meta">{cite_link(it)}</span>', unsafe_allow_html=True)
        if len(rows) > 12:
            with st.expander(t(f"另外 {len(rows) - 12} 句", f"{len(rows) - 12} more")):
                for it, s in rows[12:]:
                    st.markdown(f'{highlight(s)}  \n<span class="meta">{cite_link(it)}</span>', unsafe_allow_html=True)
    if not any_row:
        st.info(t("没有符合的句子。换个筛选词，或看另一类。", "No matching sentences. Try another word or another type."))


# ---------------------------------------------------------------- gaps

def _use_lead(text: str) -> None:
    st.session_state.hypothesis = text
    st.session_state.view = "test"


def cached_leads(result: Result):
    key = id(result)
    if st.session_state.get("leads_for") != key:
        with st.spinner(t("正在比对各篇论文的说法…", "Comparing what the papers say…")):
            st.session_state.leads, st.session_state.leads_for = gaps.leads(result, embedder()), key
    return st.session_state.leads


def openings(result: Result) -> None:
    found = cached_leads(result)
    st.markdown(t("这些是线索，不是结论。每条都写了先查什么，能最快排除它。",
                  "These are leads, not conclusions. Each says what to check first to rule it out quickly."))
    if not found:
        st.info(t("这批论文里没有找到像样的线索。把概念写得更具体，或多取几篇再试。",
                  "No usable leads in this set. Try more specific concepts or a larger selection."))
    for i, lead in enumerate(found):
        head, check = lead_text(result, lead, zh())
        with st.container(border=True):
            st.markdown(f"**{rich(head)}**")
            for n, quote in lead.quotes:
                s = next(x for x in result.item(n).sentences if x.text == quote)
                st.markdown(f'{highlight(s)}  \n<span class="meta">{cite_link(result.item(n))}</span>', unsafe_allow_html=True)
            if lead.kind == "pair":
                st.markdown("\n".join(f"- {cite_link(result.item(n))}" for n in lead.cites))
            st.markdown(t("先查：", "Check first: ") + rich(check))
            seed = lead.quotes[0][1] if lead.quotes else head
            st.button(t("拿去设计实验", "Design a test for this"), key=f"lead_{i}", on_click=_use_lead, args=(plain(seed),))

    single, pairs = gaps.coverage(result)
    if not pairs:
        return
    st.subheader(t("概念两两组合，各有多少论文", "How many papers cover each pair of concepts"))
    counts = st.session_state.counts
    table = [t("| 组合 | 本次取回 | arXiv 全库 |", "| Pair | Retrieved here | All of arXiv |"), "|---|---:|---:|"]
    for p in pairs:
        total = counts.get(pair_query(result.concepts[p.a], result.concepts[p.b]))
        table.append(f"| {result.concepts[p.a][0]} × {result.concepts[p.b][0]} | {p.both} | {'' if total is None else f'{total:,}'} |")
    st.markdown("\n".join(table))
    missing = [q for p in pairs if (q := pair_query(result.concepts[p.a], result.concepts[p.b])) not in counts]
    if missing and st.button(t(f"去 arXiv 查全库篇数（约 {len(missing) * 4} 秒）", f"Count across all of arXiv (about {len(missing) * 4} s)")):
        bar = st.progress(0.0)
        for i, q in enumerate(missing):
            try:
                counts[q] = cached_search(q, 1)[1]
            except ArxivError as exc:
                st.warning(error_text(exc.kind))
                break
            bar.progress((i + 1) / len(missing))
        else:
            st.rerun()
    st.caption(t("“同时提到”指在标题或摘要里出现。数字小可能是真的没人做，也可能是换了说法，或者这个组合本来就没有意义。",
                 "Counts mentions in titles and abstracts. A small number can mean a real gap, different wording, or a pairing that makes no sense."))


# ---------------------------------------------------------------- experiment

def experiment(result: Result) -> None:
    st.markdown(t("先写清楚什么结果算支持、什么结果算推翻，再去跑实验。", "Decide what would count for and against the idea before running anything."))
    st.text_area(t("要检验的说法", "Claim to test"), key="hypothesis", height=100,
                 placeholder=t("例如：批大小为 8 时，方法 B 的梯度方差比方法 A 低至少 10%。",
                               "For example: at batch size 8, method B has at least 10% lower gradient variance than method A."))
    a, b = st.columns(2)
    a.text_input(t("方法 A（对照）", "Method A (baseline)"), key="arm_a")
    b.text_input(t("方法 B（新方法）", "Method B (new)"), key="arm_b")
    a, b = st.columns(2)
    a.text_input(t("主要指标，只选一个", "One primary metric"), key="metric", placeholder="FID")
    better = b.radio(t("指标方向", "Direction"), ["high", "low"], key="better", horizontal=True,
                     format_func={"high": t("越高越好", "Higher is better"), "low": t("越低越好", "Lower is better")}.get)
    a, b = st.columns(2)
    effect = a.number_input(t("至少差多少才有意义", "Smallest difference that matters"), min_value=0.0, value=None, step=0.1, format="%.4g", key="effect",
                            placeholder="0.5") or 0.0
    sd = b.number_input(t("不同随机种子间的标准差（估计）", "Spread between seeds (SD, estimated)"), min_value=0.0, value=None, step=0.1,
                        format="%.4g", key="sd", placeholder="0.4") or 0.0
    name_a, name_b = st.session_state.arm_a or "A", st.session_state.arm_b or "B"
    need = None
    if effect > 0 and sd > 0:
        need = stats.runs_needed(effect, sd)
        if need is None:
            st.warning(t("差异相对波动太小，每组跑 2000 次也不够。换一个波动更小的指标，或放宽要检验的差异。",
                         "The difference is too small next to the spread: even 2,000 runs per arm fall short. Use a steadier metric or a larger difference."))
        else:
            at3 = stats.power(effect, sd, 3)
            st.markdown(t(f"**每组至少跑 {need} 次**，这样如果真实差异就是 {effect:g}，有八成机会检测出来。常见的每组 3 次只有 {at3:.0%} 的机会。",
                          f"**Run each arm at least {need} times.** If the true difference is {effect:g}, that gives an 80% chance of detecting it. "
                          f"The usual 3 runs per arm give {at3:.0%}."))
            top = max(10, min(need * 2, 400))
            xs = sorted({max(2, round(2 + (top - 2) * i / 40)) for i in range(41)} | {need})
            curve = pd.DataFrame({"n": xs, "p": [stats.power(effect, sd, n) for n in xs]})
            c = _palette()
            base = alt.Chart(curve).encode(x=alt.X("n:Q", title=t("每组运行次数", "Runs per arm"), axis=alt.Axis(tickMinStep=1, grid=False)),
                                           y=alt.Y("p:Q", title=t("检测出差异的机会", "Chance of detecting it"), scale=alt.Scale(domain=[0, 1]),
                                                   axis=alt.Axis(format="%", tickCount=5)),
                                           tooltip=[alt.Tooltip("n:Q", title=t("次数", "Runs")), alt.Tooltip("p:Q", format=".0%", title=t("机会", "Chance"))])
            point = base.transform_filter(alt.datum.n == need)
            st.altair_chart(_style(base.mark_line(strokeWidth=2, color=c["on"]) + base.mark_circle(size=200, opacity=0)
                                   + point.mark_circle(size=110, color=c["on"], stroke=c["bg"], strokeWidth=2, opacity=1)
                                   + point.mark_text(dy=-14, color=c["ink"], fontSize=12).encode(text="n:Q"), 200), theme=None)
    st.caption(t("按双侧 t 检验计算，显著性 0.05，假设两组波动相同。标准差最好来自你自己的试跑。",
                 "Two-sided t-test at 0.05, assuming equal spread in both arms. Take the SD from a pilot of your own if you can."))

    st.subheader(t("跑完以后，把结果贴进来", "Paste the results when you have them"))
    a, b = st.columns(2)
    raw_a = a.text_area(f"{name_a}", key="runs_a", height=90, placeholder="12.1, 12.4, 11.9")
    raw_b = b.text_area(f"{name_b} ", key="runs_b", height=90, placeholder="11.2, 11.5, 11.0")
    verdict = None
    if raw_a.strip() and raw_b.strip():
        try:
            verdict = stats.judge(stats.parse_numbers(raw_a), stats.parse_numbers(raw_b), effect, better == "high")
        except ValueError:
            st.error(t("每组至少要两个数字，用逗号或空格隔开，不要带单位。", "Enter at least two numbers per arm, separated by commas or spaces, without units."))
    if verdict:
        v = verdict
        span = t(f"{name_b} 比 {name_a} 好 {v.gain:.4g}，95% 区间 {v.low:.4g} 到 {v.high:.4g}（负数表示更差）。",
                 f"{name_b} beats {name_a} by {v.gain:.4g}, 95% interval {v.low:.4g} to {v.high:.4g} (negative means worse).")
        words = {
            "supported": (st.success, t("支持：整个区间都达到了你定的门槛。", "Supported: the whole interval clears your threshold.")),
            "against": (st.error, t("推翻：B 更差。", "Against: B is worse.")),
            "too_small": (st.warning, t("即使有差异，也小于你定的门槛。", "Any gain is smaller than your threshold.")),
            "inconclusive": (st.info, t("还分不出来：区间里既有达标的值，也有不达标的值。需要更多次运行。",
                                        "Undecided: the interval holds values both above and below your threshold. More runs are needed.")),
        }[v.label]
        words[0](f"**{words[1]}** {rich(span)}")
        if need and min(v.n_a, v.n_b) < need:
            st.caption(t(f"计划是每组 {need} 次，目前最少的一组只有 {min(v.n_a, v.n_b)} 次。", f"The plan was {need} runs per arm; the smaller arm has {min(v.n_a, v.n_b)}."))
    st.session_state.plan = _plan_text(name_a, name_b, effect, sd, better, need, verdict)
    if st.session_state.hypothesis.strip():
        st.download_button(t("下载实验计划", "Download the plan"), st.session_state.plan, "experiment-plan.md", "text/markdown")


def _plan_text(name_a: str, name_b: str, effect: float, sd: float, better: str, need: int | None, v) -> str:
    s = st.session_state
    if not s.hypothesis.strip():
        return ""
    lines = [t("## 实验计划", "## Experiment plan"), "", s.hypothesis.strip(), "",
             t(f"- 对照：{name_a}；新方法：{name_b}", f"- Baseline: {name_a}. New: {name_b}"),
             t(f"- 主要指标：{s.metric or '（未填）'}，{'越高越好' if better == 'high' else '越低越好'}",
               f"- Primary metric: {s.metric or '(not set)'}, {'higher' if better == 'high' else 'lower'} is better"),
             t(f"- 有意义的最小差异：{effect:g}；估计标准差：{sd:g}", f"- Smallest difference that matters: {effect:g}. Estimated SD: {sd:g}"),
             t(f"- 每组运行次数：{need or '未定'}（双侧 0.05，把握度 80%）", f"- Runs per arm: {need or 'not set'} (two-sided 0.05, 80% power)"),
             t(f"- 支持：差异的 95% 区间整体不低于 {effect:g}", f"- Supported if the whole 95% interval is at least {effect:g}"),
             t("- 推翻：95% 区间整体低于 0", "- Against if the whole 95% interval is below 0")]
    if v:
        lines += ["", t(f"结果：改进 {v.gain:.4g}，95% 区间 {v.low:.4g} 到 {v.high:.4g}，p = {v.p:.3g}，n = {v.n_a} / {v.n_b}。",
                        f"Result: gain {v.gain:.4g}, 95% interval {v.low:.4g} to {v.high:.4g}, p = {v.p:.3g}, n = {v.n_a} / {v.n_b}.")]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- report

def _ai(result: Result) -> None:
    with st.expander(t("让 AI 写一段综述（可选，需要你自己的 API 密钥）", "Have an AI write a brief (optional, needs your own API key)")):
        st.caption(t(f"会把问题和 {min(30, len(result.items))} 篇摘要发给你选的服务商，费用记在你的账户上。密钥只留在这次会话的内存里，不保存。",
                     f"Sends the question and {min(30, len(result.items))} abstracts to the provider you choose and bills your account. "
                     "The key stays in this session's memory and is not stored."))
        provider = st.radio(t("服务商", "Provider"), list(llm.PROVIDERS), horizontal=True, key="provider")
        shared = secret("ANTHROPIC_API_KEY" if provider == "Claude" else "OPENAI_API_KEY")
        code = secret("APP_PASSCODE")
        key = st.text_input(t("API 密钥", "API key"), type="password", key=f"key_{provider}")
        if shared and code:  # the owner's key is only ever used behind the owner's passcode
            given = st.text_input(t("或输入站长口令", "Or enter the owner's passcode"), type="password", key="passcode")
            if given and given == code:
                key = key or shared
        if not key:
            return
        messages = {"key": t("密钥无效或没有权限。", "The key is invalid or lacks permission."),
                    "quota": t("额度用完或请求太频繁，稍后再试。", "Out of quota or too many requests. Try again later."),
                    "model": t("服务商拒绝了这个模型，换一个试试。", "The provider refused this model. Pick another."),
                    "empty": t("模型没有返回文字，再试一次或换个模型。", "The model returned no text. Try again or pick another model.")}
        try:
            seen = st.session_state.setdefault("models", {})
            tag = (provider, hash(key))
            if tag not in seen:
                seen[tag] = llm.list_models(provider, key)
            model = st.selectbox(t("模型", "Model"), seen[tag], key=f"model_{provider}")
            if model and st.button(t("写综述", "Write the brief"), type="primary"):
                with st.spinner(t("正在读摘要并写作，通常不到一分钟…", "Reading the abstracts and writing, usually under a minute…")):
                    st.session_state.brief = llm.write_brief(result, provider, key, model, "zh" if zh() else "en")
        except llm.LLMError as exc:
            st.error(messages.get(exc.kind, t("连接服务商失败，稍后再试。", "Could not reach the provider. Try again later.")))


def report(result: Result, today: str) -> None:
    _ai(result)
    brief = st.session_state.brief
    if brief:
        st.markdown(brief.replace("<", "&lt;").replace("![", "&#33;["))  # no HTML, no remote images
        valid, bad, bare = llm.check_citations(brief, len(result.items))
        if bad:
            st.error(t(f"综述引用了不存在的编号：{bad}。这些地方不可信。", f"The brief cites numbers that do not exist: {bad}. Do not trust those parts."))
        if bare:
            with st.expander(t(f"{len(bare)} 句没有标出处", f"{len(bare)} sentences without a source")):
                st.markdown("\n".join(f"- {rich(s)}" for s in bare))
        st.caption(t(f"引用了 {len(valid)} 篇。编号存在不等于说法准确，请点开原文核对。",
                     f"Cites {len(valid)} papers. A real number does not make the statement right, so check the sources."))
    found = cached_leads(result)
    s = st.session_state
    text = markdown(result, zh(), s.starred, s.notes, None, brief, s.plan, today, found)
    st.subheader(t("带走这次的成果", "Take it with you"))
    a, b = st.columns(2)
    a.download_button(t("研究报告 (.md)", "Report (.md)"), text, "research-report.md", "text/markdown", width="stretch")
    picked = [it for it in result.items if it.paper.arxiv_id in s.starred] or result.items
    b.download_button(t(f"参考文献 {len(picked)} 篇 (.bib)", f"References, {len(picked)} (.bib)"), export.bibtex(it.paper for it in picked),
                      "references.bib", "text/plain", width="stretch")
    labels = {c.id: ", ".join(c.terms) or str(c.id + 1) for c in result.clusters}
    a.download_button(t("论文表格 (.csv)", "Paper table (.csv)"), export.table_csv(result.items, labels, s.notes, s.starred), "papers.csv",
                      "text/csv", width="stretch")
    b.download_button(t("项目文件 (.json)", "Project file (.json)"),
                      export.project_json(result.question, result.concepts, result.pool, s.starred, s.notes, s.k, today),
                      "research-project.json", "application/json", width="stretch")
    st.caption(t("有收藏时，参考文献只导出收藏的论文。项目文件可以在首页重新打开，收藏和笔记都在；网页关掉后这里不会保留任何内容。",
                 "If you starred papers, only those go into the references. Reopen the project file from the start page to get your stars and notes "
                 "back; nothing is kept here once the page closes."))
    with st.expander(t("预览报告", "Preview the report")):
        st.code(text, language="markdown", wrap_lines=True)
