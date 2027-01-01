"""The six views of a finished search."""
from __future__ import annotations

import re

from datetime import datetime, timezone

import altair as alt
import pandas as pd
import streamlit as st

from engine import export, frontier, gaps, ledger, llm, sequential
from engine.analyze import second_cluster, top_bridges
from engine.errors import SearchError as ArxivError
from engine.models import Result
from engine.query import pair_query
from engine.report import against_text, direction_text, failure_text, markdown

from .common import (cite_link, clock, embedder, error_text, forget_answers, group_name, highlight, legend, live, live_search, paper_card,
                     plain, rich, secret, t, where, zh)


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


# ---------------------------------------------------------------- directions

def _design(claim: str, arm_a: str = "", arm_b: str = "", metric: str = "") -> None:
    st.session_state.update(hypothesis=claim, arm_a=arm_a, arm_b=arm_b, metric=metric, view="test")


def _paper_line(p) -> str:
    return f'<span class="meta">[{rich(p.title)}]({p.url})　{p.published}</span>'


def _quote(text: str, kind: str, p) -> None:
    st.markdown(f'<mark class="{kind}">{rich(text)}</mark>  \n{_paper_line(p)}', unsafe_allow_html=True)


def _run_scan(concept: list, key: tuple) -> None:
    S = st.session_state
    bar = st.progress(0.0, t(f"正在读 {where()} 上的最新论文…", f"Reading the newest papers on {where()}…"))
    S.asked_at = None
    try:
        # The Source, not the bare search function: a scan builds its own queries and must write them in this library's language.
        found = frontier.scan(concept, live(), embedder(), datetime.now(timezone.utc).date(), progress=lambda i, n: bar.progress(
            (i + 1) / (n + 1), t(f"实时查询 {where()}：第 {i + 1} 步，共 {n} 步", f"Querying {where()} live: step {i + 1} of {n}")))
        S.scans[key] = (found, S.asked_at)
    except ArxivError as exc:
        st.error(error_text(exc.kind))
    finally:
        bar.empty()


@st.cache_resource(show_spinner=False)
def _ledger():
    return ledger.load()


def _check_row(e) -> None:
    try:  # the ledger's pairings were registered and scored on arXiv, so they are always counted there
        st.session_state.checked[(e.problem, e.method)] = live("arxiv").count(ledger.count_query(e.problem, e.method))
    except ArxivError as exc:
        st.session_state.checked[(e.problem, e.method)] = exc.kind


def _record() -> None:
    """How often this app's own pairings were taken up, counted from arXiv rather than claimed."""
    book = _ledger()
    today = datetime.now(timezone.utc).date()
    text = ledger.summary(book, today, zh())
    with st.expander(text["head"]):
        st.markdown(rich(text["body"]))
        done = book.settled(today)
        if not done:
            return
        rows = sorted(done, key=lambda e: (-(e.gained or 0), e.registered))
        for e in rows[:6] + rows[-3:]:
            got = e.gained or 0
            mark = "✓" if e.taken_up() else "·"
            live = st.session_state.checked.get((e.problem, e.method))
            extra = "" if live is None else (t("　现查：", "　live: ") + (str(live) if isinstance(live, int) else t("查不到", "unavailable")))
            row = st.container(horizontal=True, vertical_alignment="center", wrap=False)
            row.markdown(t(f"{mark} {e.registered} 登记：**{rich(e.problem)} × {rich(e.method)}** → {got} 篇{extra}",
                           f"{mark} {e.registered}: **{rich(e.problem)} × {rich(e.method)}** → {got} papers{extra}"), width="stretch")
            row.button(t("现查", "Check"), key=f"chk_{e.registered}_{e.problem}_{e.method}", on_click=_check_row, args=(e,), type="tertiary")
        st.caption(t(f"登记时这些组合在 arXiv 上最多 {ledger.HIT - 1} 篇。计数每周自动从 arXiv 刷新，也可以点“现查”当场核对。",
                     f"Each pairing had at most {ledger.HIT - 1} papers on arXiv when registered. Counts refresh from arXiv weekly; "
                     "Check queries one row now."))
        if st.session_state.get("source", "arxiv") != "arxiv":
            st.caption(t("战绩是在 arXiv 上测的。它说明这套找法本身管用，不说明在这个文献库上一样准。",
                         "This record was measured on arXiv. It says the method works, not that it holds as well on this library."))


def directions(result: Result) -> None:
    S = st.session_state
    names = [c[0] for c in result.concepts]
    if "problem" not in S or S.problem not in range(len(names)):
        S.problem = frontier.problem_concept(result.concepts, result.pool)
    if len(names) > 1:
        st.pills(t("为哪个问题找方向", "Find directions for"), range(len(names)), format_func=names.__getitem__, key="problem", required=True)
    key = tuple(result.concepts[S.problem])
    if key not in S.scans:
        _run_scan(result.concepts[S.problem], key)
    if key not in S.scans:
        st.button(t("再试一次", "Try again"))
        return
    scan, asked = S.scans[key]
    S.scan = scan
    left = st.container(horizontal=True, vertical_alignment="center")
    left.caption(t(f"查询时间 {clock(asked)}，最新一篇 {scan.newest}。读了 {scan.read} 篇这个问题的论文（全库 {scan.total:,} 篇）和 {scan.outside} 篇其他领域的论文。",
                   f"Queried {clock(asked)}, newest paper {scan.newest}. Read {scan.read} papers on this problem ({scan.total:,} on {where()}) and "
                   f"{scan.outside} from other fields."))
    if left.button(t("重新查", "Query again"), type="tertiary"):
        forget_answers()
        S.scans.pop(key)
        st.rerun()
    _record()
    if scan.partial:
        st.warning(t(f"{where()} 中途变慢，有些查询没完成，下面的结果可能不全。过几分钟点“重新查”。",
                     f"{where()} slowed down partway, so some queries did not finish and results may be incomplete. Query again in a few minutes."))
    if scan.recent < 12:
        st.info(t(f"近两年只有 {scan.recent} 篇论文提到 {scan.problem}，太少，看不出规律。换一个更常见的说法，或选另一个概念。",
                  f"Only {scan.recent} papers from the last two years mention {scan.problem}, too few to see a pattern. Try a more common phrase "
                  "or another concept."))
        return
    if not scan.failures and not scan.directions:
        st.info(t("这次没有找到证据够硬的方向，所以不硬凑。可以换一个概念，或过几天再查。",
                  "Nothing here had strong enough evidence, so nothing is shown. Try another concept, or come back in a few days."))
    if not scan.directions:  # why the pairing half came back empty, whether or not a failure was found
        if not scan.methods:
            # Papers on one problem have to converge on a few named methods before a pairing can be proposed.
            st.caption(t(f"读到的 {scan.read} 篇论文没有共用几种点得出名字的方法——各写各的基因、药物、材料。"
                         "“别处在用、这里还没试的方法”这一步需要先有共用的方法，所以这次跳过了。“证据”一栏仍然可用。",
                         f"The {scan.read} papers read share no handful of named methods; each names its own genes, drugs or materials. "
                         "Pairing a method from elsewhere needs shared methods to start from, so that step was skipped. Evidence still works."))
        elif not scan.complaints:
            st.caption(t(f"读到的论文用了 {'、'.join(scan.methods[:3])} 这些方法，但没有三篇以上抱怨同一件事，所以配不出组合。",
                         f"The papers read use {', '.join(scan.methods[:3])}, but no three of them raise the same complaint, "
                         "so there is nothing to pair a method against."))
        elif scan.outside and not scan.candidates:
            st.caption(t(f"方法和毛病两边都有（{'、'.join(scan.methods[:3])}），也读了 {scan.outside} 篇其他领域的论文，"
                         "但没有一个方法同时满足“别处在用、这里没试过”。",
                         f"Both halves were there ({', '.join(scan.methods[:3])}) and {scan.outside} papers from other fields were read, "
                         "but no method was both used elsewhere and untried here."))
    if scan.cooling:
        with st.expander(t(f"查过但没通过的组合（{len(scan.cooling)} 个）", f"Checked and not offered ({len(scan.cooling)})")):
            st.caption(t("这些方法别处在用、这里也没人试过，但它们自己在降温，所以不提。数字是全库近一年和两年前同期的论文数。",
                         "Used elsewhere and untried here, but each is losing ground rather than gaining, so none is offered. "
                         "The numbers are papers in the whole library over the last year, against the same stretch two years earlier."))
            for name, now, before in scan.cooling:
                st.markdown(t(f"- {rich(name)}：近一年 {now:,} 篇，两年前同期 {before:,} 篇",
                              f"- {rich(name)}: {now:,} last year, {before:,} two years earlier"))

    if scan.failures:
        st.subheader(t("刚被测出来的失败", "Failures just measured"))
        st.markdown(t("作者做完实验后报告的坏消息。弄清原因或把它修好，就是一个新方向。",
                      "Bad news that authors report after running the experiment. Explaining it or fixing it is a direction."))
        for i, f in enumerate(scan.failures):
            after, claim = failure_text(f, zh())
            with st.container(border=True):
                _quote(f.found.text, "problem", f.found.paper)
                st.markdown(rich(after) + (f" [{t('打开', 'Open')}]({f.followed.url})" if f.followed else ""))
                st.button(t("拿去设计实验", "Design a test for this"), key=f"fail_{i}", on_click=_design,
                          args=(claim, t("原来的做法", "the original setup"), t("你的改动", "your change")))

    if scan.directions:
        st.subheader(t("别处在用、这里还没试的方法", "Used elsewhere, untried here"))
        st.markdown(t("同样的毛病，别的领域正用这个方法对付；在这个问题上几乎还没人试过。",
                      "Other fields are using this method on the same trouble, and almost nobody has tried it on this problem."))
        for i, d in enumerate(scan.directions):
            x = direction_text(d, scan.problem, zh(), where())
            n = dict(scan.complaints).get(d.complaint, 0)
            kind = frontier.complaints()[d.complaint]["zh" if zh() else "en"]
            with st.container(border=True):
                st.markdown(f"**{rich(scan.problem)} × {rich(d.method)}**  \n" + rich(x["blank"]))
                for p in d.both_papers:
                    st.markdown(_paper_line(p), unsafe_allow_html=True)
                st.markdown(t(f"这里的毛病：{kind}。近两年 {scan.recent} 篇里有 {n} 篇提到。",
                              f"The trouble here: {kind}, raised in {n} of {scan.recent} recent papers."))
                _quote(d.wanted.text, "problem", d.wanted.paper)
                st.markdown(t(f"别处怎么用：在 {d.sampled} 篇谈同样毛病、同样用到 {rich(d.shared)} 的论文里，{d.uses} 篇用了它。它还在升温：近一年全库 {d.now:,} 篇，两年前同期 {d.before:,} 篇。",
                              f"Elsewhere: {d.uses} of {d.sampled} papers that raise the same trouble and also use {rich(d.shared)} use it."
                              f" It is gaining ground: {d.now:,} papers on {where()} last year, {d.before:,} two years earlier."))
                _quote(d.offer.text, "claim", d.offer.paper)
                st.markdown("**" + rich(against_text(d, zh())) + "**")
                for qz in (d.against.here + d.against.elsewhere if d.against else []):
                    _quote(qz.text, "problem", qz.paper)
                st.markdown(t(f"看什么：{x['measure']}。  \n最可能的失败：{x['risk']}。", f"Measure: {x['measure']}.  \nLikeliest failure: {x['risk']}."))
                st.button(t("拿去设计实验", "Design a test for this"), key=f"dir_{i}", on_click=_design,
                          args=(x["claim"], t(f"现有的 {d.shared} 做法", f"current {d.shared} approach"), d.method, x["measure"]))
        st.caption(rich(ledger.summary(_ledger(), datetime.now(timezone.utc).date(), zh())["body"]))
    elif scan.tried:
        st.caption(t("别处常用的方法这里都试过了：", "Methods common elsewhere have been tried here: ")
                   + t("、", ", ").join(t(f"{rich(m)}（{n} 篇）", f"{rich(m)} ({n})") for m, n in scan.tried))
    st.caption(t("这些是待检验的想法，由规则从摘要里找出，没有读全文，也没有判断值不值得做。",
                 "Ideas to test, found by rules in abstracts. Full texts were not read, and nothing here judges whether an idea is worth it."))

    _, pairs = gaps.coverage(result)
    if not pairs:
        return
    st.subheader(t("概念两两组合，各有多少论文", "How many papers cover each pair of concepts"))
    counts = st.session_state.counts
    table = [t(f"| 组合 | 本次取回 | {where()} 全库 |", f"| Pair | Retrieved here | All of {where()} |"), "|---|---:|---:|"]
    for p in pairs:
        total = counts.get(pair_query(result.concepts[p.a], result.concepts[p.b]))
        table.append(f"| {result.concepts[p.a][0]} × {result.concepts[p.b][0]} | {p.both} | {'' if total is None else f'{total:,}'} |")
    st.markdown("\n".join(table))
    missing = [q for p in pairs if (q := pair_query(result.concepts[p.a], result.concepts[p.b])) not in counts]
    if missing and st.button(t(f"去 {where()} 查全库篇数（约 {len(missing) * 4} 秒）", f"Count across all of {where()} (about {len(missing) * 4} s)")):
        bar = st.progress(0.0)
        for i, q in enumerate(missing):
            try:
                counts[q] = live_search(q, 1)[1]
            except ArxivError as exc:
                st.warning(error_text(exc.kind))
                break
            bar.progress((i + 1) / len(missing))
        else:
            st.rerun()
    st.caption(t("“同时提到”指在标题或摘要里出现。数字小可能是真的没人做，也可能是换了说法，或者这个组合本来就没有意义。",
                 "Counts mentions in titles and abstracts. A small number can mean a real gap, different wording, or a pairing that makes no sense."))


# ---------------------------------------------------------------- experiment

def _numbers(text: str):
    try:
        return sequential.np.asarray([float(x) for x in re.split(r"[\s,;，；、]+", text.strip()) if x], dtype=float)
    except ValueError:
        return None


def experiment(result: Result) -> None:
    st.markdown(t("先写清楚什么结果算支持、什么算推翻，然后一次跑一个种子，贴进来。够判定了它会告诉你，不用事先定次数。",
                  "Decide what would count for and against before you start, then run one seed at a time and paste it in. "
                  "It tells you when the evidence settles, so you do not have to fix the number of runs in advance."))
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
    effect = st.number_input(t("至少差多少才算有意义", "Smallest difference that matters"), min_value=0.0, value=None, step=0.1,
                             format="%.4g", key="effect", placeholder="0.5") or 0.0
    name_a, name_b = st.session_state.arm_a or "A", st.session_state.arm_b or "B"

    st.subheader(t("每跑完一个种子，就把结果贴进来", "Paste each seed as you finish it"))
    st.caption(t("同一个种子的两个结果要对齐：第 1 个数对第 1 个数。", "Line the runs up: the first number of each arm is the same seed."))
    a, b = st.columns(2)
    xs = _numbers(a.text_area(f"{name_a}", key="runs_a", height=95, placeholder="12.1, 12.4, 11.9"))
    ys = _numbers(b.text_area(f"{name_b} ", key="runs_b", height=95, placeholder="11.2, 11.5, 11.0"))
    if xs is None or ys is None:
        st.error(t("只填数字，用逗号或空格隔开，不要带单位。", "Numbers only, separated by commas or spaces, without units."))
        return
    n = min(len(xs), len(ys))
    reading = None
    if n:
        if len(xs) != len(ys):
            st.caption(t(f"两边长度不同，按前 {n} 个配对。", f"The arms differ in length, so the first {n} of each are paired."))
        reading = sequential.read(sequential.paired(xs[:n], ys[:n]), effect, higher_is_better=better == "high")
        _verdict(reading, name_a, name_b, effect)
    st.session_state.plan = _plan_text(name_a, name_b, effect, better, reading)
    if st.session_state.hypothesis.strip():
        st.download_button(t("下载实验计划", "Download the plan"), st.session_state.plan, "experiment-plan.md", "text/markdown")
    st.caption(t("判定方式：每个种子下注一次，赌 B 赢；赢了加码，输了缩水。因为只有赢才能涨，所以你随时可以看、随时可以停，不必事先定次数。"
                 "它问的是“B 是不是过半数地赢”，不是平均值，所以个别离群的运行不会左右结论。"
                 "模拟检验：真实无差异时的误判率，正态 4.8%、t(3) 4.1%、对数正态 4.2%、双峰 4.9%、柯西 4.6%、指数 4.4%，都在 5% 以内"
                 "（每种 4,000 次，每次 300 个种子，每个种子后都看一次）。正态数据下，相差一个标准差中位 14 个种子判定，半个标准差 46 个。",
                 "How it decides: each seed is a bet that B wins, and the stake rises after a win and falls after a loss. Because the "
                 "capital can only grow by winning, you may look whenever you like and stop whenever you like, with no number fixed in "
                 "advance. It asks whether B wins more than half the runs, not about the average, so one wild run cannot carry the "
                 "result. In simulation, with no real difference it cried wolf on 4.8% (normal), 4.1% (t with 3 df), 4.2% (lognormal), "
                 "4.9% (bimodal), 4.6% (Cauchy) and 4.4% (exponential) — all inside the 5% promised, over 4,000 series of 300 runs each, "
                 "read after every run. On normal data a difference of one standard deviation settles after a median of 14 runs, half a "
                 "deviation after 46."))


def _verdict(r, name_a: str, name_b: str, effect: float) -> None:
    pace = t(f"已跑 {r.runs} 个种子，{name_b} 赢了 {r.wins} 个。", f"{r.runs} seeds so far, {name_b} ahead in {r.wins}.")
    if r.verdict == "supported":
        st.success("**" + t(f"支持，可以停了。{name_b} 在第 {r.at} 个种子上就达到了判定线。",
                            f"Supported, you can stop. It settled at seed {r.at}.") + "** " + pace)
    elif r.verdict == "against":
        st.error("**" + t(f"反过来了：{name_a} 更好，第 {r.at} 个种子上判定。", f"Against: {name_a} is better; it settled at seed {r.at}.") + "** " + pace)
    else:
        st.info("**" + t("还不够，继续跑。", "Not yet. Keep running.") + "** " + pace + " "
                + t(f"证据强度 {r.best:.1f}，要到 {r.needed:.0f} 才算数。", f"Evidence stands at {r.best:.1f} of the {r.needed:.0f} needed."))
    c = _palette()
    frame = pd.DataFrame({"seed": list(range(1, r.runs + 1)) * 2,
                          t("证据", "evidence"): list(r.for_b) + list(r.for_a),
                          t("方向", "for"): [name_b] * r.runs + [name_a] * r.runs})
    line = alt.Chart(frame).mark_line(strokeWidth=2).encode(
        x=alt.X("seed:Q", title=t("跑到第几个种子", "Seeds run"), axis=alt.Axis(tickMinStep=1, grid=False)),
        y=alt.Y(f"{t('证据', 'evidence')}:Q", title=t("证据强度", "Evidence"), scale=alt.Scale(type="log", domainMin=0.2)),
        color=alt.Color(f"{t('方向', 'for')}:N", title=None, scale=alt.Scale(domain=[name_b, name_a], range=[c["on"], c["off"]]),
                        legend=alt.Legend(orient="top")),
        tooltip=["seed:Q", alt.Tooltip(f"{t('证据', 'evidence')}:Q", format=".2f")])
    rule = alt.Chart(pd.DataFrame({"y": [r.needed]})).mark_rule(strokeDash=[4, 4], color=c["ink"], opacity=0.5).encode(y="y:Q")
    st.altair_chart(_style(line + rule, 210), theme=None)


def _plan_text(name_a: str, name_b: str, effect: float, better: str, r) -> str:
    s = st.session_state
    if not s.hypothesis.strip():
        return ""
    lines = [t("## 实验计划", "## Experiment plan"), "", s.hypothesis.strip(), "",
             t(f"- 对照：{name_a}；新方法：{name_b}", f"- Baseline: {name_a}. New: {name_b}"),
             t(f"- 主要指标：{s.metric or '（未填）'}，{'越高越好' if better == 'high' else '越低越好'}",
               f"- Primary metric: {s.metric or '(not set)'}, {'higher' if better == 'high' else 'lower'} is better"),
             t(f"- 有意义的最小差异：{effect:g}", f"- Smallest difference that matters: {effect:g}"),
             t("- 判定：逐个种子下注，证据达到 20 倍即可停；到不了就继续跑",
               "- Decision: bet one seed at a time and stop once the evidence reaches 20; otherwise keep running")]
    if r:
        lines += ["", t(f"结果：{r.runs} 个种子，{name_b} 赢 {r.wins} 个，判定 {r.verdict}，证据 {r.best:.1f}。",
                        f"Result: {r.runs} seeds, {name_b} ahead in {r.wins}, verdict {r.verdict}, evidence {r.best:.1f}.")]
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
    s = st.session_state
    text = markdown(result, zh(), s.starred, s.notes, brief, s.plan, today, s.scan, where())
    st.subheader(t("带走这次的成果", "Take it with you"))
    if s.scan is None:
        st.caption(t("还没打开过“方向”，报告里暂时没有这一部分。", "Open Directions once to include that part in the report."))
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
