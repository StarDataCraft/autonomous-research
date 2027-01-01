from __future__ import annotations

import html
import re
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from typing import Iterable, List
from zoneinfo import ZoneInfo

import streamlit as st

from engine import citations, embed, sources
from engine.errors import SearchError
from engine.models import Cluster, Item, Result, Sentence
from engine.query import clause

CSS = """
<style>
.block-container {max-width: 860px; padding-top: 3.2rem;}
h1 {font-size: 2rem !important; letter-spacing: -0.01em;} h2 {font-size: 1.5rem !important; line-height: 1.35 !important;}
h3 {font-size: 1.15rem !important; line-height: 1.45 !important;}
mark {color: inherit; padding: 0.08em 0.15em; border-radius: 2px; -webkit-box-decoration-break: clone; box-decoration-break: clone;}
mark.claim {background: rgba(255, 214, 0, 0.36);}
mark.problem {background: rgba(255, 92, 122, 0.28);}
mark.number {background: rgba(38, 166, 255, 0.26);}
.paper {font-family: "Source Serif 4", "Source Serif Pro", Georgia, "Songti SC", "Noto Serif CJK SC", serif; font-size: 1.12rem;
        line-height: 1.4; font-weight: 600; padding-bottom: 1rem;} /* offsets Streamlit's -1rem, which clips long titles */
.paper a {text-decoration: none;} .paper a:hover {text-decoration: underline;}
.meta {font-size: 0.875rem; opacity: 0.78; line-height: 1.5;}
.abstract {line-height: 1.8;}
@media (max-width: 640px) {.block-container {padding-left: 1rem; padding-right: 1rem;} h1 {font-size: 1.6rem !important;}
  [data-testid="stButtonGroup"] button {padding-left: 0.66rem; padding-right: 0.66rem;} h2 {font-size: 1.3rem !important;}}
</style>
"""


def zh() -> bool:
    return st.session_state.get("lang", "中文") == "中文"


def t(chinese: str, english: str) -> str:
    return chinese if zh() else english


@st.cache_resource(show_spinner=False)
def embedder():
    return embed.load()


@st.cache_data(ttl=3600, max_entries=400, show_spinner=False)
def _fetched(where: str, query: str, max_results: int, sort: str):
    return sources.ALL[where].client(query, max_results, sort), datetime.now(timezone.utc)  # errors propagate, so are never cached


def live(where: str | None = None) -> sources.Source:
    """A library as it is now. Identical requests within an hour share one answer; `asked_at` keeps the oldest time used."""
    src = sources.get(where or st.session_state.get("source") or sources.DEFAULT.key)

    def client(query: str, max_results: int = 80, sort: str = "relevance"):
        answer, when = _fetched(src.key, query, max_results, sort)
        st.session_state.asked_at = min(st.session_state.get("asked_at") or when, when)
        return answer

    return replace(src, client=client)


def live_search(query: str, max_results: int = 80, sort: str = "relevance"):
    """Search whichever library this session is reading."""
    return live().search(query, max_results, sort)


def decide(concepts) -> sources.Source:
    """Ask both libraries how much they hold, and read the one that holds clearly more."""
    if not concepts:
        return live(sources.DEFAULT.key)
    counts = {}
    for key in sources.ALL:
        try:
            counts[key] = live(key).count(clause(concepts[0], loose=False, d=sources.ALL[key].dialect))
        except SearchError:
            counts[key] = -1
    st.session_state.weighed = counts
    mine = counts.get(sources.DEFAULT.key, 0)
    other = max((k for k in counts if k != sources.DEFAULT.key), key=lambda k: counts[k], default=None)
    if other and counts[other] > 0 and counts[other] > max(mine, 0) * 1.5:
        return live(other)
    return live(sources.DEFAULT.key)


def where() -> str:
    """The library this session is reading, named the way a reader would say it."""
    src = sources.get(st.session_state.get("source"))
    return (src.zh if zh() else src.en).split("（")[0].split(" (")[0]


def forget_answers() -> None:
    _fetched.clear()


def clock(when: datetime) -> str:
    try:
        zone = st.context.timezone
        local = when.astimezone(ZoneInfo(zone)) if zone else when
    except Exception:  # unknown zone name or no browser context
        local = when
    return f"{local:%Y-%m-%d %H:%M}" + ("" if local is not when else " UTC")


@st.cache_data(ttl=86400, max_entries=200, show_spinner=False)
def cached_citations(ids: tuple, _key: str):
    found = citations.citation_counts(ids, _key)
    if not found:
        raise LookupError  # do not cache a failure for a day
    return found


def secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, "") or "")
    except Exception:  # no secrets file at all
        return ""


_TEX = [(r"\\(?:textbf|textit|emph|texttt|textsc|text|underline|mbox)\{([^{}]*)\}", r"\1"), (r"\\([%&#_$])", r"\1"),
        (r"``|''", '"'), (r"\{?\\[\"'`^~]\{?([A-Za-z])\}?\}?", r"\1"), (r"~", " "), (r"\\url\{([^{}]*)\}", r"\1")]


def plain(text: str) -> str:
    """Drop the LaTeX text commands that arXiv leaves in abstracts."""
    for pattern, repl in _TEX:
        text = re.sub(pattern, repl, text)
    return text


def rich(text: str) -> str:
    """Untrusted text as safe markdown: math kept, everything else escaped."""
    out = []
    for piece in re.split(r"(\$[^$\n]{1,300}\$)", text):
        inner = piece[1:-1]
        if len(piece) > 2 and piece[0] == piece[-1] == "$" and not re.match(r"[\d.,]+\s+[a-z]{2,}|\s", inner) and "<" not in inner:
            out.append(piece)
        else:
            out.append(re.sub(r"[\\`*_{}\[\]()#+!|~:$>-]", lambda m: f"&#{ord(m.group())};", html.escape(plain(piece), quote=False)
                              .replace("&amp;", "\0a").replace("&lt;", "\0l").replace("&gt;", "\0g"))
                       .replace("\0a", "&amp;").replace("\0l", "&lt;").replace("\0g", "&gt;"))
    return "".join(out)


def highlight(s: Sentence) -> str:
    kind = next((k for k in ("problem", "number", "claim") if k in s.tags or (k == "problem" and "open" in s.tags)), "")
    return f'<mark class="{kind}">{rich(s.text)}</mark>' if kind else rich(s.text)


def legend() -> None:
    st.markdown(t('<span class="meta"><mark class="problem">指出的问题</mark> <mark class="claim">作者的结论或做法</mark> '
                  '<mark class="number">报告的数字</mark>　按措辞自动标注，会有漏标和错标，引用前请看原文。</span>',
                  '<span class="meta"><mark class="problem">Stated problem</mark> <mark class="claim">What the authors did or found</mark> '
                  '<mark class="number">Reported number</mark> Tagged from wording alone, so some are missed or wrong. Check the paper '
                  'before citing.</span>'), unsafe_allow_html=True)


def group_name(c: Cluster) -> str:
    return t(f"第 {c.id + 1} 组", f"Group {c.id + 1}") + (t("：", ": ") + ", ".join(c.terms) if c.terms else "")


def authors(names: List[str], n: int = 3) -> str:
    return ", ".join(names[:n]) + (t(" 等", " et al.") if len(names) > n else "")


def cite_link(it: Item) -> str:
    return f"&#91;{it.n}&#93; [{rich(it.paper.title)}]({it.paper.url})"


def toggle_star(arxiv_id: str) -> None:
    st.session_state.starred ^= {arxiv_id}


def paper_card(result: Result, it: Item, where: str) -> None:
    p = it.paper
    row = st.container(horizontal=True, vertical_alignment="top", wrap=False)
    row.markdown(f'<div class="paper">{it.n}. <a href="{p.url}" target="_blank">{html.escape(plain(p.title))}</a></div>',
                 unsafe_allow_html=True, width="stretch")
    on = p.arxiv_id in st.session_state.starred
    row.button("★" if on else "☆", key=f"star_{where}_{p.arxiv_id}", on_click=toggle_star, args=(p.arxiv_id,), type="tertiary",
                 help=t("取消收藏", "Remove star") if on else t("收藏", "Star"))
    fresh = p.published >= str(date.today() - timedelta(days=30))
    bits = [authors([plain(a) for a in p.authors]), p.published + (t("（30 天内）", " (last 30 days)") if fresh else ""), p.category]
    if p.citations is not None:
        bits.append(t(f"被引 {p.citations}", f"{p.citations} citations"))
    st.markdown(f'<div class="meta">{html.escape("　".join(b for b in bits if b))}</div>', unsafe_allow_html=True)
    picks = [next((s for s in it.sentences if k in s.tags), None) for k in ("claim", "number", "problem")]
    shown = []
    for s in picks:
        if s and s not in shown:
            shown.append(s)
    shown.sort(key=it.sentences.index)
    if shown:
        st.markdown('<span class="abstract">' + " … ".join(highlight(s) for s in shown[:2]) + "</span>", unsafe_allow_html=True)
    with st.expander(t("完整摘要", "Full abstract")):
        st.markdown('<span class="abstract">' + " ".join(highlight(s) for s in it.sentences) + "</span>", unsafe_allow_html=True)
        links = [f"[PDF]({p.pdf})", f"[{t('全文网页版', 'HTML version')}](https://arxiv.org/html/{p.arxiv_id})"] if p.pdf \
            else [f"[{t('文献页', 'Record')}]({p.url})"] + ([f"[DOI](https://doi.org/{p.doi})"] if p.doi else [])
        st.markdown("　".join(links))
        note = st.text_area(t("我的笔记", "My note"), value=st.session_state.notes.get(p.arxiv_id, ""),
                            key=f"note_{where}_{p.arxiv_id}", height=80)
        if note.strip():
            st.session_state.notes[p.arxiv_id] = note
        else:
            st.session_state.notes.pop(p.arxiv_id, None)


def error_text(kind: str) -> str:
    where = sources.get(st.session_state.get("source")).zh if zh() else sources.get(st.session_state.get("source")).en
    where = where.split("（")[0].split(" (")[0]
    return {
        "busy": t(f"{where} 正在限流，几分钟后再试。首页的示例不需要联网检索，可以先看。",
                  f"{where} is limiting requests. Try again in a few minutes. The examples on the start page need no search."),
        "slow": t(f"{where} 现在响应很慢，这次等超时了。过几分钟再试，通常就好。",
                  f"{where} is responding slowly and this request timed out. It usually recovers within minutes."),
        "query": t(f"{where} 无法识别这次检索。检查“检索概念”里是否只有英文词语和逗号。",
                   f"{where} could not read this search. Use only English words and commas in the concepts field."),
    }.get(kind, t(f"连不上 {where}。过几分钟再试，或先看首页的示例。",
                  f"Could not reach {where}. Try again in a few minutes, or open an example on the start page."))


def unique(items: Iterable) -> list:
    return list(dict.fromkeys(items))
