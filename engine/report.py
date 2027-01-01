"""The whole result as one Markdown document."""
from __future__ import annotations

from typing import Dict, Iterable, Sequence

from .gaps import Lead, coverage, leads, tagged
from .models import Result
from .query import format_concepts


def lead_text(result: Result, lead: Lead, zh: bool) -> tuple[str, str]:
    """(headline, what to check first) for one lead."""
    if lead.kind == "pair":
        a, b = (result.concepts[i][0] for i in lead.concepts)
        if zh:
            return (f"很少有论文同时谈到 {a} 和 {b}", f"这次取回的 {len(result.pool)} 篇里只有 {lead.both} 篇同时提到两者。先换同义词再搜一次，"
                    "确认是真的少，还是说法不同。然后从两边各读一篇，看条件能不能对上。")
        return (f"Few papers discuss {a} and {b} together", f"Only {lead.both} of the {len(result.pool)} papers retrieved mention both. Search "
                "again with synonyms to rule out a wording difference, then read one paper from each side and check that the settings match.")
    if lead.kind == "transfer":
        x, y = lead.cites
        if zh:
            return (f"[{x}] 指出的问题，[{y}] 可能碰得到", f"两句话语义接近，但不代表 [{y}] 解决了它。先查 [{y}] 的实验条件是否覆盖 [{x}] 描述的情形。")
        return (f"[{y}] may bear on the problem raised in [{x}]", f"The two sentences are close in meaning, which does not show that [{y}] solves it. "
                f"Check whether the experiments in [{y}] cover the case described in [{x}].")
    n = lead.cites[0]
    when = result.item(n).paper.published[:7]
    if zh:
        return f"[{n}] 的作者说这里还没弄清楚", f"这句话写于 {when}。先查引用 [{n}] 的后续论文，看有没有人已经回答。"
    return f"The authors of [{n}] call this unresolved", f"Written in {when}. Check papers citing [{n}] first, in case someone has answered it since."


def markdown(result: Result, zh: bool, starred: Iterable[str] = (), notes: Dict[str, str] | None = None, embed=None,
             brief: str = "", plan: str = "", today: str = "", found: Sequence[Lead] | None = None) -> str:
    starred, notes = set(starred), notes or {}

    def t(a: str, b: str) -> str:
        return a if zh else b

    out = [f"# {result.question}", "",
           t(f"{today}　检索概念：{format_concepts(result.concepts)}", f"{today}. Concepts searched: {format_concepts(result.concepts)}"), "",
           t(f"从 arXiv 取回 {len(result.pool)} 篇，选出 {len(result.items)} 篇。全部内容只依据标题和摘要，没有读全文。句子按措辞自动归类，可能有错。",
             f"{len(result.pool)} papers retrieved from arXiv, {len(result.items)} selected. Based on titles and abstracts only, not full texts. "
             "Sentences were sorted automatically from their wording and may be misfiled."), ""]
    if brief:
        out += [t("## AI 综述", "## AI brief"), "", brief, ""]
    out += [t("## 分组", "## Groups"), ""]
    for c in result.clusters:
        rep = result.item(c.representative)
        out.append(f"- **{', '.join(c.terms) or c.id + 1}** ({len(c.members)}): {' '.join(f'[{n}]' for n in c.members)}. "
                   + t("代表论文：", "Representative: ") + rep.paper.title)
    out += ["", t("## 作者指出的问题", "## Problems stated by authors"), ""]
    out += [f"- {s} [{it.n}]" for it, s in tagged(result, "problem")[:20]] or [t("没有识别到。", "None detected.")]
    out += ["", t("## 报告的数字", "## Reported numbers"), ""]
    out += [f"- {s} [{it.n}]" for it, s in tagged(result, "number")[:20]] or [t("没有识别到。", "None detected.")]
    _, pairs = coverage(result)
    if pairs:
        out += ["", t("## 概念组合的覆盖", "## Coverage of concept pairs"), "", t("| 组合 | 同时提到的论文 |", "| Pair | Papers mentioning both |"), "|---|---:|"]
        out += [f"| {result.concepts[p.a][0]} × {result.concepts[p.b][0]} | {p.both} / {len(result.pool)} |" for p in pairs]
    out += ["", t("## 可以追的线索", "## Leads to follow"), ""]
    for lead in (leads(result, embed) if found is None else found):
        head, check = lead_text(result, lead, zh)
        out += [f"- **{head}**. {check}" if not zh else f"- **{head}**。{check}"] + [f"  > {q} [{n}]" for n, q in lead.quotes]
    if plan:
        out += ["", plan]
    out += ["", t("## 论文", "## Papers"), ""]
    for it in result.items:
        p = it.paper
        star = " ★" if p.arxiv_id in starred else ""
        out.append(f"{it.n}. {p.title}{star}. {', '.join(p.authors[:3])}{' et al.' if len(p.authors) > 3 else ''}, {p.year}. {p.url}")
        if notes.get(p.arxiv_id):
            out.append("   > " + notes[p.arxiv_id].replace("\n", "\n   > "))
    return "\n".join(out) + "\n"
