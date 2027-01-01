"""The whole result as one Markdown document."""
from __future__ import annotations

from typing import Dict, Iterable, Tuple

from .frontier import Direction, Failure, Scan, complaints
from .gaps import coverage, tagged
from .models import Result
from .query import format_concepts


def against_text(d: Direction, zh: bool) -> str:
    a = d.against
    if a is None or not (a.here or a.elsewhere):
        return ("我按“它会失败”去找过反证，在读到的论文里没找到。这不说明它可行，只说明这一轮没撞上。" if zh else
                "Looked for evidence that this fails and found none in the papers read. That is not support: it only means none turned up.")
    bits = []
    if a.here:
        bits.append("已经试过的那几篇里有人报告了麻烦" if zh else "someone who already tried it here reports trouble")
    if a.elsewhere:
        bits.append("别的领域用它对付同样毛病时报告了麻烦" if zh else "someone using it on this trouble elsewhere reports trouble")
    return ("先看反证：" if zh else "Evidence against, read it first: ") + ("；".join(bits) if zh else "; ".join(bits)) + ("。" if zh else ".")


def direction_text(d: Direction, problem: str, zh: bool, where: str = "arXiv") -> Dict[str, str]:
    """Claim to test, how untried it is, what to measure and the likeliest way to fail."""
    k, lang = complaints()[d.complaint], "zh" if zh else "en"
    if zh:
        return {"claim": f"在 {problem} 上用 {d.method}，能减轻“{k['zh']}”。",
                "blank": f"{where} 全库里没有论文同时提到两者。" if not d.both else f"{where} 全库里只有 {d.both} 篇同时提到两者，动手前先读。",
                "measure": k["measure"][lang], "risk": k["risk"][lang]}
    return {"claim": f"Using {d.method} for {problem} reduces {k['en']}.",
            "blank": f"No paper on {where} mentions both." if not d.both else
            f"Only {d.both} {'paper' if d.both == 1 else 'papers'} on {where} {'mentions' if d.both == 1 else 'mention'} both. Read before starting.",
            "measure": k["measure"][lang], "risk": k["risk"][lang]}


def failure_text(f: Failure, zh: bool) -> Tuple[str, str]:
    """(what came after it, claim to test)"""
    when = f.found.paper.published
    if f.followed:
        after = (f"之后最接近的论文是《{f.followed.title}》（{f.followed.published}），先看它是否已经解决。" if zh else
                 f"The closest later paper is \"{f.followed.title}\" ({f.followed.published}). Check whether it already solves this.")
    elif f.later:
        after = (f"在读到的 {f.later} 篇更晚的论文里，没有找到相近的后续。" if zh else
                 f"None of the {f.later} later papers read here comes close to it.")
    else:
        after = "这是读到的最新一篇，还来不及有后续。" if zh else "This is the newest paper read, so nothing could follow yet."
    claim = (f"《{f.found.paper.title}》（{when}）报告的失败，在我的条件下也会出现，并且【写下你的改动】能减轻它。" if zh else
             f"The failure reported in \"{f.found.paper.title}\" ({when}) also appears in my setting, and [your change] reduces it.")
    return after, claim


def markdown(result: Result, zh: bool, starred: Iterable[str] = (), notes: Dict[str, str] | None = None, brief: str = "",
             plan: str = "", today: str = "", scan: Scan | None = None, where: str = "arXiv") -> str:
    starred, notes = set(starred), notes or {}

    def t(a: str, b: str) -> str:
        return a if zh else b

    out = [f"# {result.question}", "",
           t(f"{today}　检索概念：{format_concepts(result.concepts)}", f"{today}. Concepts searched: {format_concepts(result.concepts)}"), "",
           t(f"从 {where} 取回 {len(result.pool)} 篇，选出 {len(result.items)} 篇。全部内容只依据标题和摘要，没有读全文。句子按措辞自动归类，可能有错。",
             f"{len(result.pool)} papers retrieved from {where}, {len(result.items)} selected. Based on titles and abstracts only, not full texts. "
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
    if scan and (scan.failures or scan.directions):
        out += ["", t(f"## 方向：{scan.problem}", f"## Directions: {scan.problem}"), "",
                t(f"实时读了 {scan.read} 篇这个问题的论文和 {scan.outside} 篇外部论文，最新一篇 {scan.newest}。这些是待检验的想法，不是结论。",
                  f"Read live: {scan.read} papers on this problem and {scan.outside} from outside, newest {scan.newest}. Ideas to test, not conclusions."), ""]
        for f in scan.failures:
            out += [f"- {t('刚被测出来的失败', 'Failure just measured')}: {failure_text(f, zh)[0]}", f"  > {f.found.text} ({f.found.paper.title}, {f.found.paper.url})"]
        for d in scan.directions:
            x = direction_text(d, scan.problem, zh, where)
            out += [f"- {x['claim']} {x['blank']}", f"  > {d.wanted.text} ({d.wanted.paper.url})", "", f"  > {d.offer.text} ({d.offer.paper.url})", ""]
            for q in (d.against.here + d.against.elsewhere if d.against else []):
                out += [t(f"  反证：> {q.text} ({q.paper.url})", f"  Against: > {q.text} ({q.paper.url})")]
            out += ["  " + t(f"看什么：{x['measure']}。最可能的失败：{x['risk']}。", f"Measure: {x['measure']}. Likeliest failure: {x['risk']}.")]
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
