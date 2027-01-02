"""Directions read from arXiv at the moment of asking.

Nothing about current methods is stored. One scan does four things, all on papers fetched in that scan:
  1. reads the newest and the most relevant papers on a problem, and keeps failures their authors measured
  2. finds which complaints keep coming back there, and which methods those papers already rely on
  3. looks outside the problem for recent papers that share a method and raise the same complaint, and reads off what
     else they use that the problem's own papers hardly mention
  4. counts, on all of arXiv, how many papers already combine that method with the problem, and whether the method is
     still gaining ground
Steps 2 to 4 were tested on the past (README, "Do the directions hold up?"). A version that matched single papers by
sentence similarity did no better than chance there and was removed.
What is stored is only general English: wording patterns for kinds of complaint, and phrases that name topics, not tools.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from .analyze import _background
from .arxiv import ArxivError
from .models import Paper
from .query import ARXIV, Concept, Dialect, _BREAKS, _GENERIC, clause, mentions, stem, words
from .sentences import split_sentences, tag

Key = Tuple[str, ...]
Search = Callable[..., Tuple[List[Paper], int]]

_METHOD_BEFORE = {"via", "using", "with", "by", "through", "employ", "adopt", "leverage", "leveraging", "propose", "introduce", "apply",
                  "applying", "use", "uses", "combining", "integrating", "incorporating", "on"}
_METHOD_AFTER = {"for", "based", "to", "as", "approach", "method", "algorithm", "framework", "policy", "policies", "sampler", "module"}
_TASK_BEFORE = {"for", "in", "of", "during", "towards", "toward"}
_STOCK = _BREAKS | _GENERIC | set(
    """framework system systems model models algorithm algorithms approach task tasks data dataset datasets benchmark benchmarks state art
    evaluation experiment experiments experimental baseline baselines code available first second third two three four five one multiple
    single real world time training inference learning performance accuracy quality efficiency robustness large language vision visual
    analysis theory theoretical empirical open source application applications domain domains setting settings process user users human
    research researchers literature work works design structure structures information knowledge feature features representation
    representations network networks neural deep machine learned current modern traditional standard conventional general specific
    improvement improvements gain gains average average higher up well thus however therefore furthermore moreover additionally finally
    remain diverse comprehensive extensive systematic novel unified end step steps level levels set sets number size scale signal
    strategy strategies pipeline pipelines architecture architectures component components module modules mechanism mechanisms
    critical key core central fundamental practical scalable lightweight robust reliable consistent significant substantial strong
    prior posterior input output inputs outputs sample samples example examples instance instances context contexts environment
    environments challenge challenges limitation limitations gap gaps need needs demand factor factors aspect aspects perspective
    evidence finding findings insight insights contribution contributions project page website github http https www com org io
    ai llm llms agent agents reasoning generation capability capabilities behavior behaviors failure failures""".split())


# Words that close a method's name without identifying it: "diffusion" names the method in "diffusion model".
_HEADS = {"model", "network", "learning", "policy", "transformer", "process", "algorithm", "optimization", "method", "sampling", "attention",
          "estimation", "inference", "search", "matching", "training", "tuning", "prediction", "representation", "operator", "generation"}
_DANGLING = ("aware", "based", "driven", "guided", "enhanced", "augmented", "wise", "grained", "level", "specific", "free", "efficient",
             "trained", "loop", "off", "out", "term", "scale", "time", "step", "horizon", "stage", "side", "layer", "shot", "self", "cross")


# Method-shaped words that name equipment, files or habits rather than something you could try on a problem.
_NOT_TRANSFERABLE = set(
    """harness recipe pool judge prefix swe testbed checkpoint playground sandbox middleware dashboard schema workflow toolkit roadmap
    repository leaderboard audit edits contract motif vehicle sensor camera tokenizer plugin guarantee entropy multiplier convergence""".split())


@lru_cache(maxsize=1)
def _topics() -> frozenset:
    return frozenset(json.loads(Path(__file__).with_name("topics.json").read_text(encoding="utf-8"))["topics"])


@lru_cache(maxsize=1)
def complaints() -> Dict[str, dict]:
    """Kinds of trouble that papers describe in any field and any year, as wording patterns."""
    raw = json.loads(Path(__file__).with_name("complaints.json").read_text(encoding="utf-8"))
    return {k: {**v, "re": re.compile(v["pattern"], re.I)} for k, v in raw.items()}


@dataclass
class Method:
    name: str
    key: Key
    docs: List[Paper]


@dataclass
class Quote:
    text: str
    paper: Paper


@dataclass
class Failure:
    """Something a recent paper measured going wrong."""

    found: Quote
    followed: Paper | None  # closest later paper on the problem, if any is close
    later: int  # how many later papers on the problem were compared


@dataclass
class Direction:
    method: str
    complaint: str
    wanted: Quote  # the trouble, in the words of a recent paper on the problem
    offer: Quote  # the method at work on the same trouble, in the words of a recent paper outside the problem
    shared: str  # method both sides already use
    uses: int  # outside papers on this complaint that use the method
    sampled: int
    both: int  # papers on all of arXiv that mention the method and the problem, now
    both_papers: List[Paper]
    now: int  # papers on the method in the last year, on all of arXiv
    before: int  # the same, two years earlier
    against: Against | None = None


@dataclass
class Against:
    """Evidence found while trying to kill a direction."""

    here: List[Quote]  # someone already tried the method on this problem and reported trouble
    elsewhere: List[Quote]  # someone using it on this complaint, in another field, reported trouble
    looked_at: int


@dataclass
class Scan:
    problem: str
    directions: List[Direction]
    failures: List[Failure]
    complaints: List[Tuple[str, int]]
    methods: List[str]
    read: int  # papers on the problem
    recent: int  # of those, from the last two years
    outside: int  # papers read outside the problem
    total: int  # papers on the problem in the whole library
    newest: str
    tried: List[Tuple[str, int]] = field(default_factory=list)  # (method, papers) that turned out to be taken already
    cooling: List[Tuple[str, int, int]] = field(default_factory=list)  # (method, papers last year, two years earlier)
    candidates: int = 0  # pairings examined before any of these checks
    partial: bool = False  # some requests failed, so something may be missing


def _text(p: Paper) -> str:
    return f"{p.title}. {p.abstract}"


def _phrases(papers: Sequence[Paper]) -> Tuple[Dict[Key, set], Counter, Counter, Dict[Key, Counter]]:
    """Documents mentioning each phrase, how often it sits in a method slot or a problem slot, and its usual spelling."""
    docs: Dict[Key, set] = {}
    as_method: Counter = Counter()
    as_problem: Counter = Counter()
    spelled: Dict[Key, Counter] = {}
    for di, p in enumerate(papers):
        for piece in re.split(r"[.,:;!?()\[\]{}\"$]|\s-+\s", _text(p)):
            toks = words(piece)
            stems = [stem(w) for w in toks]
            for i in range(len(toks)):
                for size in (1, 2, 3):
                    gram = toks[i:i + size]
                    if len(gram) < size:
                        break
                    if gram[0] in _BREAKS or gram[-1] in _BREAKS or any(w.isdigit() for w in gram[:1]) or any(w in _BREAKS for w in gram):
                        continue
                    key = tuple(stems[i:i + size])
                    left = toks[i - 1] if i else ""
                    right = toks[i + size] if i + size < len(toks) else ""
                    if left in ("self", "semi", "un", "non", "pre", "multi"):
                        continue  # "supervised learning" inside "self-supervised learning"
                    docs.setdefault(key, set()).add(di)
                    spelled.setdefault(key, Counter())[" ".join(gram)] += 1
                    if left in _METHOD_BEFORE or right in _METHOD_AFTER:
                        as_method[key] += 1
                    if left in _TASK_BEFORE:
                        as_problem[key] += 1
    return docs, as_method, as_problem, spelled


def _specific(key: Key, which: str = "arxiv") -> bool:
    """Technical enough to name a method: not built from everyday words of scientific prose."""
    common = _background(which)
    if key[-1] in _DANGLING or key[0] in _HEADS or any(len(w) < 2 or w in _NOT_TRANSFERABLE for w in key) or " ".join(key) in _topics():
        return False
    naming = [w for w in key if w not in _STOCK and w not in _HEADS and len(w) > 2]
    if len(key) == 1:
        return bool(naming) and common.get(key[0], 1) <= 60 and not key[0].endswith(("ed", "ing", "ly", "ive", "able", "al", "ion", "ity"))
    filler = [w for w in key if w not in naming and w not in _HEADS]
    return bool(naming) and not filler and min(common.get(w, 1) for w in naming) <= 700


def _drop_fragments(keys: List[Key], docs: Dict[Key, set]) -> List[Key]:
    """Keep `direct preference optimization`, drop `direct preference`; keep one spelling of overlapping phrases."""
    out: List[Key] = []
    for key in sorted(keys, key=lambda k: (-len(k), -len(docs[k]))):
        longer = [o for o in out if set(key) < set(o)]
        if not any(len(docs[o] & docs[key]) >= 0.5 * len(docs[key]) for o in longer):
            out.append(key)
    return out


def _title_slots(key: Key, papers: Sequence[Paper], where: set) -> int:
    """Titles that use the phrase as a tool: "via X", "with X", "X for ...", "X: ...", or "... X" closing a clause."""
    hits = 0
    for i in where:
        for piece in re.split(r"[:,?!]|\s-+\s", papers[i].title):
            toks = words(piece)
            stems = [stem(w) for w in toks]
            for j in range(len(toks) - len(key) + 1):
                if tuple(stems[j:j + len(key)]) == key:
                    left = toks[j - 1] if j else ""
                    right = toks[j + len(key)] if j + len(key) < len(toks) else ""
                    if left in _METHOD_BEFORE or right in _METHOD_AFTER or not left and right not in _TASK_BEFORE:
                        hits += 1
                        break
            else:
                continue
            break
    return hits


def established(pool: Sequence[Paper], problem: Concept, k: int = 5, which: str = "arxiv") -> List[Method]:
    """Methods that papers on this problem already rely on."""
    docs, as_method, as_problem, spelled = _phrases(pool)
    own = {stem(w) for alt in problem for w in words(alt)}
    keys = [key for key, where in docs.items()
            if len(where) >= max(5, 0.025 * len(pool)) and _specific(key, which) and not set(key) & own
            and as_method[key] >= 4 and as_method[key] >= 1.5 * as_problem[key] and _title_slots(key, pool, where) >= 2]
    kept = _drop_fragments(keys, docs)
    kept.sort(key=lambda key: -len(docs[key]) * (1.5 if len(key) > 1 else 1.0))
    return [Method(spelled[x].most_common(1)[0][0], x, [pool[i] for i in sorted(docs[x])]) for x in kept[:k]]


def problem_concept(concepts: Sequence[Concept], pool: Sequence[Paper]) -> int:
    """Which of the user's concepts reads as the problem rather than a tool, from how the papers use it."""
    scores = []
    for c in concepts:
        pattern = "|".join(r"[\s-]+".join(re.escape(w) + "s?" for w in alt.split()) for alt in c)
        task = tool = 1
        for p in pool:
            t = _text(p).lower()
            task += len(re.findall(rf"\b(?:for|in|of|towards?|reduc\w+|mitigat\w+|detect\w*|improv\w+) (?:the |\w+ )?(?:{pattern})\b", t))
            tool += len(re.findall(rf"\b(?:via|using|with|by|through|employ\w*|leverag\w+) (?:the |an? |\w+ )?(?:{pattern})\b|\b(?:{pattern}) for\b", t))
        scores.append(task / tool)
    return scores.index(max(scores)) if scores else 0


def _sentences(p: Paper) -> List[str]:
    return [x for x in split_sentences(p.abstract) if 40 < len(x) < 420]


_FINDS = re.compile(r"\b(we (also |further |then )?(find|found|show|observe|demonstrate|report|identify)|results? (show|reveal|suggest|indicate)"
                    r"|reveal(s|ing|ed)?|findings?|surprisingly|analysis shows?)\b", re.I)
_FAILS = re.compile(
    r"\b(fail(s|ed|ures?)?|collaps\w+|degrad(e|es|ed|ation)|drops?|does not|do not|did not|cannot|no (significant|consistent|measurable|clear|reliable)"
    r"|vanish\w*|disappear\w*|worse|unreliable|brittle|breaks? down|little (or no )?(gain|benefit|improvement|effect)|underperform\w*|overestimat\w+"
    r"|misleading|struggl\w+)\b", re.I)
# Good news that happens to contain a word like "degrades" or "errors".
_GOOD_NEWS = re.compile(
    r"\b(resilient|outperform\w*|remains? (effective|stable|robust)|graceful\w*|compensat\w+|superior|state-of-the-art|surpass\w*|effectively|"
    r"significantly (improv|reduc|better)\w*|our (method|framework|approach|model|system)|can reveal|coach\w*|mitigat\w+|without (degrad|sacrific)\w+|"
    r"degradation severity|(rather than|instead of|not) (\w+ )?(degrad|fail|collaps|drop)\w*|only (small|minor|slight|modest|minimal)|"
    r"(small|minor|slight|modest|minimal|negligible) (degrad|drop|loss)\w*|prevents?|(no|without|minimal|negligible|low) (\w+ ){0,2}(toxicit|side[- ]effect|adverse (event|effect))\w*|well[- ]tolerated)\b", re.I)
RECENT_DAYS, OUTSIDE_DAYS = 730, 540
WORK = 600  # papers whose abstracts are embedded, newest first
FOLLOWED_UP = 0.5
GROWTH = 1.2  # papers on the method in the last year over two years earlier; arXiv as a whole grows about this much
BLANK = 2  # a pairing counts as untried when at most this many papers mention both


def _mask(text: str, problem: Concept) -> str:
    """Hide the problem's own name so sentences match on the trouble, not on the topic."""
    pattern = "|".join(r"[\s-]+".join(re.escape(w) + "s?" for w in alt.split()) for alt in problem)
    return re.sub(pattern, "the task", text, flags=re.I)


def _failures(papers: Sequence[Paper], later: Sequence[Paper], vectors: np.ndarray, embed: Callable, problem: Concept,
              today: str, limit: int = 4) -> List[Failure]:
    """Failures that papers measured themselves, newest first, each with the closest paper that came after it.

    Quotes are looked for across every paper read; the follow-up is looked for among `later`, whose `vectors`
    line up with it. Embedding is what costs, so that pool is the one worth keeping small.

    "X remains unexplored" early in an abstract is nearly always the gap that same paper goes on to fill, so only findings
    reported after the authors have said what they did are kept.
    """
    quotes = []
    for p in sorted(papers, key=lambda p: p.asof(today), reverse=True):
        if not mentions(p.title, problem) and sum(mentions(x, problem) for x in split_sentences(p.abstract)) < 2:
            continue  # names the problem in passing
        started = False
        for x in split_sentences(p.abstract):
            if started and 60 < len(x) < 420 and _FINDS.search(x) and _FAILS.search(x) and "problem" in tag(x) and not _GOOD_NEWS.search(x):
                quotes.append(Quote(x, p))
                break
            started = started or "claim" in tag(x)
        if len(quotes) == limit:
            break
    if not quotes:
        return []
    out = []
    for q, v in zip(quotes, embed([_mask(q.text, problem) for q in quotes])):
        after = [(float(vectors[i] @ v), p) for i, p in enumerate(later) if p.asof(today) > q.paper.asof(today)]
        best = max(after, key=lambda t: t[0], default=(0.0, None))
        out.append(Failure(q, best[1] if best[0] >= FOLLOWED_UP else None, len(after)))
    return out


def untried(about: Sequence[Paper], outside: Dict[str, List[Paper]], used: Sequence[Method], problem: Concept) -> List[Tuple[str, str, Method]]:
    """(complaint, shared method, outside method) for methods at work on a complaint elsewhere and hardly mentioned here."""
    found: Dict[Key, Tuple[float, str, str, Method]] = {}
    for kind, papers in outside.items():
        for m in established(papers, problem, 25):
            if any(set(m.key) <= set(u.key) or set(u.key) <= set(m.key) for u in used):
                continue
            if sum(mentions(_text(p), [m.name], window=0) for p in about) > 1:
                continue
            share = len(m.docs) / len(papers)
            shared = Counter(u.name for p in m.docs for u in used if mentions(_text(p), [u.name], window=0))
            if shared and (m.key not in found or share > found[m.key][0]):
                found[m.key] = (share, kind, shared.most_common(1)[0][0], m)
    return [(kind, shared, m) for _, kind, shared, m in sorted(found.values(), key=lambda f: -f[0])]


def refute(method: str, here: Sequence[Paper], elsewhere: Sequence[Paper], kind: str, today: str = "9999-12-31", limit: int = 2) -> Against:
    """Look for the method failing, first where it was already tried on this problem, then on this complaint elsewhere.

    Costs no extra request: both sets were already fetched. An empty result is not evidence that the idea is sound.
    """
    pattern = complaints()[kind]["re"]

    def bad(papers: Sequence[Paper], need_complaint: bool) -> List[Quote]:
        out = []
        for p in sorted(papers, key=lambda p: p.asof(today), reverse=True):
            for x in _sentences(p):
                if (mentions(x, [method], window=2) and "problem" in tag(x) and not _GOOD_NEWS.search(x)
                        and (pattern.search(x) or not need_complaint)):
                    out.append(Quote(x, p))
                    break
            if len(out) == limit:
                break
        return out

    return Against(bad(here, False), bad(elsewhere, True), len(here) + len(elsewhere))


def _pair_quotes(wants: Sequence[Quote], m: Method, kind: str, embed: Callable, problem: Concept) -> Tuple[Quote, Quote]:
    """The two sentences that say the most similar thing, one from each side."""
    pattern = complaints()[kind]["re"]
    sentences = [Quote(x, p) for p in sorted(m.docs, key=lambda p: p.published, reverse=True) for x in _sentences(p)]
    offers = ([q for q in sentences if mentions(q.text, [m.name]) and pattern.search(q.text) and "problem" not in tag(q.text)]
              or [q for q in sentences if mentions(q.text, [m.name]) and "problem" not in tag(q.text)]
              or [Quote(p.title, p) for p in m.docs])[:30]
    vecs = embed([_mask(q.text, problem) for q in wants] + [q.text for q in offers])
    i, j = divmod(int((vecs[: len(wants)] @ vecs[len(wants):].T).argmax()), len(offers))
    return wants[i], offers[j]


def span(today: date, newest: int, oldest: int, d: Dialect = ARXIV) -> str:
    """Publication window, in days before today. It reaches into tomorrow so that time zones cannot hide today's papers."""
    end = today + timedelta(days=1) if newest == 0 else today - timedelta(days=newest)
    return d.window(today - timedelta(days=oldest), end)


def read_outside(top: Sequence[str], used: Sequence[Method], problem: Concept, call: Callable, today: date,
                 d: Dialect = ARXIV, reach: int = 250) -> Dict[str, List[Paper]]:
    context = " OR ".join(clause([u.name], loose=False, d=d) for u in used)
    out = {}
    for kind in top:
        terms = " OR ".join(d.in_abstract(t) for t in complaints()[kind]["search"])
        keep = f"({terms}) AND ({context})"
        papers, _ = call(f"{d.but_not(keep, clause(problem, loose=False, d=d))} AND {span(today, 0, OUTSIDE_DAYS, d)}", reach)
        out[kind] = [p for p in papers if not mentions(_text(p), problem)]
    return {k: v for k, v in out.items() if len(v) >= 30}


def recurring(recent: Sequence[Paper]) -> Dict[str, List[Quote]]:
    """The three complaints most papers on the problem raise, with the sentences that raise them.

    Good news is screened out: `shows no overt systemic toxicity` and `improves long-term stability`
    both name a trouble, and neither is a paper complaining about it.
    """
    raised: Dict[str, List[Quote]] = {}
    for kind, c in complaints().items():
        quotes = [Quote(x, p) for p in recent for x in _sentences(p)
                  if c["re"].search(x) and "problem" in tag(x) and not _GOOD_NEWS.search(x)]
        if len({q.paper.arxiv_id for q in quotes}) >= 3:
            raised[kind] = quotes
    return {k: raised[k] for k in sorted(raised, key=lambda k: -len({q.paper.arxiv_id for q in raised[k]}))[:3]}


def scan(problem: Concept, search: Search, embed: Callable, today: date, limit: int = 3, checks: int = 5, patience: float = 120.0,
         progress: Callable[[int, int], None] | None = None) -> Scan:
    """One live pass over one library: five requests, plus up to three per candidate.

    `search` is a Source, or a plain search function read as arXiv.
    """
    from . import sources
    src = sources.wrap(search)
    d = src.dialect
    target = clause(problem, loose=False, d=d)
    done = 0
    deadline = time.monotonic() + patience

    def call(query: str, n: int, sort: str = "relevance") -> Tuple[List[Paper], int]:
        nonlocal done
        if done and time.monotonic() > deadline:  # hand over what is verified rather than keep the reader waiting
            raise ArxivError("slow", "out of time")
        if progress:
            progress(min(done, 4 + checks), 5 + checks)
        done += 1
        return src.search(query, n, sort)

    relevant, total = call(target, src.reach)
    missed = False
    try:
        newest, _ = call(target, src.reach_newest, "submittedDate")
    except ArxivError:
        newest, missed = [], True
    pool = list({p.arxiv_id: p for p in relevant + newest}.values())
    about = [p for p in pool if mentions(_text(p), problem)]
    recent = [p for p in about if p.published >= str(today - timedelta(days=RECENT_DAYS))]
    last = max((p.asof(str(today)) for p in about), default="") or max((p.published for p in about), default="")
    out = Scan(problem[0], [], [], [], [], len(about), len(recent), 0, total, last, partial=missed)
    if len(recent) < 12:
        return out
    # Embedding every abstract is what costs on a small host, so only the newest WORK papers are embedded.
    # Looking for the failure sentences themselves is cheaper, and runs over everything that was read.
    work = sorted(recent, key=lambda p: p.asof(str(today)), reverse=True)[:WORK]
    out.failures = _failures(recent, work, embed([_text(p) for p in work]), embed, problem, str(today))
    used, raised = established(about, problem, which=src.key), recurring(recent)
    out.methods = [u.name for u in used]
    out.complaints = [(k, len({q.paper.arxiv_id for q in v})) for k, v in raised.items()]
    if not used or not raised:
        return out

    try:
        _pairings(out, about, used, raised, problem, call, embed, today, limit, checks, d, src.reach)
    except ArxivError:
        out.partial = True  # keep what was verified; a pairing whose count could not be checked is never shown
    return out


def _pairings(out: Scan, about: Sequence[Paper], used: Sequence[Method], raised: Dict[str, List[Quote]], problem: Concept, call: Callable,
              embed: Callable, today: date, limit: int, checks: int, d: Dialect = ARXIV, reach: int = 250) -> None:
    target = clause(problem, loose=False, d=d)
    outside = read_outside(list(raised), used, problem, call, today, d, reach)
    out.outside = len({p.arxiv_id for v in outside.values() for p in v})
    found = untried(about, outside, used, problem)[:checks]
    out.candidates = len(found)
    for kind, shared, m in found:
        papers, both = call(f"{clause([m.name], loose=False, d=d)} AND {target}", 5, "submittedDate")
        if both > BLANK:
            out.tried.append((m.name, both))
            continue
        now, before = (call(f"{clause([m.name], loose=False, d=d)} AND {span(today, a, b, d)}", 1)[1] for a, b in ((0, 365), (730, 1095)))
        if now + 1 <= GROWTH * (before + 1):
            out.cooling.append((m.name, now, before))  # the method itself is not gaining ground, so it is not offered
            continue
        wants = [q for q in sorted(raised[kind], key=lambda q: q.paper.published, reverse=True)
                 if not mentions(_text(q.paper), [m.name], window=0)][:60]  # let someone who has not tried it speak
        wanted, offer = _pair_quotes(wants, m, kind, embed, problem)
        out.directions.append(Direction(m.name, kind, wanted, offer, shared, len(m.docs), len(outside[kind]), both, papers[:both],
                                        now, before, refute(m.name, papers[:both], m.docs, kind, str(today))))
        if len(out.directions) == limit:
            break
