"""Rank, diversify, group and read the retrieved papers."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Callable, List, Sequence

import numpy as np

from .models import Cluster, Item, Paper, Result
from .query import Concept, _BREAKS, _GENERIC, has_cjk, mentions, stem, words
from .sentences import read_abstract

_LABEL_STOP = _BREAKS | _GENERIC


@lru_cache(maxsize=4)
def _background(which: str = "arxiv") -> dict:
    """How common each word stem is in one library, so labels and method names avoid its stock vocabulary.

    Medicine writes `patient` and `cohort` as often as computing writes `model`; one table
    would call the other library's everyday words rare, and turn them into method names.
    """
    name = "background.json" if which == "arxiv" else f"background_{which}.json"
    path = Path(__file__).with_name(name)
    if not path.exists():
        path = Path(__file__).with_name("background.json")
    return json.loads(path.read_text(encoding="utf-8"))["df"]


def _rarity(key: Sequence[str], which: str = "arxiv") -> float:
    """0 for words in a tenth of all abstracts or more, 1 for words in one of a thousand."""
    df = _background(which)
    return float(np.mean([min(1.0, max(0.0, math.log10(1000 / max(10, df.get(w, 10))) / 2)) for w in key]))


def _bm25(question: str, papers: Sequence[Paper]) -> np.ndarray:
    docs = [Counter(stem(w) for w in words(f"{p.title} {p.title} {p.abstract}")) for p in papers]
    lengths = np.array([sum(d.values()) for d in docs], dtype=float)
    mean = max(1.0, float(lengths.mean()))
    scores = np.zeros(len(papers))
    for term in {stem(w) for w in words(question) if w not in _BREAKS}:
        tf = np.array([d.get(term, 0) for d in docs], dtype=float)
        df = int((tf > 0).sum())
        if df:
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            scores += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * lengths / mean))
    return scores


def _scale(x: np.ndarray) -> np.ndarray:
    span = float(x.max() - x.min()) if x.size else 0.0
    return (x - x.min()) / span if span > 1e-9 else np.ones_like(x)


def mmr(relevance: np.ndarray, vecs: np.ndarray, k: int, lam: float) -> List[int]:
    """Maximal marginal relevance over similarities scaled to the same 0–1 range."""
    sims = vecs @ vecs.T
    off = sims[~np.eye(len(sims), dtype=bool)]
    if off.size:
        sims = (sims - off.min()) / max(1e-9, off.max() - off.min())
    chosen = [int(np.argmax(relevance))]
    closest = sims[chosen[0]].copy()
    while len(chosen) < min(k, len(relevance)):
        score = lam * relevance - (1 - lam) * closest
        score[chosen] = -np.inf
        best = int(np.argmax(score))
        chosen.append(best)
        closest = np.maximum(closest, sims[best])
    return chosen


def _cluster(vecs: np.ndarray) -> np.ndarray:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = len(vecs)
    if n < 8:
        return np.zeros(n, dtype=int)
    options = []
    for k in range(3 if n >= 12 else 2, min(7, n // 4) + 1):
        for seed in (7, 8):
            labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(vecs)
            if len(set(labels)) > 1:
                smallest = min(Counter(labels).values())
                # Groups of three or more are worth naming; accept smaller ones only if nothing else works.
                options.append((min(smallest, 3), silhouette_score(vecs, labels, metric="cosine"), -k, seed, labels))
    return max(options, key=lambda o: o[:4])[4] if options else np.zeros(n, dtype=int)


def _terms(groups: List[List[Paper]], concepts: Sequence[Concept], k: int = 3, which: str = "arxiv") -> List[List[str]]:
    """Title words and word pairs that set each group apart from the others and from arXiv at large."""
    asked = {stem(w) for c in concepts for alt in c for w in words(alt)}
    surface: dict = {}
    titled: List[set] = []
    counts: List[Counter] = []
    for group in groups:
        seen: Counter = Counter()
        in_title = set()
        for p in group:
            inside = set()
            for text in (p.title, p.abstract):
                for piece in re.split(r"[.,:;!?()\[\]]", text):
                    toks = words(piece)
                    for size in (1, 2):
                        for i in range(len(toks) - size + 1):
                            gram = toks[i:i + size]
                            if any(w in _LABEL_STOP or len(w) < 3 or w.isdigit() for w in gram):
                                continue
                            key = tuple(stem(w) for w in gram)
                            if set(key) <= asked:  # the question itself does not tell groups apart
                                continue
                            surface.setdefault(key, Counter())[" ".join(gram)] += 1
                            inside.add(key)
                            if text is p.title:
                                in_title.add(key)
            seen.update(inside)
        counts.append(seen)
        titled.append(in_title)
    labels = []
    for gi, seen in enumerate(counts):
        size = len(groups[gi])
        rest = max(1, sum(len(g) for j, g in enumerate(groups) if j != gi))
        scored = []
        for key, n in seen.items():
            if n < 2 and size > 2:
                continue
            others = sum(c[key] for j, c in enumerate(counts) if j != gi)
            lift = (n / size) / (others / rest + 0.08)
            weight = n / size * math.log1p(lift) * _rarity(key, which)
            weight *= (1.5 if len(key) == 2 else 1.0) * (1.0 if key in titled[gi] else 0.35)
            scored.append((weight, key))
        picked: List[tuple] = []
        for weight, key in sorted(scored, key=lambda t: (-t[0], t[1])):
            if weight > 0 and not any(set(key) & set(other) for other in picked):
                picked.append(key)
            if len(picked) == k:
                break
        labels.append([surface[key].most_common(1)[0][0] for key in picked])
    return labels


def analyze(question: str, concepts: Sequence[Concept], pool: Sequence[Paper], embed: Callable, k: int = 30,
            lam: float = 0.75, max_embed: int = 160, background: str = "arxiv") -> Result:
    pool = list({p.arxiv_id: p for p in reversed(pool) if p.title and p.abstract}.values())[::-1]
    if not pool:
        return Result(question, list(concepts), [], [], [], getattr(embed, "name", "?"))
    flat = " ".join(alt for c in concepts for alt in c)
    target = flat if has_cjk(question) or not words(question) else question

    considered = pool
    if len(pool) > max_embed:
        order = np.argsort(-_bm25(f"{target} {flat}", pool), kind="stable")[:max_embed]
        considered = [pool[i] for i in order]
    texts = [f"{p.title}. {p.abstract}" for p in considered]
    vecs = embed([target] + texts)
    qvec, docs = vecs[0], vecs[1:]
    sims = docs @ qvec

    found = [[ci for ci, c in enumerate(concepts) if mentions(t, c)] for t in texts]
    share = np.array([len(f) / max(1, len(concepts)) for f in found])
    relevance = 0.7 * _scale(sims) + 0.3 * share

    picked = mmr(relevance, docs, k, lam)
    picked.sort(key=lambda i: -relevance[i])
    sel = docs[picked]
    labels = _cluster(sel)
    # Number the groups by size so group 1 is always the largest.
    rank = {lab: i for i, (lab, _) in enumerate(Counter(labels).most_common())}
    labels = np.array([rank[lab] for lab in labels])
    kinds = len(rank)
    centers = np.stack([sel[labels == c].mean(axis=0) for c in range(kinds)])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True).clip(min=1e-9)
    to_center = sel @ centers.T

    all_sims = np.sort(sel @ docs.T, axis=1)[:, ::-1]
    near = all_sims[:, 1:6]
    distinct = 1 - near.mean(axis=1) if near.size else np.zeros(len(picked))
    bridge = np.zeros(len(picked))
    if kinds > 1:
        own = to_center[np.arange(len(picked)), labels]
        rest = to_center.copy()
        rest[np.arange(len(picked)), labels] = -1
        bridge = rest.max(axis=1) - own  # near 0: as close to another group as to its own

    xy = _plane(sel)
    items = [Item(n=pos + 1, paper=considered[i], cluster=int(labels[pos]), relevance=float(relevance[i]),
                  similarity=float(sims[i]), distinct=float(distinct[pos]), bridge=float(bridge[pos]), concepts=found[i],
                  sentences=read_abstract(considered[i].abstract), x=float(xy[pos, 0]), y=float(xy[pos, 1]))
             for pos, i in enumerate(picked)]
    groups = [[it.paper for it in items if it.cluster == c] for c in range(kinds)]
    names = _terms(groups, concepts, which=background)
    clusters = []
    for c in range(kinds):
        members = [pos for pos in range(len(items)) if labels[pos] == c]
        rep = max(members, key=lambda pos: to_center[pos, c])
        clusters.append(Cluster(id=c, terms=names[c], members=[pos + 1 for pos in members], representative=rep + 1))
    return Result(question, [list(c) for c in concepts], items, clusters, pool, getattr(embed, "name", "?"),
                  {"considered": len(considered)})


def _plane(vecs: np.ndarray) -> np.ndarray:
    if len(vecs) < 3:
        return np.array([[i, 0.0] for i in range(len(vecs))], dtype=float).reshape(-1, 2)
    centered = vecs - vecs.mean(axis=0)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    xy = u[:, :2] * s[:2]
    return xy / np.abs(xy).max().clip(min=1e-9)


def top_distinct(result: Result, k: int = 5) -> List[Item]:
    """Unusual for this set, among the more relevant half."""
    half = result.items[: max(k, math.ceil(len(result.items) / 2))]
    return sorted(half, key=lambda it: -it.distinct)[:k]


def top_bridges(result: Result, k: int = 5) -> List[Item]:
    if len(result.clusters) < 2:
        return []
    near = [it for it in result.items if it.n not in {c.representative for c in result.clusters}]
    return sorted(near[: max(k, math.ceil(len(near) * 0.7))], key=lambda it: -it.bridge)[:k]


def second_cluster(result: Result, it: Item) -> int | None:
    """The other group a bridge paper sits closest to, judged on the map."""
    others = [c for c in result.clusters if c.id != it.cluster]
    if not others:
        return None

    def gap(c: Cluster) -> float:
        xs = [(result.item(n).x, result.item(n).y) for n in c.members]
        return min(math.hypot(it.x - x, it.y - y) for x, y in xs)

    return min(others, key=gap).id
