import json
import math
import re
from pathlib import Path

import pytest

from engine import analyze, arxiv, embed, export, gaps, llm, query, report, retrieve, stats
from engine.models import Paper
from engine.sentences import split_sentences, tag

ROOT = Path(__file__).resolve().parents[1]


def example(name):
    d = export.load_project((ROOT / "examples" / f"{name}.json").read_bytes())
    return analyze.analyze(d["question"], d["concepts"], d["papers"], embed.TfidfEmbedder(), k=d["k"])


@pytest.fixture(scope="module")
def protein():
    return example("protein-gnn")


# --- questions and queries

@pytest.mark.parametrize("question,expected", [
    ("Graph neural networks for protein structure prediction", "graph neural networks, protein structure prediction"),
    ("Does retrieval-augmented generation reduce hallucination in large language models?",
     "retrieval augmented generation, hallucination, large language models"),
    ("Flow matching vs diffusion: small-batch stability and gradient variance",
     "flow matching, diffusion, small batch, stability, gradient variance"),
    ("大语言模型的幻觉能靠检索增强解决吗", "large language model, hallucination, retrieval augmented"),
    ("Does data contamination inflate LLM benchmark scores?", "data contamination, llm benchmark scores"),
    ("", ""), ("今天吃什么", ""),
])
def test_concepts(question, expected):
    assert query.format_concepts(query.extract_concepts(question)) == expected


def test_queries_never_leave_bare_words():
    concepts = query.parse_concepts('graph neural network | GNN, protein"; structure) OR all:x')
    for q in query.plan_queries(concepts, ["cs.LG"], 2020):
        assert q.count("(") == q.count(")") and q.count('"') % 2 == 0
        bare = re.sub(r'(ti|abs|cat):("[^"]*"|[\w.\-*]+)|submittedDate:\[\d+ TO \d+\]|AND|OR|[()\s]', "", q)
        assert bare == ""


def test_mentions_uses_word_boundaries_and_plurals():
    assert query.mentions("We train graph neural networks.", ["graph neural network"])
    assert query.mentions("the variance of the gradient is high", ["gradient variance"])
    assert not query.mentions("A distribution over hardware.", ["hard"])
    assert not query.mentions("The gradient is small. Variance is another matter.", ["gradient variance"])


# --- arXiv client

FEED = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" xmlns:arxiv="http://arxiv.org/schemas/atom" xmlns="http://www.w3.org/2005/Atom">
<opensearch:totalResults>1616</opensearch:totalResults>
<entry><id>http://arxiv.org/abs/2510.23015v1</id><title>Coupled  Flow
 Matching</title><updated>2025-10-27T05:22:35Z</updated><summary>We introduce X.</summary><published>2025-10-27T05:22:35Z</published>
<arxiv:primary_category term="stat.ML"/><author><name>Wenxi Cai</name></author></entry>
<entry><id>http://arxiv.org/abs/hep-th/9812056v3</id><title>Old</title><updated>1999-01-01T00:00:00Z</updated><summary>S.</summary>
<published>1998-12-07T00:00:00Z</published></entry></feed>"""


class Reply:
    def __init__(self, status, text="", headers=None):
        self.status_code, self.text, self.headers = status, text, headers or {}


def test_parse_feed():
    papers, total = arxiv.parse_feed(FEED)
    assert total == 1616 and [p.arxiv_id for p in papers] == ["2510.23015", "hep-th/9812056"]
    assert papers[0].title == "Coupled Flow Matching" and papers[0].category == "stat.ML" and papers[1].year == 1998


def test_retries_then_succeeds(monkeypatch):
    replies = [Reply(429, headers={"Retry-After": "0"}), Reply(503), Reply(200, FEED)]
    monkeypatch.setattr(arxiv.requests, "get", lambda *a, **k: replies.pop(0))
    assert len(arxiv.search("x")[0]) == 2


def test_busy_is_reported(monkeypatch):
    monkeypatch.setattr(arxiv.requests, "get", lambda *a, **k: Reply(429, headers={"Retry-After": "0"}))
    with pytest.raises(arxiv.ArxivError) as e:
        arxiv.search("x")
    assert e.value.kind == "busy"


def _paper(i, text="Graph models fold proteins. However, they fail on long chains."):
    return Paper(f"2401.{i:05d}", f"Title {i}", text, ["A B"], "2024-01-01", "2024-01-01", "cs.LG")


def test_partial_failure_keeps_results():
    calls = []

    def search(q, n):
        calls.append(q)
        if len(calls) == 2:
            raise arxiv.ArxivError("network")
        return [_paper(i) for i in range(6)], 6

    got = retrieve.retrieve([["a b"], ["c"]], search=search)
    assert len(got.papers) == 6 and got.failed == ["network"]


def test_too_specific_concept_is_widened():
    def search(q, n):
        return ([_paper(i) for i in range(9)], 9) if '"beta gamma"' in q else ([], 0)

    got = retrieve.retrieve([["alpha beta gamma"]], search=search)
    assert got.relaxed and len(got.papers) == 9


# --- sentences

def test_split_keeps_abbreviations_and_decimals():
    text = "We use data, e.g. ImageNet, from Smith et al. (2020). It gains 3.5 points. Then we stop."
    assert len(split_sentences(text)) == 3
    assert split_sentences("This is a known phenomenon.Recently, models improved. See Node.js and v2.Next here.")[1] == "Recently, models improved."


@pytest.mark.parametrize("sentence,wanted,unwanted", [
    ("However, existing methods fail on long sequences.", "problem", "open"),
    ("We propose a unified framework that avoids mode collapse without added cost.", "claim", "problem"),
    ("It remains unclear whether these gains transfer to larger models.", "open", "number"),
    ("Our method improves accuracy by 4.2% over the baseline.", "number", "problem"),
    ("The signal is band-limited.", None, "problem"),
    ("We not only benchmark frequencies across models, but also critically assess the effectiveness of several methods.", None, "problem"),
    ("We discuss open problems and future directions.", None, "open"),
])
def test_tags(sentence, wanted, unwanted):
    tags = tag(sentence)
    assert (wanted is None or wanted in tags) and unwanted not in tags


def test_problem_tagger_on_labelled_sample():
    """Blind result when written: precision 13/21, recall 13/21 (the previous rules: 6/13 and 6/21)."""
    rows = json.loads((ROOT / "tests/problem_sentences.json").read_text())["rows"]
    hit = [bool({"problem", "open"} & set(tag(r["text"]))) for r in rows]
    both = sum(h and r["problem"] for h, r in zip(hit, rows))
    assert both / sum(hit) >= 0.6 and both / sum(r["problem"] for r in rows) >= 0.6


# --- analysis

def test_result_is_consistent(protein):
    assert [it.n for it in protein.items] == list(range(1, len(protein.items) + 1))
    assert sorted(n for c in protein.clusters for n in c.members) == [it.n for it in protein.items]
    assert all(c.representative in c.members for c in protein.clusters)
    assert all(math.isfinite(v) for it in protein.items for v in (it.x, it.y, it.relevance, it.distinct, it.bridge))


def test_tiny_and_duplicate_pools():
    for n in (1, 2, 3, 7):
        r = analyze.analyze("fold proteins", [["protein"]], [_paper(i % 5) for i in range(n)], embed.TfidfEmbedder())
        assert len(r.items) == min(n, 5)
        gaps.leads(r, embed.TfidfEmbedder())
    assert analyze.analyze("q", [["x"]], [], embed.TfidfEmbedder()).items == []


def test_leads_come_from_the_papers(protein):
    """The first version proposed the same gradient-variance studies whatever the question was."""
    found = gaps.leads(protein, embed.TfidfEmbedder())
    assert found
    for lead in found:
        for n, quote in lead.quotes:
            assert quote in [s.text for s in protein.item(n).sentences]
        if lead.kind == "transfer":
            first, second = (protein.item(n).paper.published for n in lead.cites)
            assert first <= second
    text = report.markdown(protein, False, embed=embed.TfidfEmbedder())
    for stale in ("gradient variance", "FID", "flow matching", "CIFAR"):
        assert not re.search(rf"\b{stale}\b", text, re.I)


def test_wording_differences_are_not_reported_as_gaps():
    a = [_paper(i, "We measure data contamination of LLM benchmark suites in detail.") for i in range(8)]
    b = [_paper(i + 50, "We study LLM benchmark scores and how they vary.") for i in range(4)]
    r = analyze.analyze("contamination", [["data contamination"], ["llm benchmark scores"]], a + b, embed.TfidfEmbedder())
    assert gaps.coverage(r)[1][0].both == 0
    assert not [lead for lead in gaps.leads(r) if lead.kind == "pair"]
    c = [_paper(i + 70, "Protein folding with long chains.") for i in range(8)]
    r = analyze.analyze("x", [["data contamination"], ["protein folding"]], a + c, embed.TfidfEmbedder())
    assert [lead for lead in gaps.leads(r) if lead.kind == "pair"]


def test_coverage_counts(protein):
    single, pairs = gaps.coverage(protein)
    for p in pairs:
        assert p.both + p.only_a == single[p.a] and p.both + p.only_b == single[p.b]


# --- statistics

@pytest.mark.parametrize("effect,n", [(0.2, 394), (0.5, 64), (0.8, 26), (1, 17), (2, 6)])
def test_runs_needed_matches_published_tables(effect, n):
    assert stats.runs_needed(effect, 1) == n


def test_power_is_finite_and_monotone():
    values = [stats.power(0.8, 1, n) for n in range(2, 600)]
    assert all(b >= a - 1e-9 for a, b in zip(values, values[1:])) and values[-1] == pytest.approx(1)


@pytest.mark.parametrize("a,b,threshold,higher,label", [
    ([10, 10.1, 9.9, 10], [12, 12.1, 11.9, 12], 1, True, "supported"), ([10, 10.1, 9.9, 10], [12, 12.1, 11.9, 12], 1, False, "against"),
    ([10, 10.1, 9.9, 10], [10.2, 10.3, 10.1, 10.2], 1, True, "too_small"), ([10, 14, 6], [12, 16, 8], 1, True, "inconclusive"),
    ([1, 1], [1, 1], 0, True, "inconclusive"),
])
def test_judge(a, b, threshold, higher, label):
    assert stats.judge(a, b, threshold, higher).label == label


def test_numbers_reject_typos():
    assert stats.parse_numbers("1.5, 2　3；4") == [1.5, 2, 3, 4]
    for bad in ("1, x", "nan, 2", "1 inf"):
        with pytest.raises(ValueError):
            stats.parse_numbers(bad)


# --- export

def test_project_round_trip(protein):
    star = protein.items[0].paper.arxiv_id
    raw = export.project_json(protein.question, protein.concepts, protein.pool, {star}, {star: "读一下"}, 30, "2027-01-01")
    d = export.load_project(raw)
    assert d["papers"] == protein.pool and d["starred"] == {star} and d["notes"] == {star: "读一下"}


@pytest.mark.parametrize("raw", ["", "[]", "{}", '{"format":"autonomous-research/2"}', b"\xff\xfe",
                                 '{"format":"autonomous-research/2","question":"q","concepts":[],"papers":[{"arxiv_id":"x\\" onclick=1","title":"t"}]}'])
def test_bad_projects_are_refused(raw):
    with pytest.raises(ValueError):
        export.load_project(raw)


def test_bibtex_keys_are_unique_and_csv_is_inert():
    papers = [_paper(i) for i in range(3)]
    papers[0].title = "=HYPERLINK(1)"
    bib = export.bibtex(papers)
    keys = [line for line in bib.splitlines() if line.startswith("@")]
    assert len(set(keys)) == 3
    r = analyze.analyze("fold", [["protein"]], papers, embed.TfidfEmbedder())
    assert "'=HYPERLINK" in export.table_csv(r.items, {c.id: "g" for c in r.clusters}, {}, [])


# --- language model

def test_citation_check():
    valid, bad, bare = llm.check_citations("# Title\nThis is supported by evidence [1, 3].\nThis claim has no source at all here. Another is fine [9].", 5)
    assert valid == [1, 3] and bad == [9] and bare == ["This claim has no source at all here."]


def test_provider_calls(monkeypatch, protein):
    seen = []

    class R:
        status_code = 200

        def __init__(self, body):
            self.body = body

        def json(self):
            return self.body

    def request(method, url, headers, timeout, **kw):
        seen.append((method, url, headers, kw))
        if "anthropic" in url:
            return R({"content": [{"type": "thinking", "thinking": "x"}, {"type": "text", "text": "ok [1]"}]})
        return R({"choices": [{"message": {"content": "ok [1]"}}]})

    monkeypatch.setattr(llm.requests, "request", request)
    for provider in llm.PROVIDERS:
        assert llm.write_brief(protein, provider, "k", "m", "en") == "ok [1]"
    assert all("temperature" not in kw["json"] for *_, kw in seen)
    assert seen[0][2]["anthropic-version"] == "2026-10-21"


def test_errors_never_carry_the_key(monkeypatch):
    def boom(*a, **k):
        raise llm.requests.ConnectionError("Bearer sk-secret")

    monkeypatch.setattr(llm.requests, "request", boom)
    with pytest.raises(llm.LLMError) as e:
        llm.list_models("OpenAI", "sk-secret")
    assert "secret" not in str(e.value) and e.value.__cause__ is None
