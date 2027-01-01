import json
import math
import re
from datetime import date
from pathlib import Path

import pytest

from engine import analyze, arxiv, embed, export, frontier, gaps, llm, query, report, retrieve, stats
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

    def search(q, n, sort):
        calls.append(q)
        if len(calls) == 2:
            raise arxiv.ArxivError("network")
        return [_paper(i) for i in range(6)], 6

    got = retrieve.retrieve([["a b"], ["c"]], search=search)
    assert len(got.papers) == 6 and got.failed == ["network"]


def test_too_specific_concept_is_widened():
    def search(q, n, sort):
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
    assert analyze.analyze("q", [["x"]], [], embed.TfidfEmbedder()).items == []


def test_coverage_counts(protein):
    single, pairs = gaps.coverage(protein)
    for p in pairs:
        assert p.both + p.only_a == single[p.a] and p.both + p.only_b == single[p.b]


# --- live directions

TODAY = date(2026, 10, 20)


def _at(i, day, title, text):
    return Paper(f"2610.{i:05d}", title, text, ["A B"], day, day, "cs.SD")


def world():
    """A small field whose papers complain about slow sampling, and one outside paper that fixes it."""
    here = [_at(i, f"2026-0{1 + i % 9}-10", f"Speech enhancement with diffusion models, part {i}",
                "We study speech enhancement with diffusion models. However, diffusion models for speech enhancement suffer from high computational "
                f"cost because sampling needs many steps in setting {i}.") for i in range(24)]
    here.append(_at(90, "2026-10-01", "Testing speech enhancement", "We evaluate speech enhancement with diffusion models in cars. We find that the "
                    "denoiser fails on whispered speech and that larger models are worse."))
    here.append(_at(91, "2026-10-02", "A gap we fill", "Whispered speech enhancement remains unexplored. We propose a method for it with diffusion models."))
    outside = [_at(500 + i, "2026-09-01", f"Faster image synthesis via token pruning, part {i}",
                   f"We apply token pruning with diffusion models. Token pruning lowers the high computational cost of sampling in case {i}.") for i in range(40)]
    return here, outside


def _search(here, outside, log, both=0, growing=True):
    ends = []

    def search(q, n=80, sort="relevance"):
        log.append((q, sort))
        if "ANDNOT" in q:
            return outside, len(outside)
        if '"token pruning"' in q and "submittedDate" in q:
            end = re.search(r"TO (\d{8})", q).group(1)
            ends.append(end)
            return [], 90 if (end == max(ends)) == growing else 10  # the later window is the last year
        if '"token pruning"' in q:
            return here[:both], both
        return here, len(here)
    return search


def test_scan_reads_everything_from_the_search_it_is_given():
    here, outside = world()
    log = []
    s = frontier.scan(["speech enhancement"], _search(here, outside, log), embed.TfidfEmbedder(), TODAY)
    assert len(log) <= 20 and ("submittedDate" in {sort for _, sort in log})
    assert any("20261021" in q for q, _ in log)  # the window ends today, whatever today is
    assert s.newest == "2026-10-02" and s.outside == 40
    d = s.directions[0]
    assert d.method == "token pruning" and d.complaint == "cost" and d.shared == "diffusion models" and (d.both, d.now, d.before) == (0, 90, 10)
    assert d.offer.paper in outside and d.wanted.paper in here and "problem" in tag(d.wanted.text)
    assert [f.found.paper.arxiv_id for f in s.failures] == ["2610.00090"]


def test_a_gap_the_paper_fills_itself_is_not_a_direction():
    here, outside = world()
    s = frontier.scan(["speech enhancement"], _search(here, outside, []), embed.TfidfEmbedder(), TODAY)
    assert not any("unexplored" in f.found.text for f in s.failures)


def test_passing_mentions_and_good_news_are_not_failures():
    here, outside = world()
    here += [_at(93, "2026-10-05", "Adapting classifiers", "We study domain shift. We find that our probe fails on rotated digits and on most other "
                 "inputs we tried. We also run speech enhancement."),
             _at(94, "2026-10-06", "Speech enhancement under shift", "We study speech enhancement. These findings show that errors come from boundary "
                 "misalignment rather than feature degradation in every setting.")]
    s = frontier.scan(["speech enhancement"], _search(here, outside, []), embed.TfidfEmbedder(), TODAY)
    assert [f.found.paper.arxiv_id for f in s.failures] == ["2610.00090"]


def test_what_the_field_already_has_is_not_offered():
    here, outside = world()
    known = [_at(92 + i, "2026-08-01", "Token pruning in practice", "We use token pruning for speech enhancement.") for i in range(2)]
    s = frontier.scan(["speech enhancement"], _search(here + known, outside, []), embed.TfidfEmbedder(), TODAY)
    assert s.directions == []
    s = frontier.scan(["speech enhancement"], _search(here, outside, [], both=9), embed.TfidfEmbedder(), TODAY)  # only arXiv as a whole knows
    assert s.directions == [] and s.tried == [("token pruning", 9)]
    s = frontier.scan(["speech enhancement"], _search(here, outside, [], growing=False), embed.TfidfEmbedder(), TODAY)  # past its peak
    assert s.directions == []


def test_thin_fields_return_nothing():
    here, outside = world()
    s = frontier.scan(["speech enhancement"], _search(here[:5], outside, []), embed.TfidfEmbedder(), TODAY)
    assert s.directions == [] and s.failures == [] and s.recent == 5


@pytest.mark.parametrize("fail_from,failures,directions", [(2, 1, 1), (3, 1, 0), (6, 1, 0)])
def test_a_stall_partway_keeps_only_what_was_verified(fail_from, failures, directions):
    here, outside = world()
    inner, calls = _search(here, outside, []), []

    def search(q, n=80, sort="relevance"):
        calls.append(q)
        if len(calls) == 2 == fail_from or 2 < fail_from <= len(calls):
            raise arxiv.ArxivError("slow")
        return inner(q, n, sort)

    s = frontier.scan(["speech enhancement"], search, embed.TfidfEmbedder(), TODAY)
    assert s.partial and len(s.failures) == failures and len(s.directions) == directions


def test_a_crawling_arxiv_does_not_hold_the_reader():
    here, outside = world()
    log = []
    s = frontier.scan(["speech enhancement"], _search(here, outside, log), embed.TfidfEmbedder(), TODAY, patience=-1)
    assert len(log) == 1 and s.partial and len(s.failures) == 1 and s.directions == []


def test_report_contains_only_what_was_found(protein):
    """The first version proposed the same gradient-variance studies whatever the question was."""
    here, outside = world()
    s = frontier.scan(["speech enhancement"], _search(here, outside, []), embed.TfidfEmbedder(), TODAY)
    for zh in (True, False):
        text = report.markdown(protein, zh, scan=s)
        assert s.failures[0].found.text in text and "token pruning" in text
        for stale in ("gradient variance", "FID", "flow matching", "CIFAR"):
            assert not re.search(rf"\b{stale}\b", text, re.I)


def test_complaint_table_is_complete():
    for c in frontier.complaints().values():
        assert c["search"] and all(c[k][lang] for k in ("measure", "risk") for lang in ("zh", "en")) and c["zh"] and c["en"]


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
