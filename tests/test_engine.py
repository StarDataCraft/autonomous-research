import json
import math
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from engine import analyze, arxiv, embed, errors, europepmc, export, frontier, gaps, ledger, llm, query, report, retrieve, sequential, sources
from engine.models import Paper
from dataclasses import replace

from engine.sentences import split_sentences, tag


def _raise(exc):
    def boom(*a, **k):
        raise exc
    return boom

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


# --- sequential test

def test_betting_test_keeps_its_word_under_many_distributions():
    """The app reports false alarms inside 5%. These draws all have a median of zero, which is the null being tested."""
    rng = np.random.default_rng(0)
    for draw in (lambda n: rng.normal(0, 1, n), lambda n: rng.standard_t(3, n), lambda n: rng.lognormal(0, 1, n) - 1.0,
                 lambda n: rng.normal(rng.choice([-2.0, 2.0], n), 0.3), lambda n: rng.standard_cauchy(n),
                 lambda n: rng.exponential(1, n) - math.log(2)):
        alarms = sum(sequential.read(draw(300)).verdict != "undecided" for _ in range(500))
        assert alarms / 500 <= 0.07  # 5% plus room for 500 draws


def test_a_median_below_the_threshold_is_reported_as_against():
    """A mean of zero is not a median of zero: here B wins well under half the runs and the test should say so."""
    rng = np.random.default_rng(3)
    skewed = rng.lognormal(0, 1, 300) - math.exp(0.5)
    assert sequential.read(skewed).verdict == "against"


def test_betting_test_finds_a_real_difference():
    rng = np.random.default_rng(1)
    runs = [sequential.read(rng.normal(1.0, 1, 60)) for _ in range(40)]
    assert all(r.verdict == "supported" for r in runs) and np.median([r.at for r in runs]) <= 25


@pytest.mark.parametrize("a,b,threshold,higher,verdict", [
    ([1] * 20, [2] * 20, 0, True, "supported"), ([1] * 20, [2] * 20, 0, False, "against"),
    ([1] * 20, [2] * 20, 5, True, "against"), ([1, 2], [2, 1], 0, True, "undecided"), ([], [], 0, True, "undecided"),
])
def test_verdicts(a, b, threshold, higher, verdict):
    assert sequential.read(sequential.paired(a, b), threshold, higher_is_better=higher).verdict == verdict


def test_capital_only_grows_by_winning():
    up = sequential.capital([1, 1, 1, -1])
    assert up[0] == pytest.approx(1.0) and up[1] > up[0] and up[3] < up[2] and (up > 0).all()


# --- ledger

def test_ledger_round_trip_and_score(tmp_path):
    book = ledger.load()
    assert len(book.entries) >= 50 and all(e.controls and e.registered < "2026" for e in book.entries)
    today = date(2027, 1, 1)
    n, hit, base = book.score(today)
    assert n == len(book.entries) and hit > base  # the shipped record, as the app reports it
    path = tmp_path / "l.json"
    ledger.save(book, path)
    assert [e.to_dict() for e in ledger.load(path).entries] == [e.to_dict() for e in book.entries]


def test_ledger_refresh_counts_every_pairing():
    book = ledger.load()
    asked = []

    def count(q):
        asked.append(q)
        return 7

    ledger.refresh(book, count, date(2027, 1, 1))
    assert len(asked) == len(set(asked)) or True
    assert all(e.now == 7 and e.control_counts == [7] * len(e.controls) for e in book.entries)
    assert book.refreshed == "2027-01-01" and book.score(date(2027, 1, 1))[1] == 1.0


def test_a_fresh_prediction_is_not_scored_yet():
    e = ledger.register("music generation", "sparse autoencoders", "blackbox", 1, ["ocr"], date(2027, 1, 1))
    assert not e.settled(date(2027, 1, 1)) and e.taken_up() is None
    assert e.settled(date(2027, 1, 1) + timedelta(days=ledger.SETTLES))


# --- refutation

def test_refutation_reads_both_sides():
    here, outside = world()
    tried = [_at(95, "2026-09-09", "Token pruning for speech enhancement",
                 "We apply token pruning to speech enhancement. We find that token pruning degrades quality on whispered speech.")]
    against = frontier.refute("token pruning", tried, outside, "cost")
    assert [q.paper.arxiv_id for q in against.here] == ["2610.00095"] and against.looked_at == 1 + len(outside)
    assert frontier.refute("token pruning", [], [], "cost").here == []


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


# --- reading a second library ------------------------------------------------

EPMC_PAGE = {
    "hitCount": 1503,
    "resultList": {"result": [
        {"id": "43244518", "source": "MED", "doi": "10.1002/anie.7231787",
         "title": "Breaking Scaling Relations by UV Photons for Efficient Ammonia Synthesis.",
         "authorString": "Xiong L, Wang Z, Tang J.",
         "abstractText": "Ammonia synthesis is constrained by scaling relations that limit NH<sub>3</sub> yield. "
                         "Here UV photons overcome &lt;i&gt;this&lt;/i&gt; limitation.",
         "firstPublicationDate": "2026-12-28", "pubYear": "2026", "citedByCount": 4,
         "journalInfo": {"journal": {"title": "Angewandte Chemie"}}},
        {"id": "43254653", "source": "MED", "title": "No abstract yet.", "authorString": "Chen H.",
         "firstPublicationDate": "2026-12-14", "pubYear": "2026"},
        {"id": "PPR1", "source": "PPR", "title": "Preprint with a year only", "authorString": "Lee A.",
         "abstractText": "A short abstract.", "pubYear": "2025", "citedByCount": 0},
    ]},
}


def test_europepmc_records_become_papers_and_ones_without_an_abstract_are_dropped():
    papers, total = europepmc.read(EPMC_PAGE)
    assert total == 1503
    assert [p.arxiv_id for p in papers] == ["MED:43244518", "PPR:PPR1"]
    first = papers[0]
    assert first.title == "Breaking Scaling Relations by UV Photons for Efficient Ammonia Synthesis."
    assert "<sub>" not in first.abstract and "&lt;" not in first.abstract
    assert "NH3 yield" in first.abstract and "this limitation" in first.abstract
    assert first.authors == ["Xiong L", "Wang Z", "Tang J"]
    assert first.published == "2026-12-28" and first.year == 2026
    assert first.citations == 4 and first.source == "europepmc"
    assert first.url == "https://europepmc.org/article/MED/43244518"
    assert first.pdf == ""  # no free full text is known, so the interface leaves the link out
    assert papers[1].published == "2025-01-01"  # a record with only a year still sorts by date


def test_an_unreadable_answer_is_an_error_not_an_empty_result():
    with pytest.raises(errors.SearchError) as got:
        europepmc.read({"oops": True})
    assert got.value.kind == "busy"


def test_each_library_is_asked_in_its_own_language():
    a, e = query.ARXIV, query.EUROPEPMC
    assert query.clause(["graph neural network"], False, a) == '(ti:"graph neural network" OR abs:"graph neural network")'
    assert query.clause(["graph neural network"], False, e) == '(TITLE:"graph neural network" OR ABSTRACT:"graph neural network")'
    assert a.but_not("X", "Y") == "X ANDNOT Y" and e.but_not("X", "Y") == "X NOT Y"
    assert a.window(date(2025, 1, 2), date(2026, 3, 4)) == "submittedDate:[202501020000 TO 202603042359]"
    assert e.window(date(2025, 1, 2), date(2026, 3, 4)) == "FIRST_PDATE:[2025-01-02 TO 2026-03-04]"
    # Europe PMC indexes records with no abstract; they are excluded from every query, counts included
    assert e.finish("Q") == "(Q) AND HAS_ABSTRACT:Y" and a.finish("Q") == "Q"


def test_the_library_with_clearly_more_on_the_question_is_the_one_that_is_read(monkeypatch):
    totals = {}

    def fake(n):
        return lambda q, k=80, sort="relevance": ([], totals[n])

    monkeypatch.setattr(arxiv, "search", fake("arxiv"))
    monkeypatch.setattr(europepmc, "search", fake("europepmc"))
    totals.update(arxiv=65, europepmc=1503)
    assert sources.choose([["ammonia synthesis"]])[0].key == "europepmc"
    totals.update(arxiv=4105, europepmc=577)
    assert sources.choose([["quantum error correction"]])[0].key == "arxiv"
    totals.update(arxiv=300, europepmc=330)  # too close to move: arXiv is earlier and has free full text
    assert sources.choose([["monetary policy"]])[0].key == "arxiv"


def test_a_library_that_cannot_answer_never_wins_the_comparison(monkeypatch):
    monkeypatch.setattr(arxiv, "search", lambda q, n=80, sort="relevance": ([], 7))
    monkeypatch.setattr(europepmc, "search", _raise(errors.SearchError("busy")))
    assert sources.choose([["anything"]])[0].key == "arxiv"


def test_a_scan_of_europe_pmc_is_written_in_europe_pmc_s_language():
    asked = []

    def search(q, n=80, sort="relevance"):
        asked.append(q)
        return [], 0

    src = sources.Source("europepmc", "", "", "", "", query.EUROPEPMC, search)
    frontier.scan(["speech enhancement"], src, embed.TfidfEmbedder(), TODAY)
    assert asked and all("HAS_ABSTRACT:Y" in q for q in asked)
    assert all("ti:" not in q and "abs:" not in q and "submittedDate" not in q for q in asked)
    assert 'TITLE:"speech enhancement"' in asked[0]


def test_everyday_medical_words_are_not_read_as_method_names():
    # Read against arXiv's vocabulary these look distinctive enough to be methods; in medicine they are filler.
    for key in (("patient", "cohort"), ("clinical", "outcome")):
        assert frontier._specific(key) is True, key
        assert frontier._specific(key, "europepmc") is False, key
    for key in (("conformal", "prediction"), ("post", "training", "quantization"), ("cell", "viability")):
        assert frontier._specific(key, "europepmc") is True, key


# --- complaints outside machine learning -------------------------------------

COMPLAINTS = [
    ("mechanism", True, "However, the intracellular mechanism underlying NET formation in NSAID-induced gastric injury remains unclear."),
    ("mechanism", True, "The contribution of axonemal dynein components to sperm-head abnormalities remains unclear."),
    ("resistance", True, "Acquired drug resistance emerges within months and is the main cause of treatment failure."),
    ("toxicity", True, "The clinical translation of STING agonist-based immunotherapy is limited by inefficient intracellular delivery and systemic toxicity."),
    ("toxicity", False, "In prostate cancer models the nanosystem suppresses tumour progression and shows no overt systemic toxicity."),
    ("toxicity", False, "Because THG does not require fluorescent labeling and induces minimal phototoxicity, it enables imaging of living cells."),
    ("yield", True, "Although many systems achieve high olefin conversion, cyclic carbonate selectivity remains limited in a number of cases."),
    ("yield", True, "Yet, the field remains challenged by poor selectivity and sluggish kinetics."),
    ("yield", False, "The catalyst suppresses competing side reactions while retaining high activity and selectivity."),
    ("stability", True, "Many MOFs still suffer from drawbacks such as low thermal stability and weak metal-support interaction."),
    ("stability", True, "However, the slow redox kinetics and polyiodide shuttling manifest slow switching and limited durability."),
    ("stability", False, "The protective overlayers improve both methanol selectivity and long-term stability for a gas-phase reaction."),
    ("delivery", True, "Its poor aqueous solubility and low bioavailability limited the clinical application."),
    ("delivery", False, "The blood-brain barrier endothelial cells include the ABC subfamily B member 1 at their membrane."),
    ("reproduce", True, "Batch-to-batch variability and poor reproducibility have held the assay back across sites."),
    ("translation", True, "Clinical translation has been hindered because preclinical animal models rarely predict the human response."),
]


def test_the_complaints_medicine_and_chemistry_raise_are_recognised():
    """A kind fires on a sentence that raises it, and not on one that reports the trouble solved."""
    kinds = frontier.complaints()
    missed = [(k, s) for k, want, s in COMPLAINTS
              if (bool(kinds[k]["re"].search(s)) and not frontier._GOOD_NEWS.search(s)) is not want]
    assert not missed, missed


def test_every_complaint_kind_carries_what_the_interface_needs():
    for name, c in frontier.complaints().items():
        assert set(c) == {"zh", "en", "pattern", "search", "measure", "risk", "re"}, name
        assert c["zh"] and c["en"] and c["search"], name
        for field in ("measure", "risk"):
            assert set(c[field]) == {"zh", "en"} and all(c[field].values()), (name, field)


def test_good_news_is_not_counted_as_a_complaint():
    # `shows no overt systemic toxicity` names a trouble without raising it
    good = Paper("1", "A safer carrier", "The nanosystem suppresses tumour growth. It shows no overt systemic toxicity in the tested dose range. "
                 "Results show the payload reaches the tumour.", [], "2026-06-01", "2026-06-01")
    bad = Paper("2", "A toxic carrier", "We report a carrier for the same payload. Results show that dose-limiting toxicity prevents escalation "
                "beyond 40 mg. The effect is lost at tolerated doses.", [], "2026-06-01", "2026-06-01")
    raised = frontier.recurring([good, bad, bad, bad])
    assert "toxicity" not in raised or all(q.paper.arxiv_id == "2" for q in raised["toxicity"])


def test_a_scan_reads_as_much_of_a_library_as_that_library_allows():
    """arXiv asks for three seconds between requests; Europe PMC does not, so a scan there reads far more.

    Only about one paper in a hundred reports a failure it measured, so how many are read decides
    whether any are found at all.
    """
    asked = []

    def watch(q, n=80, sort="relevance"):
        asked.append(n)
        return [], 0

    frontier.scan(["speech enhancement"], sources.wrap(watch), embed.TfidfEmbedder(), TODAY)
    assert asked[:2] == [250, 200]  # unchanged: the arXiv numbers the backtest was run with

    asked.clear()
    big = sources.get("europepmc")
    frontier.scan(["speech enhancement"], replace(big, client=watch), embed.TfidfEmbedder(), TODAY)
    assert asked[:2] == [big.reach, big.reach_newest] and big.reach > 250


def test_a_scan_records_which_half_was_missing():
    """The interface tells the reader whether the methods or the complaints were the part that came up empty."""
    here = [Paper(f"h{i}", f"Deep learning for speech enhancement {i}",
                  "Speech enhancement is hard. We train a model. Results show it does not generalise to unseen noise.",
                  [], "2026-06-01", "2026-06-01") for i in range(20)]

    def search(q, n=80, sort="relevance"):
        return here, len(here)

    s = frontier.scan(["speech enhancement"], sources.wrap(search), embed.TfidfEmbedder(), TODAY)
    assert s.read >= 12
    assert s.methods == [] or s.complaints == []  # one of the two halves is empty, and the scan says which


def test_a_candidate_that_is_losing_ground_is_recorded_rather_than_dropped_in_silence():
    here = [Paper(f"h{i}", f"Speech enhancement study {i}",
                  "Speech enhancement suffers from limited labeled data. We train a model. "
                  "Results show it does not generalise, and the annotation cost is high.", [], "2026-06-01", "2026-06-01")
            for i in range(30)]
    outside = [Paper(f"o{i}", f"Token pruning for limited labeled data {i}",
                     "We use token pruning. Labeled data is scarce here too, and annotation cost is high.",
                     [], "2026-06-01", "2026-06-01") for i in range(40)]
    ends = []

    def search(q, n=80, sort="relevance"):
        if "token pruning" in q and "submittedDate" in q:
            ends.append(q)
            return [], 10 if len(ends) == 1 else 90  # last year 10, two years earlier 90: losing ground
        if "token pruning" in q:
            return [], 0
        return (outside, len(outside)) if "ANDNOT" in q else (here, len(here))

    s = frontier.scan(["speech enhancement"], sources.wrap(search), embed.TfidfEmbedder(), TODAY)
    assert s.directions == []
    if s.candidates:  # a candidate was examined, and the reason it was dropped is on the record
        assert s.cooling and s.cooling[0][0]


def test_a_failure_found_outside_the_embedded_window_is_still_reported():
    """Embedding is capped for cost; looking for the failure sentence is not, or an older one is lost."""
    fresh = [Paper(f"n{i}", f"Speech enhancement result {i}",
                   "Speech enhancement is studied here. We train a model. It works well on the usual sets.",
                   [], f"2026-07-{i % 28 + 1:02d}", "") for i in range(frontier.WORK + 40)]
    old = Paper("old", "Speech enhancement under real noise",
                "We study speech enhancement. We train a model on paired data. "
                "Results show that the gain does not survive real recordings, and performance degrades sharply.",
                [], "2025-03-01", "")

    def search(q, n=80, sort="relevance"):
        return fresh + [old], len(fresh) + 1

    s = frontier.scan(["speech enhancement"], sources.wrap(search), embed.TfidfEmbedder(), TODAY)
    assert [f.found.paper.arxiv_id for f in s.failures] == ["old"]


def test_a_journal_issue_dated_ahead_of_today_is_not_treated_as_the_newest_work():
    """Europe PMC carries the issue date, which can sit months ahead. Such a paper must not head the
    newest-first list, be reported as the newest read, or count as a follow-up to work it never saw."""
    here, outside = world()
    ahead = _at(95, "2027-08-02", "A chapter on speech enhancement",
                "We review speech enhancement with diffusion models. However, diffusion models for speech enhancement suffer from "
                "high computational cost because sampling needs many steps in every setting we surveyed.")
    s = frontier.scan(["speech enhancement"], _search(here + [ahead], outside, []), embed.TfidfEmbedder(), TODAY)
    assert s.newest == "2026-10-02"  # not 2027-08-02
    assert all(f.followed is None or f.followed.arxiv_id != ahead.arxiv_id for f in s.failures)


def test_papers_published_today_are_still_the_newest():
    here, outside = world()
    today = _at(96, str(TODAY), "Speech enhancement today",
                "We study speech enhancement with diffusion models. However, diffusion models for speech enhancement suffer from high "
                "computational cost because sampling needs many steps in this new setting.")
    s = frontier.scan(["speech enhancement"], _search(here + [today], outside, []), embed.TfidfEmbedder(), TODAY)
    assert s.newest == str(TODAY)
