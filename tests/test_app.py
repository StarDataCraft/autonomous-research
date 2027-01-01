"""Drive the real interface end to end, with the network replaced."""
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from engine import arxiv, citations, embed, europepmc, export
from engine.models import Paper
from engine.sources import get as _source


def europepmc_reach():
    return _source("europepmc").reach

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ["read", "map", "evidence", "gaps", "test", "report"]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    st.cache_data.clear()
    st.cache_resource.clear()
    monkeypatch.setattr(embed, "load", lambda prefer_onnx=True: embed.TfidfEmbedder())
    monkeypatch.setattr(arxiv, "search", lambda q, n=80, sort="relevance": ([], 0))
    monkeypatch.setattr(europepmc, "search", lambda q, n=80, sort="relevance": ([], 0))  # the other library holds nothing, so arXiv is read
    monkeypatch.setattr(citations, "citation_counts", lambda ids, key="", timeout=0: {i: 7 for i in ids})


def app():
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=90).run()


def ok(at):
    assert not at.exception, at.exception[0].message
    return at


def view(at, name):
    return next(b for b in at.get("button_group") if b.key == "view").set_value([name]).run()


def text(at):
    return " ".join(m.value for m in at.markdown)


@pytest.mark.parametrize("lang", ["中文", "English"])
def test_every_view_of_an_example(lang):
    at = ok(app())
    at.session_state["lang"] = lang
    ok(at.run())
    ok(at.button(key="ex_protein-gnn").click().run())
    assert at.session_state["result"] is not None
    for name in VIEWS:
        at.session_state["view"] = name
        ok(at.run())


def test_search_star_note_and_restart(monkeypatch):
    pool = export.load_project((ROOT / "examples/rag-hallucination.json").read_bytes())["papers"]
    monkeypatch.setattr(arxiv, "search", lambda q, n=80, sort="relevance": (pool[:80], 1234))
    at = ok(app())
    at.text_area(key="question").set_value("检索增强能减少大语言模型的幻觉吗？").run()
    assert at.session_state["concepts"] == "retrieval augmented, large language model, hallucination"
    ok(next(b for b in at.button if b.label == "找论文").click().run())
    assert at.session_state["result"].items[0].paper.citations == 7
    first = at.session_state["result"].items[0].paper.arxiv_id
    ok(at.button(key=f"star_read_{first}").click().run())
    assert at.session_state["starred"] == {first}
    ok(at.text_area(key=f"note_read_{first}").set_value("重要").run())
    at.session_state["view"] = "report"
    ok(at.run())
    assert at.session_state["notes"] == {first: "重要"}
    ok(next(b for b in at.button if b.label == "换一个问题").click().run())
    assert at.session_state["result"] is None and at.session_state["question"] == ""


def test_arxiv_down_is_explained(monkeypatch):
    def down(q, n=80, sort="relevance"):
        raise arxiv.ArxivError("busy")

    monkeypatch.setattr(arxiv, "search", down)
    at = ok(app())
    at.text_area(key="question").set_value("graph neural networks for weather").run()
    ok(next(b for b in at.button if b.label == "找论文").click().run())
    assert "限流" in at.error[0].value
    assert at.button(key="ex_protein-gnn")  # the offline examples stay available


def test_unknown_chinese_terms_ask_for_english():
    at = ok(app())
    at.text_area(key="question").set_value("茶叶发酵有什么规律").run()
    assert "英文" in at.warning[0].value


def test_experiment_settles_when_the_evidence_does():
    at = ok(app())
    ok(at.button(key="ex_rag-hallucination").click().run())
    at.session_state["view"] = "test"
    ok(at.run())
    at.text_area(key="hypothesis").set_value("B beats A")
    at.number_input(key="effect").set_value(0.0)
    at.text_area(key="runs_a").set_value("10, 10, 10, 10")
    at.text_area(key="runs_b").set_value("11, 11, 11, 11")
    ok(at.run())
    assert "还不够" in at.info[0].value  # four wins is not yet enough to stop
    at.text_area(key="runs_a").set_value(", ".join(["10"] * 14))
    at.text_area(key="runs_b").set_value(", ".join(["11"] * 14))
    ok(at.run())
    assert at.success and "支持" in at.success[0].value
    at.session_state["view"] = "report"
    ok(at.run())
    assert "B beats A" in at.session_state["plan"]
    at.session_state["view"] = "test"
    ok(at.run())
    assert at.text_area(key="hypothesis").value == "B beats A"  # inputs survive leaving the view


def test_experiment_rejects_text_and_uneven_arms():
    at = ok(app())
    ok(at.button(key="ex_rag-hallucination").click().run())
    at.session_state["view"] = "test"
    ok(at.run())
    at.text_area(key="runs_a").set_value("10, oops")
    ok(at.run())
    assert at.error and "只填数字" in at.error[0].value
    at.text_area(key="runs_a").set_value("10, 11, 12")
    at.text_area(key="runs_b").set_value("11")
    ok(at.run())
    assert not at.exception and any("配对" in c.value for c in at.caption)


def test_track_record_is_shown_and_one_row_can_be_checked(monkeypatch):
    from test_engine import _search, world

    here, outside = world()
    log = []
    monkeypatch.setattr(arxiv, "search", _search(here, outside, log))
    at = ok(app())
    ok(at.button(key="ex_protein-gnn").click().run())
    at.session_state["view"] = "gaps"
    ok(at.run())
    assert any("战绩" in e.label for e in at.expander)
    row = next(b for b in at.button if (b.key or "").startswith("chk_"))
    ok(row.click().run())
    assert at.session_state["checked"] and any("现查" in m.value for m in at.markdown)


def test_directions_are_live_and_can_be_refreshed(monkeypatch):
    from test_engine import _search, world

    here, outside = world()
    log = []
    monkeypatch.setattr(arxiv, "search", _search(here, outside, log))
    at = ok(app())
    at.text_area(key="question").set_value("speech enhancement").run()
    ok(next(b for b in at.button if b.label == "找论文").click().run())
    at.session_state["view"] = "gaps"
    ok(at.run())
    assert any("查询时间" in c.value for c in at.caption) and "fails on whispered speech" in text(at)
    before = len(log)
    ok(at.run())
    assert len(log) == before  # looking again costs nothing
    ok(next(b for b in at.button if b.label == "重新查").click().run())
    assert len(log) > before
    assert "token pruning" in text(at)
    ok(at.button(key="dir_0").click().run())
    assert at.text_input(key="arm_b").value == "token pruning"
    at.session_state["view"] = "gaps"
    ok(at.run())
    ok(at.button(key="fail_0").click().run())
    assert at.session_state["view"] == "test" and "Testing speech enhancement" in at.text_area(key="hypothesis").value


def test_directions_survive_arxiv_being_down(monkeypatch):
    def down(q, n=80, sort="relevance"):
        raise arxiv.ArxivError("busy")

    at = ok(app())
    ok(at.button(key="ex_protein-gnn").click().run())
    monkeypatch.setattr(arxiv, "search", down)
    at.session_state["view"] = "gaps"
    ok(at.run())
    assert "限流" in at.error[0].value


def test_a_medical_question_is_read_in_europe_pmc(monkeypatch):
    pool = export.load_project((ROOT / "examples/rag-hallucination.json").read_bytes())["papers"]
    here = [Paper(f"MED:{i}", p.title, p.abstract, p.authors, p.published, p.updated, "Nature", "",
                  source="europepmc", link=f"https://europepmc.org/article/MED/{i}") for i, p in enumerate(pool[:60])]
    asked = []

    def epmc(q, n=80, sort="relevance"):
        asked.append(q)
        return here[:n], 1503

    monkeypatch.setattr(arxiv, "search", lambda q, n=80, sort="relevance": ([], 65))
    monkeypatch.setattr(europepmc, "search", epmc)
    at = ok(app())
    at.text_input(key="concepts").set_value("ammonia synthesis").run()
    ok(next(b for b in at.button if b.label == "找论文").click().run())

    assert at.session_state["source"] == "europepmc"  # arXiv holds 65 on this, Europe PMC 1,503
    assert asked and all("HAS_ABSTRACT:Y" in q and "ti:" not in q for q in asked)
    assert at.session_state["result"] is not None
    shown = " ".join(str(e.value) for group in (at.markdown, at.caption) for e in group)
    assert "论文信息来自 Europe PMC。" in shown  # the credit names the library that was actually read
    assert "Semantic Scholar" not in shown  # these counts are Europe PMC's own, not Semantic Scholar's
    assert at.session_state["result"].items[0].paper.citations is None or \
        at.session_state["result"].items[0].paper.citations != 7  # the arXiv-id lookup is not applied here
    assert "Europe PMC 共 1,503 篇" in shown and "arXiv 共" not in shown


def test_a_live_scan_is_written_in_the_language_of_the_library_it_reads(monkeypatch):
    """The interface hands frontier.scan a Source. Handing it the bare search function instead sent
    arXiv's `ti:` and `abs:` to Europe PMC, which answered something rather than refusing."""
    pool = export.load_project((ROOT / "examples/rag-hallucination.json").read_bytes())["papers"]
    here = [Paper(f"MED:{i}", p.title, p.abstract, p.authors, p.published, p.updated, "Nature", "",
                  source="europepmc", link=f"https://europepmc.org/article/MED/{i}") for i, p in enumerate(pool)]
    asked = []

    def epmc(q, n=80, sort="relevance"):
        asked.append((q, n))
        return here[:n], 1503

    monkeypatch.setattr(arxiv, "search", lambda q, n=80, sort="relevance": ([], 65))
    monkeypatch.setattr(europepmc, "search", epmc)
    at = ok(app())
    at.text_input(key="concepts").set_value("hallucination").run()
    ok(next(b for b in at.button if b.label == "找论文").click().run())
    asked.clear()
    at.session_state["view"] = "gaps"
    ok(at.run())

    assert asked, "the scan made no request"
    assert all("ti:" not in q and "abs:" not in q and "ANDNOT" not in q for q, _ in asked), asked[0][0]
    assert all("HAS_ABSTRACT:Y" in q for q, _ in asked)
    assert asked[0][1] == europepmc_reach()  # and it reads as much as this library allows, not arXiv's 250
