import json
import math

import numpy as np
import pytest

from prl import briefing, critic, explorer, planner, stats
from prl.blindspot import run as R
from prl.cli import main
from prl.config import load
from prl.kb import KB


def test_boot_interval_covers_truth_at_nominal_rate():
    r = np.random.default_rng(0)
    hit = [lo <= 0 <= hi for _, lo, hi in (stats.boot_mean(r.normal(size=60), n=600, seed=i) for i in range(400))]
    assert .91 < np.mean(hit) < .98


@pytest.mark.parametrize("args,want", [
    ((.2, .1, .3, "greater", .05), "supported"), ((-.2, -.3, -.1, "greater", .05), "refuted"),
    ((.02, .01, .04, "greater", .05), "refuted"), ((.1, -.1, .3, "greater", .05), "inconclusive"),
    ((-.2, -.3, -.1, "less", .05), "supported"), ((0, -.02, .02, "equivalent", .05), "supported"),
    ((.2, .1, .3, "equivalent", .05), "refuted"), ((.04, .0, .08, "equivalent", .05), "inconclusive")])
def test_verdicts(args, want):
    assert stats.verdict(*args) == want


def test_kb_rejects_bad_records_and_detects_tampering(tmp_path):
    kb = KB(tmp_path); (tmp_path / "e.csv").write_text("1")
    kb.add("q", "question", "Q", {}, epistemic="hypothesis")
    with pytest.raises(ValueError, match="unresolved"):
        kb.add("f", "finding", "F", {}, epistemic="simulation", refs=["nope"], evidence=["e.csv"])
    with pytest.raises(ValueError, match="evidence"):
        kb.add("f", "finding", "F", {}, epistemic="simulation", refs=["q"])
    kb.add("f", "finding", "F", {}, epistemic="simulation", refs=["q"], evidence=["e.csv"])
    kb.add("q", "question", "Q2", {}, epistemic="hypothesis")
    assert KB(tmp_path).verify() == [] and KB(tmp_path).get("q")["version"] == 2
    (tmp_path / "e.csv").write_text("2"); assert "evidence changed" in KB(tmp_path).verify()[0]
    t = kb.path.read_text(); kb.path.write_text(t.replace('"title": "Q"', '"title": "X"', 1))
    assert any("hash chain" in b for b in KB(tmp_path).verify())


def test_planner_matches_hand_calculation_and_demands_a_catch_all():
    pr = {"a": .5, "b": .5}; assert planner.eig(pr, {"a": [1, 0], "b": [0, 1]}) == pytest.approx(1)
    assert planner.eig(pr, {"a": [.3, .7], "b": [.3, .7]}) == pytest.approx(0)
    with pytest.raises(ValueError, match="none_of_the_above"):
        planner.plan(pr, [])


def test_explorer_is_robust_to_dominance():
    q = lambda i, a, b: dict(id=i, title=i, ratings={c: [a, b] for c in explorer.CRITERIA})
    r = explorer.rank([q("lo", 1, 2), q("hi", 8, 9)], n=500)
    assert r[0]["id"] == "hi" and r[0]["p_first"] == 1


def test_config_requires_competing_falsifiable_hypotheses(lab):
    p = lab / "mini.toml"; t = p.read_text(); assert load(p)["id"] == "mini"
    p.write_text(t.replace('falsified_if = "x"', 'falsified_if = ""'))
    with pytest.raises(ValueError, match="falsified_if"):
        load(p)
    p.write_text(t.split('[[hypotheses]]\nid = "b"')[0] + t[t.index("[[predictions]]"):])
    with pytest.raises(ValueError, match="competing"):
        load(p)


def run_mini(lab):
    kb = KB(lab)
    if not kb.find("literature"):
        kb.add("literature:x", "literature", "x", {}, epistemic="fact")
    main(["--root", str(lab), "run", str(lab / "mini.toml")]); return lab / "results" / "mini"


def test_full_cycle_critic_and_reproduction(lab, capsys):
    d = run_mini(lab); c = json.loads((d / "critique.json").read_text()); by = {x["check"]: x for x in c["checks"]}
    for k in ("preregistration", "recomputation", "independent_implementation", "seed_reuse"):
        assert by[k]["passed"], by[k]
    kb = KB(lab); assert kb.verify() == []
    ids = [r["id"] for r in kb.log]; assert ids.index("prereg:mini") < ids.index("result:mini") < ids.index("critique:mini")
    main(["--root", str(lab), "reproduce", "mini"]); assert "byte-identical: True" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="already has"):
        main(["--root", str(lab), "run", str(lab / "mini.toml")])


def failing(d, kb=None):
    c = critic.critique(d, kb); return c["verdict"], {x["check"] for x in c["checks"] if not x["passed"]}


def test_critic_rejects_doctored_work(lab):
    d = run_mini(lab); kb = KB(lab); s0 = (d / "summary.json").read_text(); c0 = (d / "config.toml").read_text(); n0 = (d / "null.csv").read_text()
    s = json.loads(s0); s["predictions"][0]["est"] -= .3; (d / "summary.json").write_text(json.dumps(s))
    v, f = failing(d, kb); assert v == "REJECT" and "recomputation" in f              # inflated effect
    (d / "summary.json").write_text(s0)
    (d / "config.toml").write_text(c0.replace("sesoi = 0.0", "sesoi = 0.01"))
    v, f = failing(d, kb); assert v == "REJECT" and "preregistration" in f            # moved goalposts
    (d / "config.toml").write_text(c0)
    rows = R.read_csv(d / "null.csv"); [r.update(size="0.3") for r in rows]; R.write_csv(d / "null.csv", rows)
    v, f = failing(d, kb); assert v == "REJECT" and "test_size" in f                  # leaky test
    (d / "null.csv").write_text(n0)


def test_critic_demands_more_work_when_only_one_detector_agrees(lab):
    d = run_mini(lab); cfg = load(d / "config.toml"); rows = R.read_csv(d / "worlds.csv")
    for r in rows:   # detection falls for one test only, while the other tests show the opposite
        e = r["policy"] == "eig_model"; r.update(detect=".2" if e else ".6", detect_bf=".6" if e else ".2", detect_oracle=".6" if e else ".2")
    R.write_csv(d / "worlds.csv", rows); rows = R.read_csv(d / "worlds.csv")
    (d / "summary.json").write_text(json.dumps(dict(id="mini", predictions=R.analyse(cfg, rows, R.read_csv(d / "null.csv")), mechanism={})))
    v, f = failing(d); assert v == "REVISE" and "P:detector_dependence" in f


def test_yoked_policy_uses_other_campaigns(lab):
    cfg = load(lab / "mini.toml"); by = {p.name: p for p in R.policies(cfg)}; dom = R.get_domain("dose_response"); pt = np.repeat(dom.P[9:10], 30, 0)
    a = R.campaign(cfg, dom, pt, by["eig_model"], by, "main", 0); y = R.campaign(cfg, dom, pt, by["yoked"], by, "main", 0)
    assert not any((a.seq[i] == y.seq[i]).all() for i in range(30))


def test_briefing_numbers_come_from_results_and_fail_when_missing():
    n = {"c1": {"P1": {"est": -.2154}}}
    assert briefing.fill("{{c1.P1.est:+.1fpp}} points", n) == "-21.5 points"
    with pytest.raises(KeyError):
        briefing.fill("{{c1.P9.est}}", n)
