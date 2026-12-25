"""The numbers typed into interactive.html must match the stored results."""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "interactive.html").read_text()


def pred(run, pid):
    s = json.loads((ROOT / "results" / run / "summary.json").read_text())
    return {p["id"]: p for p in s["predictions"]}[pid]


def test_team_counts_match_results():
    pc = lambda run, pid, k: round(100 * pred(run, pid)[k])
    want = [[pc(r, p, "mean_b"), pc(r, p, "mean_a")] for r, p in (("c2c", "A1"), ("c2c", "A3"), ("c1", "C1"))]
    assert json.loads(re.search(r"TEAMS=(\[\[.*?\]\])", HTML)[1]) == want
    low, high = pc("c4", "R1", "mean_b"), pc("c4", "R1", "mean_a")
    d = [float(r["detect"]) for r in csv.DictReader((ROOT / "results/c4/worlds.csv").open()) if r["policy"] == "balanced" and r["T"] == "200"]
    even = round(100 * sum(d) / len(d))
    assert f"从 {low} 个增加到 {high} 个" in HTML and f"from {low} to {high}" in HTML
    assert f"有 {even} 个团队能发现" in HTML and f"{even} teams notice" in HTML


def test_differences_and_verdicts_match_results():
    for run, pid in (("c3", "M1"), ("c3", "M2"), ("c5", "L2"), ("c5", "L1")):
        assert f",{round(100 * pred(run, pid)['est'], 1)})" in HTML
    for run, ok in re.findall(r"\['(c\d\w?)',([01]),", HTML):
        v = json.loads((ROOT / "results" / run / "critique.json").read_text())["verdict"]
        assert (v == "ACCEPT") == (ok == "1"), run
    for run, pid in (("c2c", "A1"), ("c2c", "A3"), ("c1", "C1"), ("c6b", "H2"), ("c4", "R2"), ("c1", "P1")):
        assert f"{abs(100 * pred(run, pid)['est']):.1f}" in HTML
    for pid, lo_hi in (("G1", (40, 30)), ("G2", (19, 44)), ("G6", (75, 84))):
        p = pred("c6c", pid); assert (round(100 * p["mean_b"]), round(100 * p["mean_a"])) == lo_hi
        assert f"{lo_hi[0]}%→{lo_hi[1]}%" in HTML and f"{lo_hi[0]}% to {lo_hi[1]}%" in HTML
