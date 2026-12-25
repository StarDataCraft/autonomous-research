"""prl: command line for the research laboratory."""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tempfile
import time
import tomllib
from pathlib import Path

from . import briefing, critic, explorer, planner
from .config import load
from .kb import KB, sha

log = logging.getLogger("prl")


def cmd_explore(a, root, kb):
    qs = tomllib.loads((root / "configs" / "questions.toml").read_text())["questions"]
    print("Ratings are judgements; P(first) shows how fragile the ranking is.\n")
    for r in explorer.rank(qs):
        print(f"{r['score']:5.2f}  P(first)={r['p_first']:.2f}  P(top3)={r['p_top3']:.2f}  {r['id']}: {r['title']}")
    cand = explorer.generate(kb)
    if cand:
        print("\nUnrated candidates generated from the knowledge base:")
        for c in cand:
            print(f"  [{c['origin']}] {c['title']}")


def cmd_plan(a, root, kb):
    p = tomllib.loads(Path(a.plan).read_text())
    for r in planner.plan(p["prior"], p["experiments"]):
        print(f"{r['bits_per_cost']:.3f} bits/cost  ({r['bits']:.3f} bits, cost {r['cost']})  {r['id']}: {r['title']}")


def cmd_run(a, root, kb):
    from .blindspot.run import execute
    cfg = load(a.config); out = root / "results" / cfg["id"]
    if kb.get(f"result:{cfg['id']}"):
        sys.exit(f"{cfg['id']} already has a recorded result. Use 'prl reproduce {cfg['id']}'.")
    out.mkdir(parents=True, exist_ok=True); shutil.copy(a.config, out / "config.toml"); h = sha(out / "config.toml")
    if not kb.get(f"question:{cfg['id']}"):
        kb.add(f"question:{cfg['id']}", "question", cfg["question"], dict(config_id=cfg["id"]), epistemic="hypothesis")
        for x in cfg["hypotheses"]:
            kb.add(f"hypothesis:{cfg['id']}:{x['id']}", "hypothesis", x["statement"], x, epistemic="hypothesis", refs=[f"question:{cfg['id']}"])
    pre = kb.get(f"prereg:{cfg['id']}")
    if pre and pre["body"]["config_sha256"] != h:
        sys.exit("Config differs from its preregistration. Give the changed design a new id.")
    if not pre:
        kb.add(f"prereg:{cfg['id']}", "preregistration", f"Frozen design: {cfg['title']}",
               dict(config_id=cfg["id"], config_sha256=h, seed=cfg["seed"], predictions=cfg["predictions"]),
               epistemic="hypothesis", refs=[f"question:{cfg['id']}"])
    t = time.time(); s = execute(cfg, out, a.workers); log.info("simulated in %.0f s", time.time() - t)
    kb.add(f"result:{cfg['id']}", "result", cfg["title"],
           dict(config_id=cfg["id"], seconds=round(time.time() - t), predictions=s["predictions"], mechanism=s["mechanism"]),
           epistemic="simulation", refs=[f"prereg:{cfg['id']}"],
           evidence=[f"results/{cfg['id']}/{f}" for f in ("config.toml", "worlds.csv", "null.csv", "curves.json", "summary.json")])
    a.run = cfg["id"]; cmd_critique(a, root, kb)


def cmd_reanalyse(a, root, kb):
    """Recompute summary.json from the stored CSVs after a code fix; refuses if any prediction changes."""
    from .blindspot.run import analyse, mechanism, read_csv
    d = root / "results" / a.run; cfg = load(d / "config.toml"); old = json.loads((d / "summary.json").read_text())
    rows = read_csv(d / "worlds.csv"); pred = analyse(cfg, rows, read_csv(d / "null.csv"))
    if pred != old["predictions"]:
        sys.exit("predictions would change; record this as a new analysis instead")
    s = dict(id=a.run, predictions=pred, mechanism=mechanism(rows, cfg["T"]))
    (d / "summary.json").write_text(json.dumps(s, indent=1, allow_nan=False)); r = kb.get(f"result:{a.run}")
    kb.add(r["id"], "result", r["title"], {**r["body"], "mechanism": s["mechanism"], "note": "reanalysed from stored CSVs; predictions identical"},
           epistemic="simulation", refs=r["refs"], evidence=[e["path"] for e in r["evidence"]])
    cmd_critique(a, root, kb)


def show(s):
    for p in s["predictions"]:
        print(f"  {p['id']:4}{'*' if p['primary'] else ' '} {p['metric']:18} {p['a']:>14} {p['mean_a']:.3f} vs {p['b']:<12} {p['mean_b']:.3f}  "
              f"diff {p['est']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}]  {'/'.join(p['kinds'] or ['all']):12} {p['direction']:7} -> {p['verdict'].upper()}")
    for k, v in s["mechanism"].items():
        print(f"  rank corr. of detection with {k:15} {v['rho']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]")


def cmd_critique(a, root, kb):
    d = root / "results" / a.run; show(json.loads((d / "summary.json").read_text())); c = critic.critique(d, kb)
    if kb.get(f"result:{a.run}"):
        kb.add(f"critique:{a.run}", "critique", f"Critic verdict on {a.run}: {c['verdict']}",
               dict(verdict=c["verdict"], failed=[x for x in c["checks"] if not x["passed"]]), epistemic="judgement",
               refs=[f"result:{a.run}"], evidence=[f"results/{a.run}/critique.json"])
    print(f"\nCritic: {c['verdict']} ({c['n_failed']} of {c['n_checks']} checks failed)")
    for x in c["checks"]:
        print(f"  {'ok  ' if x['passed'] else 'FAIL'} [{x['severity']}] {x['check']}: {x['detail']}")


def cmd_reproduce(a, root, kb):
    from .blindspot.run import execute
    d = root / "results" / a.run; cfg = load(d / "config.toml")
    with tempfile.TemporaryDirectory() as t:
        new = execute(cfg, Path(t), a.workers); old = json.loads((d / "summary.json").read_text())
        same = all((Path(t) / f).read_bytes() == (d / f).read_bytes() for f in ("worlds.csv", "null.csv", "curves.json"))
        diff = max(abs(x["est"] - y["est"]) for x, y in zip(new["predictions"], old["predictions"]))
        verd = [x["verdict"] for x in new["predictions"]] == [x["verdict"] for x in old["predictions"]]
    print(f"data files byte-identical: {same}; largest change in an estimate: {diff:.2g}; verdicts identical: {verd}")
    if not verd:
        sys.exit(1)


def cmd_demo(a, root, kb):
    from .demo import main
    main()


def cmd_brief(a, root, kb):
    out = root / "reports" / "briefing.md"; out.parent.mkdir(exist_ok=True); out.write_text(briefing.render(root, kb)); print(out)
    from .figure import draw
    draw(root, out.with_name("detection.png"))


def cmd_record(a, root, kb):
    """Register findings and knowledge/entries.toml, skipping anything unchanged."""
    ent = root / "knowledge" / "entries.toml"
    for e in tomllib.loads(ent.read_text()).get("record", []) if ent.exists() else []:
        old = kb.get(e["id"])
        if not old or old["body"] != e["body"] or old["title"] != e["title"]:
            kb.add(e["id"], e["type"], e["title"], e["body"], epistemic=e["epistemic"], refs=e.get("refs", []), evidence=e.get("evidence", []))
    for f in briefing.load_findings(root):
        body = {k: v for k, v in f.items() if k not in ("title", "id", "epistemic")}; old = kb.get(f"finding:{f['id']}")
        if not old or old["body"] != body:
            bad = [r for r in f["runs"] if kb.get(f"critique:{r}")["body"]["verdict"] == "REJECT"]
            if bad:
                sys.exit(f"finding {f['id']} rests on rejected runs {bad}")
            kb.add(f"finding:{f['id']}", "finding", f["title"], body, epistemic=f["epistemic"],
                   refs=[x for r in f["runs"] for x in (f"result:{r}", f"critique:{r}")],
                   evidence=[f"results/{r}/summary.json" for r in f["runs"]])


def cmd_verify(a, root, kb):
    bad = kb.verify()
    print("\n".join(bad) if bad else f"ok: {len(kb.log)} records, chain intact, all evidence hashes match")
    sys.exit(bool(bad))


def cmd_kb(a, root, kb):
    for r in kb.latest().values():
        if (not a.type or r["type"] == a.type) and a.text.lower() in json.dumps(r, ensure_ascii=False).lower():
            print(f"{r['id']} v{r['version']} [{r['type']}, {r['epistemic']}] {r['title']}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="prl", description=__doc__)
    ap.add_argument("--root", default="."); ap.add_argument("--workers", type=int, default=2)
    sp = ap.add_subparsers(dest="cmd", required=True)
    def add(n, h, *args):
        q = sp.add_parser(n, help=h); [q.add_argument(x) for x in args]; return q
    add("explore", "rank research questions and list new candidates")
    add("plan", "rank candidate experiments by information per cost", "plan")
    add("run", "preregister, execute, record and criticise an experiment", "config")
    add("critique", "re-run the critic on a stored result", "run")
    add("reanalyse", "recompute a summary from stored CSVs", "run")
    add("reproduce", "re-simulate a stored run and compare", "run")
    add("record", "register findings and curated knowledge entries")
    add("brief", "write reports/briefing.md"); add("demo", "20-second demonstration of the main finding")
    add("verify", "check hash chain, references and evidence")
    q = add("kb", "search the knowledge base"); q.add_argument("--type", default=""); q.add_argument("--text", default="")
    a = ap.parse_args(argv); root = Path(a.root).resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    try:
        globals()[f"cmd_{a.cmd}"](a, root, KB(root))
    except (ValueError, KeyError, FileNotFoundError, RuntimeError) as e:
        log.debug("details", exc_info=True); sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
