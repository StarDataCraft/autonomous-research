"""Adversarial Research Critic: tries to invalidate a completed run.

It re-reads stored files, re-simulates a sample with an independent implementation and re-derives
every contrast; it never trusts summary.json. This is a rule-based critic: it finds the failure
modes it was programmed to look for and nothing else. It does not replace a human referee.

Verdict: any 'critical' failure -> REJECT; any 'major' failure -> REVISE; otherwise ACCEPT.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import stats as S
from .blindspot import run as R
from .blindspot.domains import get_domain, misfit
from .blindspot.kernel import simulate
from .blindspot.reference import final_stats, posterior, utility
from .config import load
from .kb import sha


def critique(run_dir, kb=None) -> dict:
    run_dir = Path(run_dir); cfg = load(run_dir / "config.toml")
    rows, nulls = R.read_csv(run_dir / "worlds.csv"), R.read_csv(run_dir / "null.csv")
    curves = json.loads((run_dir / "curves.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    T = cfg["T"]; checks = []

    def check(name, challenge, ok, detail, severity="major"):
        checks.append(dict(check=name, challenge=challenge, severity=severity, passed=bool(ok), detail=detail))

    # --- Was the analysis fixed in advance, and is the summary what the data say? ---
    if kb is not None:
        pre = [r for r in kb.log if r["type"] == "preregistration" and r["body"]["config_id"] == cfg["id"]]
        res = [r for r in kb.log if r["type"] == "result" and r["body"]["config_id"] == cfg["id"]]
        ok = bool(pre) and pre[0]["body"]["config_sha256"] == sha(run_dir / "config.toml") and \
            (not res or kb.log.index(pre[0]) < kb.log.index(res[0]))
        check("preregistration", "Were predictions changed after seeing data?", ok,
              "config hash matches a preregistration logged before the result" if ok else "no matching prior preregistration", "critical")
        other = [r["body"]["config_id"] for r in kb.find("preregistration") if r["body"].get("seed") == cfg["seed"] and r["body"]["config_id"] != cfg["id"]]
        check("seed_reuse", "Is this 'new' data actually old data?", not other, f"seed {cfg['seed']} also used by {other}" if other else "seed is unique")
        check("literature", "Is novelty claimed without looking?", bool(kb.find("literature")), "literature records exist; see each finding for its novelty statement")
    again = R.analyse(cfg, rows, nulls)
    drift = max(abs(a["est"] - b["est"]) for a, b in zip(again, summary["predictions"]))
    check("recomputation", "Do the reported numbers follow from the stored data?",
          drift < 1e-9 and [a["verdict"] for a in again] == [b["verdict"] for b in summary["predictions"]],
          f"largest discrepancy {drift:.2g}", "critical")

    # --- Independent implementation ---
    by = {p.name: p for p in R.policies(cfg)}; worst = 0.0; argbad = n = 0
    for c in curves[:: max(1, len(curves) // 6)]:
        dom = get_domain(c["domain"], cfg.get("grid", 20)); pt = np.array(c["p"])
        for pol in by.values():
            b = R.campaign(cfg, dom, np.repeat(pt[None], 2, 0), pol, by, "main", "critic", c["world"])
            seq, y = b.seq[0].astype(int), b.y[0].astype(int); f = final_stats(dom.P, dom.mid, seq, y, pt); n += 1
            worst = max(worst, np.abs(f.pop("pm") - b.pm[0, -1]).max(), *(abs(f[k] - b.stat(k)[0, -1]) for k in f))
            if pol.eps == 0 and pol.base.startswith("eig"):
                for t in (0, T // 3, T - 1):
                    u = utility(dom.P, dom.mid, posterior(dom.P, dom.mid, seq[:t], y[:t])[0], pol.base)
                    argbad += u[seq[t]] < u.max() - 1e-10
    check("independent_implementation", "Is the result a bug in the simulator?", worst < 1e-8 and argbad == 0,
          f"{n} campaigns re-derived in log space: max error {worst:.1g}, wrong design choices {argbad}", "critical")

    # --- Is the misfit test honest? ---
    last = [r for r in nulls if int(r["T"]) == T]
    size = {f"{r['domain']}/{r['policy']}/{k}": float(r[k]) for r in last for k in ("size", "size_scan") if k in r}
    hi = max(size, key=size.get)
    check("test_size", "Is a high detection rate just a leaky test?", max(size.values()) <= .08 and min(size.values()) >= .03,
          f"false-alarm rate on fresh in-class data spans {min(size.values()):.3f}-{max(size.values()):.3f} (nominal 0.05; highest {hi})",
          "critical" if max(size.values()) > .10 else "major")
    cell = max(last, key=lambda r: float(r["worst_cell_size"]))
    check("conditional_size", "Does the test leak in some corner of the null?", float(cell["worst_cell_size"]) <= .15,
          f"worst null cell {float(cell['worst_cell_size']):.3f} ({cell['domain']}/{cell['policy']}); average-case, not worst-case, calibration", "minor")

    # --- Are the 'all rivals wrong' worlds really wrong, or an artefact of a coarse grid? ---
    grid = cfg.get("grid", 20); used = {c["domain"] for c in curves}
    fine, coarse = ({d: get_domain(d, g) for d in used} for g in (3 * grid, grid))
    ratio = np.array([misfit(fine[c["domain"]], np.array(c["p"])) / misfit(coarse[c["domain"]], np.array(c["p"])) for c in curves])
    check("grid_artefact", "Would a finer parameter grid contain the truth after all?", ratio.min() > .5,
          f"misfit retained with a 9x denser grid: median {np.median(ratio):.2f}, minimum {ratio.min():.2f}" if "locks" not in cfg else "not applicable: rivals are single points by design")
    nw = len(curves)
    check("sample_unit", "Is the sample size inflated by counting campaigns?", nw >= 30, f"inference is over {nw} worlds, not campaigns")

    # --- Attack each supported claim ---
    for p, a in zip(cfg["predictions"], again):
        if a["verdict"] != "supported" or p["metric"] == "correct" or p["direction"] == "equivalent":
            continue
        sgn = 1 if p["direction"] == "greater" else -1; tag = p["id"]; sev = "major" if p.get("primary") else "minor"
        at = a["T"]; _, keys, d = R.contrast(rows, nulls, p, at); d = sgn * d
        doms = np.array([k[0].split("#")[0] for k in keys]); kinds = np.array([k[2] for k in keys])
        halves = [d[::2].mean(), d[1::2].mean()]
        check(f"{tag}:split_half", "Does it replicate in disjoint halves of the worlds?", min(halves) > 0,
              f"halves {sgn*halves[0]:+.3f}, {sgn*halves[1]:+.3f}", sev)
        parts = {str(x): float(d[g == x].mean()) for g in (doms, kinds) for x in np.unique(g)}
        check(f"{tag}:heterogeneity", "Is an average hiding a reversal in some subgroup?", min(parts.values()) > 0,
              ", ".join(f"{k} {sgn*v:+.3f}" for k, v in parts.items()), "minor")
        share = float((d > 0).mean())
        check(f"{tag}:prevalence", "Do a few extreme worlds drive the mean?", share >= .6, f"direction holds in {share:.0%} of worlds", "minor")
        if p["metric"] == "detect":
            alt = {m: sgn * R.contrast(rows, nulls, {**p, "metric": m}, at)[0]["est"] for m in ("detect_bf", "detect_oracle")}
            check(f"{tag}:detector_dependence", "Is this about the design, or about one particular test?", min(alt.values()) > 0,
                  ", ".join(f"{k} {sgn*v:+.3f}" for k, v in alt.items()), sev)
        if p["metric"] in ("detect", "silent_false_conf"):
            base = a["mean_b"]
            check(f"{tag}:floor_ceiling", "Could a floor or ceiling fake or mask the effect?", .05 < base < .95, f"comparison policy at {base:.3f}", "minor")
        alt = {t: sgn * R.contrast(rows, nulls, p, t)[0]["est"] for t in cfg["checkpoints"] if t != at}
        check(f"{tag}:budget_sensitivity", "Does it depend on the chosen number of trials?", min(alt.values(), default=1) > 0,
              ", ".join(f"T={t} {sgn*v:+.3f}" for t, v in alt.items()), "minor")
    fails = [c for c in checks if not c["passed"]]
    sev = {c["severity"] for c in fails}
    v = "REJECT" if "critical" in sev else "REVISE" if "major" in sev else "ACCEPT"
    out = dict(run=cfg["id"], verdict=v, n_checks=len(checks), n_failed=len(fails), checks=checks,
               kind="rule-based critic; same author as the experiment, separate code path")
    (run_dir / "critique.json").write_text(json.dumps(out, indent=1))
    return out
