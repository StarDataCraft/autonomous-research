"""Loading and validating experiment configurations (question, hypotheses, predictions, design)."""
from __future__ import annotations

import tomllib
from pathlib import Path

METRICS = {"detect", "detect_bf", "detect_oracle", "detect_e", "false_conf", "silent_false_conf",
           "rmse", "correct", "accept_wrong", "detect_scan", "silent_scan"}


def load(path) -> dict:
    c = tomllib.loads(Path(path).read_text())
    problems = []
    for k in ("id", "title", "question", "seed", "domains", "T", "checkpoints", "campaigns",
              "null_campaigns", "policies", "hypotheses", "predictions"):
        if k not in c:
            problems.append(f"missing '{k}'")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    hyp = {h["id"]: h for h in c["hypotheses"]}; pol = {p["name"] for p in c["policies"]}
    if len(hyp) < 2:
        problems.append("at least two competing hypotheses are required")
    for h in hyp.values():
        problems += [f"{h['id']}: missing '{k}'" for k in ("statement", "assumptions", "falsified_if", "confounders")
                     if not h.get(k)]
    for p in c["predictions"]:
        if p["hypothesis"] not in hyp:
            problems.append(f"{p['id']}: unknown hypothesis")
        if p["metric"] not in METRICS:
            problems.append(f"{p['id']}: unknown metric {p['metric']}")
        if not {p["a"], p["b"]} <= pol:
            problems.append(f"{p['id']}: unknown policy")
        if p["direction"] not in ("greater", "less", "equivalent") or p["sesoi"] < 0:
            problems.append(f"{p['id']}: bad direction or sesoi")
    if not any(p.get("primary") for p in c["predictions"]):
        problems.append("no primary prediction")
    if c["checkpoints"][-1] != c["T"]:
        problems.append("last checkpoint must equal T")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return c
