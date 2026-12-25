"""Run one pre-registered blind-spot experiment and write tidy, re-checkable result files.

Streams derived from the config seed: 1 worlds, 2 calibration nulls, 3 fresh nulls, 4 campaigns,
5 donors for yoked policies. Thresholds are never set on the data they are evaluated on.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import stats as S
from .domains import bump, get_domain, misfit, sample_worlds
from .kernel import Policy, simulate

log = logging.getLogger("prl")
CONF = 0.95      # posterior probability at which a rival is declared the winner
ALPHA = 0.05
DET = {"detect": "glr", "detect_bf": "log_bf", "detect_oracle": "oracle"}
STREAM = dict(worlds=1, calib=2, null=3, main=4, donor=5)


def seed_for(cfg, stream, *key):
    s = json.dumps([cfg["seed"], STREAM[stream], *key])
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little")


def policies(cfg):
    return [Policy(**p) for p in cfg["policies"]]


def campaign(cfg, dom, pt, pol, by_name, stream, *key):
    """Simulate a policy; a yoked policy replays sequences from *other* campaigns of its donor."""
    ck, T = cfg["checkpoints"], cfg["T"]; replay = None
    if pol.base == "replay":
        donor = by_name[pol.yoke_to]
        # Donor campaign i faces the same truth as campaign i but independent outcomes and choices.
        replay = simulate(dom.P, dom.mid, pt, T, donor, ck, seed_for(cfg, "donor", stream, dom.name, donor.name, *key)).seq
    return simulate(dom.P, dom.mid, pt, T, pol, ck, seed_for(cfg, stream, dom.name, pol.name, *key), replay)


def null_truths(cfg, dom, stream, n):
    r = np.random.default_rng(seed_for(cfg, stream, dom.name, "truth"))
    m = r.integers(dom.mid.max() + 1, size=n)      # model first, then parameters: the rivals' own prior
    g = np.array([r.choice(np.flatnonzero(dom.mid == k)) for k in m])
    return g


def placement_worlds(cfg, dom, r):
    """Matched pairs: same base curve and same misfit under uniform sampling, different location.

    'hot' puts the deviation where the discrimination policy samples most in the unperturbed base
    world, 'blind' where it samples least. Amplitude is solved so both have equal uniform misfit.
    """
    pc = cfg["placement"]; out = []; tries = 0
    probe = Policy("probe", "eig_model")
    while len(out) < 2 * pc["pairs"]:
        tries += 1
        if tries > (300 if "locks" in cfg else 4000):
            raise Infeasible(f"{dom.name}: placement pairs not found")
        base = dom.P[r.integers(len(dom.P))]
        occ = simulate(dom.P, dom.mid, np.repeat(base[None], 60, 0), cfg["T"], probe,
                       cfg["checkpoints"], int(r.integers(2**63))).n[:, -1].mean(0) / cfg["T"]
        d2 = ((dom.coords[:, None] - dom.coords[None]) ** 2).sum(-1)
        heat = np.exp(-d2 / (2 * pc["width"] ** 2)); heat = heat @ occ / heat.sum(1)
        sign = r.choice([-1, 1]); pair = []
        for kind, d in (("hot", int(heat.argmax())), ("blind", int(heat.argmin()))):
            f = lambda a: bump(dom, base, dom.coords[d], pc["width"], sign * a)
            lo, hi = 0.0, 8.0
            if misfit(dom, f(hi)) < pc["target"]:
                break
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if misfit(dom, f(mid)) < pc["target"] else (lo, mid)
            p = f(hi)
            if abs(misfit(dom, p) / pc["target"] - 1) < .02:
                pair.append(dict(kind=kind, p=p, misfit_uniform=misfit(dom, p), pair=len(out) // 2))
        if len(pair) == 2:
            out += pair
    return out


def scan_stat(dom, b, i, widths=(.02, .1, .2)):
    """Focused misfit statistic: largest standardised, kernel-smoothed residual around the best rival.

    Unlike the likelihood ratio it does not spend one degree of freedom per sampled condition, so a
    few exploratory trials in neighbouring conditions can add up. Widths were fixed a priori.
    """
    n, k = b.n[:, i].astype(float), b.k[:, i]; p = dom.P[b.best[:, i]]
    res, var = k - n * p, n * p * (1 - p)
    d2 = ((dom.coords[:, None] - dom.coords[None]) ** 2).sum(-1); best = np.zeros(len(n))
    for w in widths:
        K = np.exp(-d2 / (2 * w * w))
        v = var @ (K ** 2); z = np.divide(np.abs(res @ K), np.sqrt(v), out=np.zeros_like(v), where=v > .25)
        best = np.maximum(best, z.max(1))
    return best


def eig_exposure(cfg, dom, p, r):
    """Misfit per trial along the allocation that eig_model itself chooses in this world."""
    n = simulate(dom.P, dom.mid, np.repeat(p[None], 40, 0), cfg["T"], Policy("probe", "eig_model"),
                 [cfg["T"]], int(r.integers(2**63))).n[:, 0].mean(0)
    return misfit(dom, p, n)


def null_bins(dom, g):
    """Coarse cells of the null (model x 4 blocks of the first parameter) for conditional size checks."""
    first = np.zeros(len(dom.mid), int)
    for m in range(dom.mid.max() + 1):
        i = np.flatnonzero(dom.mid == m); first[i] = m * 4 + np.arange(len(i)) * 4 // len(i)
    return first[g]


def run_domain(cfg, name, workers=2):
    dom = get_domain(name, cfg.get("grid", 20)); pols = policies(cfg); by = {p.name: p for p in pols}
    r = np.random.default_rng(seed_for(cfg, "worlds", name))
    worlds = placement_worlds(cfg, dom, r) if "placement" in cfg else \
        sample_worlds(dom, cfg["worlds_per_kind"], r, cfg["misfit_band"],
                      (lambda p: eig_exposure(cfg, dom, p, r)) if cfg.get("selection") == "eig" else None)
    scan = "scan" in cfg.get("detectors", [])
    ck = cfg["checkpoints"]; nN = cfg["null_campaigns"]
    g1, g2 = null_truths(cfg, dom, "calib", nN), null_truths(cfg, dom, "null", nN)

    def calibrate(p):
        c = campaign(cfg, dom, dom.P[g1], p, by, "calib"); f = campaign(cfg, dom, dom.P[g2], p, by, "null")
        thr = {k: np.quantile(c.stat(v), 1 - ALPHA, axis=0) for k, v in DET.items() if k != "detect_oracle"}
        if scan:
            thr["scan"] = [np.quantile(scan_stat(dom, c, i), 1 - ALPHA) for i in range(len(ck))]
        rows = []; bins = null_bins(dom, g2)
        for i, T in enumerate(ck):
            fire = f.stat("glr")[:, i] > thr["detect"][i]
            win = f.pm[:, i].argmax(1) == dom.mid[g2]
            extra = dict(size_scan=(scan_stat(dom, f, i) > thr["scan"][i]).mean()) if scan else {}
            rows.append(dict(domain=name, policy=p.name, T=T, threshold_glr=thr["detect"][i],
                             threshold_bf=thr["detect_bf"][i], size=fire.mean(),
                             size_bf=(f.stat("log_bf")[:, i] > thr["detect_bf"][i]).mean(),
                             size_e=(f.stat("log_e")[:, i] >= np.log(1 / ALPHA)).mean(),
                             worst_cell_size=max(fire[bins == b].mean() for b in np.unique(bins)),
                             correct=win.mean(),
                             decisive_correct=(win & (f.pm[:, i].max(1) >= CONF)).mean(),
                             rmse=np.sqrt(f.stat("mse")[:, i]).mean(), n=nN, **extra))
        return p.name, thr, rows

    def world(job):
        wi, p = job; w = worlds[wi]
        b = campaign(cfg, dom, np.repeat(w["p"][None], cfg["campaigns"], 0), p, by, "main", wi)
        rows = []
        for i, T in enumerate(ck):
            det = b.stat("glr")[:, i] > thr[p.name]["detect"][i]
            conf = b.pm[:, i].max(1) >= CONF
            occ = b.n[:, i].mean(0); extra = {}
            if scan:
                s = scan_stat(dom, b, i) > thr[p.name]["scan"][i]
                extra = dict(detect_scan=s.mean(), silent_scan=(conf & ~s).mean())
            rows.append(dict(domain=name, world=wi, kind=w["kind"], pair=w.get("pair", ""), policy=p.name, T=T,
                             misfit_uniform=w["misfit_uniform"], detect=det.mean(),
                             detect_bf=(b.stat("log_bf")[:, i] > thr[p.name]["detect_bf"][i]).mean(),
                             detect_oracle=(b.stat("oracle")[:, i] >= np.log(1 / ALPHA)).mean(),
                             detect_e=(b.stat("log_e")[:, i] >= np.log(1 / ALPHA)).mean(),
                             false_conf=conf.mean(), silent_false_conf=(conf & ~det).mean(),
                             accept_wrong=(~det).mean(), rmse=np.sqrt(b.stat("mse")[:, i]).mean(),
                             exposure=T * misfit(dom, w["p"], occ),
                             designs_used=(b.n[:, i] > 0).sum(1).mean(), **extra))
        return rows

    with ThreadPoolExecutor(workers) as ex:
        cal = list(ex.map(calibrate, pols)); thr = {n: t for n, t, _ in cal}
        rows = [x for rs in ex.map(world, [(w, p) for w in range(len(worlds)) for p in pols]) for x in rs]
    log.info("%s: %d worlds x %d policies done", name, len(worlds), len(pols))
    curves = [dict(domain=name, world=i, kind=w["kind"], p=[round(float(v), 12) for v in w["p"]]) for i, w in enumerate(worlds)]
    return rows, [x for *_, rs in cal for x in rs], curves


def contrast(rows, null_rows, p, T, level=.95):
    """Paired world-level contrast a - b, or a domain-level list for in-class accuracy."""
    kinds = p.get("kinds"); sel = {}
    for r in rows:
        if int(r["T"]) == T and r["policy"] in (p["a"], p["b"]) and (not kinds or r["kind"] in kinds):
            sel.setdefault((r["domain"], int(r["world"]), r["kind"]), {})[r["policy"]] = float(r[p["metric"]])
    keys = sorted(sel); d = np.array([sel[k][p["a"]] - sel[k][p["b"]] for k in keys])
    est, lo, hi = S.boot_mean(d, [f"{k[0].split('#')[0]}/{k[2]}" for k in keys], level=level)
    ma, mb = (float(np.mean([sel[k][x] for k in keys])) for x in (p["a"], p["b"]))
    return dict(est=est, lo=lo, hi=hi, mean_a=ma, mean_b=mb, n_worlds=len(d)), keys, d


def null_contrast(null_rows, p, T, level=.95):
    """In-class metrics have thousands of independent campaigns per domain; normal interval."""
    from scipy.stats import norm
    v = {(r["domain"], r["policy"]): r for r in null_rows if int(r["T"]) == T}
    doms = sorted({k[0] for k in v}); A, B, var = [], [], 0
    for d in doms:
        a, b = v[d, p["a"]], v[d, p["b"]]; pa, pb, n = float(a["correct"]), float(b["correct"]), int(a["n"])
        A.append(pa); B.append(pb); var += (pa * (1 - pa) + pb * (1 - pb)) / n
    est = np.mean(A) - np.mean(B); h = norm.ppf((1 + level) / 2) * np.sqrt(var) / len(doms)
    return dict(est=float(est), lo=float(est - h), hi=float(est + h), mean_a=float(np.mean(A)),
                mean_b=float(np.mean(B)), n_worlds=None)


def analyse(cfg, rows, null_rows):
    prim = [p for p in cfg["predictions"] if p.get("primary")]
    out = []
    for p in cfg["predictions"]:
        level = 1 - ALPHA / len(prim) if p.get("primary") else .95
        T = p.get("at", cfg["T"])
        c = null_contrast(null_rows, p, T, level) if p["metric"] == "correct" else contrast(rows, null_rows, p, T, level)[0]
        out.append({**{k: p.get(k) for k in ("id", "hypothesis", "metric", "a", "b", "kinds", "direction", "sesoi")},
                    "primary": bool(p.get("primary")), "T": T, "level": level, **c,
                    "verdict": S.verdict(c["est"], c["lo"], c["hi"], p["direction"], p["sesoi"])})
    return out


def mechanism(rows, T):
    """How well does misfit exposure along the policy's own allocation predict detection?"""
    rs = [r for r in rows if int(r["T"]) == T]
    g = np.array([f"{r['domain']}/{r['world']}" for r in rs]); y = np.array([float(r["detect"]) for r in rs])
    out = {}
    for f in ("exposure", "misfit_uniform", "designs_used"):
        x = np.array([float(r[f]) for r in rs])
        if np.ptp(x) < .05 * abs(x.mean()):   # constant by design (e.g. matched-misfit worlds)
            continue
        out[f] = dict(zip(("rho", "lo", "hi"), S.boot_stat(lambda i: S.spearman(x[i], y[i]), g, n=1000)))
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader()
        w.writerows([{k: (f"{v:.10g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in rows])


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


class Infeasible(RuntimeError):
    """No matched hot/blind pair exists for this domain (e.g. curves pinned at 0 or 1)."""


def execute(cfg, out, workers=2):
    rows, nulls, curves = [], [], []
    for d in cfg["domains"]:
        if "locks" not in cfg:
            a, b, c = run_domain(cfg, d, workers); rows += a; nulls += b; curves += c
            continue
        done, i = 0, cfg.get("lock_start", 0); first = i
        while done < cfg["locks"]:    # feasibility depends only on analytic curves, never on outcomes
            try:
                a, b, c = run_domain(cfg, f"{d}#{i}", workers); rows += a; nulls += b; curves += c; done += 1
            except Infeasible as e:
                log.info("skipped: %s", e)
            i += 1
            if i - first > 10 * cfg["locks"]:
                raise RuntimeError(f"{d}: too few feasible locks")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "worlds.csv", rows); write_csv(out / "null.csv", nulls)
    (out / "curves.json").write_text(json.dumps(curves))
    # Analyse what was written, so the stored CSVs alone reproduce the summary.
    rows, nulls = read_csv(out / "worlds.csv"), read_csv(out / "null.csv")
    summary = dict(id=cfg["id"], predictions=analyse(cfg, rows, nulls), mechanism=mechanism(rows, cfg["T"]))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
