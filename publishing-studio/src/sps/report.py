"""Self-contained HTML report plus machine-readable JSON/CSV files."""
from __future__ import annotations
import csv, html, json
from collections import Counter
from . import pipeline as PL, terms as T, japanese as J
from .server import CSS, rows_html


def table(head, rows, cls=""):
    c = lambda x: html.escape(str(x))
    return f"<div class=scroll><table><thead><tr>{''.join(f'<th>{c(h)}' for h in head)}</thead><tbody>" + "".join("<tr>" + "".join(f"<td>{c(x)}" for x in r) for r in rows) + "</table></div>"


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f: w = csv.writer(f); w.writerow(head); w.writerows(rows)


def page(title, body): return f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'><title>{html.escape(title)}</title><style>{CSS}h2{{font-size:18px;margin:32px 0 8px}}</style><main><h1 style='font-size:22px'>{html.escape(title)}</h1>{body}</main>"


def write(pj):
    out, au, fs = PL.out(pj), pj.get("audit"), PL.findings(pj)
    if not au: raise ValueError("run `sps audit` first")
    tm, ti = T.all_terms(pj), pj.get("terms"); cur = J.current(pj); n = lambda it: ", ".join(f"{k}: {v}" for k, v in Counter(it).most_common())
    checks = [(c, x) for c, r in au.items() for x in r["math"]["checks"]]
    claims = [x for r in au.values() for x in r["claims"]]; code = [(k, v) for r in au.values() for k, v in r["code"].items()]
    figs = [f for r in au.values() for f in r["figures"]]
    prov = [(c.cid, c.provenance["source_file"], c.provenance["license"], c.provenance["sha256"][:16], n(e.kind for e in c.elements)) for c in pj.chapters()]
    b = "<p>Automated checks and AI-assisted notes. No person has reviewed the items below unless a reviewer name is shown. <b>Mechanical</b> findings follow from executed checks; <b>heuristic</b> findings are hints.</p>"
    b += "<h2>Manuscripts</h2>" + table(["chapter", "file", "licence", "sha256", "elements"], prov)
    b += f"<h2>Findings ({len(fs)})</h2>" + table(["id", "severity", "method", "reviewer", "element", "finding", "evidence", "decision"], [(f["id"], f["severity"], f["method"], f["reviewer"], f["eid"], f"{f['rule']}: {f['message']}", f["evidence"][:260], f["triage"] + (f" ({f['triage_by']})" if f["triage_by"] else "")) for f in fs])
    b += "<h2>Mathematical checks</h2><p>" + n(x["status"] for _, x in checks) + "</p>" + table(["element", "rule", "status", "method", "step", "result", "script"], [(x["id"], x["rule"], x["status"], x["method"], x["step"][:200], x["detail"][-260:], x.get("script", "")) for _, x in checks if x["rule"] != "undefined-symbol"])
    b += "<h2>Code listings</h2><p>" + n(v["status"] for _, v in code) + "</p>" + table(["element", "status", "detail", "seconds"], [(k, v["status"], v["detail"][:300], v.get("run", {}).get("seconds", "")) for k, v in code])
    b += "<h2>Evidence ledger</h2><p>" + n(c["status"] for c in claims) + "</p>" + table(["claim", "type", "text", "status", "basis", "evidence needed", "evidence", "assumptions stated", "limits stated", "too strong?"],
        [(c["id"], c["type"], c["text"][:160], c["status"], c["basis"], c["evidence_required"], "; ".join(f"{e['ref']}: {e['status']}" for e in c["evidence"]), c["assumptions_stated"], c["limitations_stated"], c["stronger_than_evidence"]) for c in claims])
    b += "<h2>Figures and tables</h2>" + table(["element", "number", "caption", "file", "licence", "rights", "issues"], [(f["eid"], f["number"], f["caption"], f.get("file", f["src"])[-60:], f.get("license", ""), f.get("rights_status", ""), "; ".join(i["detail"] for i in f["issues"])) for f in figs])
    (out / "review-report.html").write_text(page(f"Review report: {pj.config['title']}", b))
    use = ti["zh"]["usage"]; fmt = lambda i: "; ".join(f"{w} {sum(map(len, c.values()))}x in {'/'.join(c)}" for w, c in use.get(i, {}).items())
    rows = [(i, t["zh"], "、".join(t["zh_alt"]), t["ja"], "、".join(t["ja_alt"]), t["en"], t["definition"], t["context"], t["source"], t["status"], t.get("decided_by", ""), fmt(i)) for i, t in tm.items()]
    head = ["id", "Chinese", "Chinese variants", "Japanese", "discouraged Japanese", "English", "definition", "context", "source", "status", "approved by", "use in manuscript"]
    write_csv(out / "terminology.csv", head, rows); (out / "terminology-report.html").write_text(page("Terminology report", "<h2>Inconsistent source terms</h2>" + table(["term", "preferred", "counts", "elements"], [(x["term"], x["preferred"], x["counts"], x["elements"]) for x in ti["zh"]["issues"]]) + f"<h2>Inconsistent Japanese terms</h2><p>{len(ti['ja']['issues'])} found.</p>" + "<h2>All terms</h2>" + table(head, rows)))
    write_csv(out / "evidence-ledger.csv", list(claims[0]) if claims else [], [[json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for v in c.values()] for c in claims])
    ch = pj.changes(); write_csv(out / "change-log.csv", ["change", "section", "element", "category", "original", "proposed", "reason", "evidence", "drafted by", "status", "decided by"],
        [(c["id"], c["eid"].split(".")[0], c["eid"], c["category"], c["original"], c["proposed"], c["reason"], c["evidence"], c["history"][0]["actor"], c["status"], c["reviewer"] if c["reviewer_type"] == "human" else "") for c in ch])
    (out / "findings.json").write_text(json.dumps(fs, ensure_ascii=False, indent=1)); (out / "audit.json").write_text(json.dumps(au, ensure_ascii=False, indent=1))
    done = [c.cid for c in pj.chapters() if any(e.eid in cur for e in c.elements)]
    for c in done: (out / f"side-by-side-{c}.html").write_text(page(f"{c}: Chinese and Japanese side by side", "<style>main{max-width:1500px}</style>" + rows_html(pj, c, False)))
    return out / "review-report.html"
