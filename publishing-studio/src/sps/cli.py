"""Command line: sps <command> --project DIR"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from . import pipeline as PL, terms as T, japanese as J, export as X
from .store import Project


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sps", description="Scientific Publishing Studio")
    ap.add_argument("-p", "--project", default=".", help="project directory")
    s = ap.add_subparsers(dest="cmd", required=True)
    s.add_parser("init", help="create a project").add_argument("--title", default="")
    a = s.add_parser("import", help="import a manuscript file or directory")
    a.add_argument("path"); a.add_argument("--id"); a.add_argument("--license", default=""); a.add_argument("--url", default=""); a.add_argument("--tabs", default="pytorch,all")
    a = s.add_parser("audit", help="run all checks and reviewers"); a.add_argument("--chapters"); a.add_argument("--no-code", action="store_true", help="do not execute listings")
    s.add_parser("findings", help="list open findings by priority").add_argument("--min", default="low", choices=["critical", "high", "medium", "low"])
    a = s.add_parser("triage", help="record a decision on a finding"); a.add_argument("finding"); a.add_argument("status"); a.add_argument("--by", required=True); a.add_argument("--note", default="")
    a = s.add_parser("terms", help="terminology"); a.add_argument("action", choices=["load", "list", "approve"]); a.add_argument("arg", nargs="?"); a.add_argument("--ja"); a.add_argument("--by")
    a = s.add_parser("translate", help="create Japanese drafts through an adapter"); a.add_argument("--adapter", default="file", choices=list(J.ADAPTERS)); a.add_argument("--file"); a.add_argument("--command", nargs="+"); a.add_argument("--model", default=""); a.add_argument("--chapters")
    a = s.add_parser("change", help="list or decide changes"); a.add_argument("action", choices=["list", "show", "accept", "reject", "revise", "defer", "propose"]); a.add_argument("id", nargs="?"); a.add_argument("--by", default=""); a.add_argument("--text"); a.add_argument("--reason", default="")
    a = s.add_parser("export", help="write publication files"); a.add_argument("--lang"); a.add_argument("--profile"); a.add_argument("--formats"); a.add_argument("--chapters"); a.add_argument("--draft", action="store_true"); a.add_argument("--name", default="book")
    a = s.add_parser("proof", help="proof with visible corrections: Word revisions and a red-ink PDF"); a.add_argument("--load", help="file with proposed corrections of the source text"); a.add_argument("--lang"); a.add_argument("--formats", default="docx,pdf"); a.add_argument("--read", help="a proof returned from Word: record its decisions"); a.add_argument("--by", default="")
    s.add_parser("report", help="write HTML and JSON reports")
    a = s.add_parser("serve", help="open the review interface on this machine"); a.add_argument("--port", type=int, default=8765)
    o = ap.parse_args(argv)
    if o.cmd == "init":
        Project.init(Path(o.project), title=o.title or Path(o.project).resolve().name, profile="jp-book"); print(f"created {o.project}"); return 0
    pj, split = Project(Path(o.project)), lambda x: x.split(",") if x else None
    if o.cmd == "import":
        for c in pj.import_path(Path(o.path), o.id, o.license, o.url, tuple(o.tabs.split(","))):
            print(f"{c.cid}: {c.provenance['source_file']} -> {len(c.elements)} elements", c.provenance.get("id_mapping", ""))
    elif o.cmd == "audit": PL.audit(pj, split(o.chapters), not o.no_code)
    elif o.cmd == "findings":
        from .review import SEV
        for f in PL.findings(pj):
            if SEV[f["severity"]] >= SEV[o.min] and f["triage"] in ("open", "confirmed"): print(f"{f['id']} {f['severity']:8} {f['method']:10} {f['reviewer']:12} {f['eid']:20} {f['rule']}: {f['message'][:150]}")
    elif o.cmd == "triage": pj.triage(o.finding, o.status, o.by, o.note)
    elif o.cmd == "terms":
        if o.action == "load": T.load(pj, o.arg)
        elif o.action == "approve": T.approve(pj, o.arg, need(o.by), **({"ja": o.ja} if o.ja else {}))
        for k, t in T.all_terms(pj).items(): print(f"{k:28} {t['zh']:10} {t['ja']:16} {t['en']:32} {t['status']}")
    elif o.cmd == "translate":
        cls = J.ADAPTERS[o.adapter]; ad = cls(**{k: v for k, v in dict(path=o.file, command=o.command, model=o.model).items() if v}) if o.adapter != "none" else cls()
        print(f"{J.run_adapter(pj, ad, split(o.chapters))} proposals recorded (none approved)")
    elif o.cmd == "change":
        if o.action == "list":
            for c in pj.changes(): print(f"{c['id']} {c['status']:9} {c['category']:11} {c['eid']:20} {c['proposed'][:60]}")
        elif o.action == "show": print(json.dumps(pj.change(o.id), ensure_ascii=False, indent=1))
        elif o.action == "propose":
            e = next(e for c in pj.chapters() for e in c.elements if e.eid == o.id); print(pj.propose(o.id, e.md or e.text, o.text, o.reason, actor=need(o.by), actor_type="human"))
        else: pj.decide(o.id, o.action, need(o.by), "human", o.text, o.reason); print(o.id, pj.change(o.id)["status"])
    elif o.cmd == "export":
        try: r = X.export(pj, PL.profile(pj, o.profile), o.lang or pj.config["target_lang"], split(o.formats), split(o.chapters), o.draft, name=o.name)
        except X.NotApproved as e: print("refused:", e, file=sys.stderr); return 2
        print(json.dumps(r, ensure_ascii=False, indent=1)); return 0 if all(f["ok"] for f in r["files"].values()) else 1
    elif o.cmd == "proof":
        from . import proof as R
        lang = o.lang or pj.config["source_lang"]
        if o.read:
            for k, v in R.read_back(pj, Path(o.read), need(o.by), lang).items(): print(k, v)
            return 0
        if o.load: print(R.propose_source(pj, o.load), "corrections proposed (none approved)")
        d, prof = PL.out(pj) / "proof", PL.profile(pj); r = {}
        if "docx" in o.formats: r["docx"] = R.docx_proof(pj, prof, lang, d / f"proof-{lang}.docx")
        if "pdf" in o.formats: r["pdf"] = R.pdf_proof(pj, prof, lang, d / f"proof-{lang}.pdf")
        print(json.dumps(r, ensure_ascii=False, indent=1)); return 0 if all(x["ok"] for x in r.values()) else 1
    elif o.cmd == "report":
        from .report import write; print(write(pj))
    elif o.cmd == "serve":
        from .server import serve; serve(pj, o.port)
    return 0


def need(by):
    if not by: sys.exit("--by NAME is required: decisions are recorded under a person's name")
    return by


if __name__ == "__main__": sys.exit(main())
