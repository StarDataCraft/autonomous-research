"""Code audit: static checks on every listing, execution only inside a bubblewrap sandbox.

Status values keep execution honest:
  passed                      ran, and every comparable expected output matched
  passed_no_expected_output   ran without error; the manuscript prints nothing to compare with
  passed_with_substitution    ran, but at least one input was replaced (e.g. synthetic data)
  output_differs              ran, output disagrees with the printed output
  failed / timeout            did not run to completion
  not_executed                never run; the reason is recorded
"""
from __future__ import annotations
import ast, difflib, json, re, shutil, subprocess, symtable, builtins, tempfile
from pathlib import Path

DEPRECATED = [
    (r"\bnp\.(?:bool|int|float|object|str)\b(?!_)", "NumPy alias removed in NumPy 1.24", "high"),
    (r"\bimageio\.(?:imread|mimsave|get_writer)\(", "legacy imageio API; use imageio.v2 or imageio.v3", "low"),
    (r"InputLayer\(\s*input_shape=", "Keras 3 renamed InputLayer(input_shape=...) to shape=", "medium"),
    (r"\btorch\.autograd\.Variable\b|\bVariable\(", "torch Variable has been merged into Tensor", "medium"),
    (r"tf\.(?:Session|placeholder)\b", "TensorFlow 1.x API", "high"),
    (r"reduction=tf\.keras\.losses\.Reduction\.", "Keras 3 removed tf.keras.losses.Reduction", "medium"),
    (r"git\+https://", "installs an unpinned development version from a repository", "medium"),
]
RANDOM = re.compile(r"\b(?:torch\.(?:rand|randn|randint|normal|rand_like|randn_like)|np\.random\.\w+|random\.\w+\(|tf\.random\.\w+|shuffle=True|\.shuffle\(|d2l\.normal)")
SEED = re.compile(r"manual_seed|random\.seed|set_seed|set_random_seed|default_rng\(\s*\d")


def clean_cell(src):
    """Comment out IPython magics and shell lines so the rest is plain Python."""
    lines, magics = [], []
    for l in src.split("\n"):
        if re.match(r"\s*[!%]", l) or re.match(r"\s*(?:\?{1,2}[\w.]+|[\w.]+\?{1,2})\s*$", l):
            magics.append(l.strip()); lines.append(re.match(r"\s*", l).group(0) + "pass  # " + l.strip())
        else: lines.append(l)
    return "\n".join(lines), magics


def globals_used(code):
    """(names read from global scope, names bound at module level)"""
    top = symtable.symtable(code, "cell", "exec")
    used, bound = set(), {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
    def rec(t):
        for s in t.get_symbols():
            if t is top:
                if s.is_referenced() and not (s.is_assigned() or s.is_imported() or s.is_namespace()): used.add(s.get_name())
            elif s.is_global() and s.is_referenced(): used.add(s.get_name())
        for c in t.get_children(): rec(c)
    rec(top)
    return used, bound


def reads(code):
    """Names a listing reads before (re)assigning them, i.e. its inputs from earlier listings."""
    got, stored = set(), set()
    for st in ast.parse(code).body:
        names = [n for n in ast.walk(st) if isinstance(n, ast.Name)]
        got |= {n.id for n in names if isinstance(n.ctx, ast.Load)} - stored - ({n.id for n in names if isinstance(n.ctx, ast.Store)} if isinstance(st, ast.For) else set())
        if isinstance(st, ast.AugAssign): got |= {n.id for n in names} - stored
        stored |= {n.id for n in names if isinstance(n.ctx, ast.Store)}
    return got


def static(cells):
    """Per-listing static findings, in reading order with a cumulative namespace."""
    known, out, seeded = set(dir(builtins)) | {"__file__", "__name__"}, {}, False
    later = {}
    parsed = {}
    for c in cells:
        try: parsed[c["id"]] = globals_used(clean_cell(c["code"])[0])
        except SyntaxError: continue
        for n in parsed[c["id"]][1]: later.setdefault(n, c["id"])
    for c in cells:
        code, magics = clean_cell(c["code"]); f = []
        if c["id"] not in parsed:
            try: ast.parse(code); 
            except SyntaxError as e: f.append({"rule": "syntax-error", "severity": "high", "detail": f"line {e.lineno}: {e.msg}"})
            out[c["id"]] = f; continue
        used, bound = parsed[c["id"]]
        known |= bound
        for n in sorted(used - known):
            f.append({"rule": "used-before-definition" if n in later else "undefined-name", "severity": "high" if c.get("runnable", True) else "low",
                      "detail": f"{n} is defined only later, in {later[n]}" if n in later else f"{n} is never imported or defined (missing import?)"})
        for pat, msg, sev in DEPRECATED:
            m = re.search(pat, c["code"])
            if m: f.append({"rule": "outdated-api", "severity": sev, "detail": f"{m.group(0)}: {msg}"})
        seeded |= bool(SEED.search(code))
        if RANDOM.search(code) and not seeded: f.append({"rule": "nondeterministic", "severity": "low", "detail": f"{RANDOM.search(code).group(0)} without a fixed seed: printed numbers cannot be reproduced exactly"})
        for m in magics:
            if "pip install" in m and "==" not in m: f.append({"rule": "unpinned-dependency", "severity": "low", "detail": m})
        out[c["id"]] = f
    return out


NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:e-?\d+)?")


def compare(expected: list, value: str, stdout: str, random_code: bool):
    """Compare printed output. Returns (verdict, detail); 'volatile' output such as object addresses is skipped."""
    exp = "\n".join(o["text"] for o in expected if o["type"] in ("stream", "execute_result")).strip()
    exp = "\n".join(l for l in exp.split("\n") if not re.search(r"Figure size|at 0x|matplotlib|Requirement already|\|[█▏ ]", l)).strip()
    if not exp: return None, "manuscript shows only images or volatile output"
    got = "\n".join(x for x in (stdout.strip(), value or "") if x).strip()
    norm = lambda s: re.sub(r"\s+", " ", s).strip()
    if norm(exp) == norm(got): return True, "identical"
    if norm(re.sub(NUM, "#", exp)) == norm(re.sub(NUM, "#", got)):
        a, b = [float(x) for x in NUM.findall(exp)], [float(x) for x in NUM.findall(got)]
        if all(abs(x - y) <= 1e-3 * max(1, abs(x)) for x, y in zip(a, b)): return True, "equal within 1e-3"
        return (None if random_code else False), f"same layout, numbers differ (printed {a[:4]}, obtained {b[:4]})"
    a, b = [l.strip() for l in exp.split("\n")], [l.strip() for l in got.split("\n")]
    i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    n = sum(1 for l in difflib.ndiff(a, b) if l[0] in "+-")
    return False, f"{n} differing lines; first at line {i + 1}: printed {(a[i] if i < len(a) else '(end)')[:110]!r}, obtained {(b[i] if i < len(b) else '(end)')[:110]!r}"


def sandbox_cmd(python: Path, jobdir: Path):
    """No network, no home directory, read-only system, private /tmp, memory cap."""
    env = python.resolve().parent.parent if False else python.parent.parent
    ro = ["/usr", "/lib", "/lib64", "/bin", "/etc/fonts", "/etc/ld.so.cache", "/etc/alternatives"]
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--setenv", "HOME", "/work", "--setenv", "PATH", "/usr/bin:/bin",
           "--setenv", "MPLCONFIGDIR", "/tmp/mpl", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/work", "--chdir", "/work"]
    for r in ro:
        if Path(r).exists(): cmd += ["--ro-bind", r, r]
    return cmd + ["--ro-bind", str(env), str(env), "--bind", str(jobdir), "/job", "--", str(python), "-I", "/job/cellrunner.py"]


def execute(cells, python, cell_timeout=240, total_timeout=1500, prelude="", mem_gb=12, legacy_keras=""):
    if not shutil.which("bwrap"): return None, "bubblewrap is not installed; code was not executed"
    if not Path(python).exists(): return None, f"no execution environment at {python}"
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); shutil.copy(Path(__file__).parent / "data/cellrunner.py", d)
        (d / "job.json").write_text(json.dumps({"cells": [{"id": c["id"], "code": clean_cell(c["code"])[0]} for c in cells], "cell_timeout": cell_timeout, "prelude": prelude, "legacy_keras": legacy_keras}))
        cmd = ["prlimit", f"--rss={mem_gb << 30}", "--nproc=4096", "--", *sandbox_cmd(Path(python), d)]
        try: p = subprocess.run(cmd, capture_output=True, text=True, timeout=total_timeout); err = p.stderr[-1500:]
        except subprocess.TimeoutExpired: err = "total time limit reached"
        f = d / "results.jsonl"
        res = [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
        return {r["id"]: r for r in res}, err


def audit(ch, cfg: dict) -> dict:
    """cfg (studio.yaml -> code): python, fixtures {name: python source}, skip {eid: reason}, cell_timeout."""
    cells = [{"id": e.eid, "code": e.text, "expected": e.attrs.get("expected_outputs"), "runnable": "input" in e.attrs.get("classes", [])}
             for e in ch.elements if e.kind == "code" and (e.attrs.get("lang") in ("python", "py", "{.python") or "python" in e.attrs.get("classes", [])) and "other-tab" not in e.attrs["classes"]]
    if cells and not any(c["runnable"] for c in cells):  # plain Markdown/LaTeX books do not mark cells
        for c in cells: c["runnable"] = True
    st, out = static(cells), {}
    skip, fx = cfg.get("skip", {}) or {}, cfg.get("fixtures", {}) or {}
    run = [c for c in cells if c["runnable"] and c["id"] not in skip and not any(x["rule"] == "syntax-error" for x in st[c["id"]])]
    res, err = (None, "execution disabled") if not cfg.get("python") else execute(run, cfg["python"], cfg.get("cell_timeout", 240), cfg.get("total_timeout", 1500), "\n".join(f["source"] for f in fx.values()), legacy_keras=str(cfg.get("legacy_keras", "")))
    tainted, helpers = {}, set(dir(builtins))
    for c in cells:
        r = {"static": st[c["id"]], "code": c["code"]}
        if res is None or c not in run or c["id"] not in (res or {}):
            r |= {"status": "not_executed", "detail": skip.get(c["id"]) or ("illustrative fragment, not marked as an executable cell" if not c["runnable"] else "syntax error" if c not in run else err or "session ended before this listing")}
        else:
            x = res[c["id"]]; r["run"] = x
            code = clean_cell(c["code"])[0]; g, _ = globals_used(code); tree = ast.parse(code)
            defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
            rest = ast.unparse(ast.Module([n for n in tree.body if n not in defs], []))
            inputs = g | reads(rest)
            helpers |= {n.name for n in defs} | {a.asname or a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
            used = sorted({n for n, f in fx.items() if re.search(f["applies_to"], c["code"])} | {n for v, n in tainted.items() if v in inputs})
            for b in globals_used(code)[1]:   # results computed from substituted data stay marked
                if used: tainted[b] = used[0]
                else: tainted.pop(b, None)
            if used:                          # objects passed to calls may have been updated in place (training)
                for n in ast.walk(ast.parse(rest)):
                    if isinstance(n, ast.Call):
                        for a in n.args:
                            if isinstance(a, ast.Name) and a.id not in helpers: tainted[a.id] = used[0]
            if x["status"] != "ok": r |= {"status": "timeout" if x["status"] == "timeout" else "failed", "detail": x.get("error", "time limit")}
            else:
                v, d = compare(c["expected"], x.get("value", ""), x["stdout"], bool(RANDOM.search(c["code"])) or bool(used)) if c["expected"] else (None, "no printed output in the manuscript")
                r["comparison"] = d
                r["status"] = "output_differs" if v is False and not used else "passed_with_substitution" if used else "passed" if v else "passed_no_expected_output"
                r["detail"] = d + (f"; substituted: {', '.join(used)}" if used else "")
                if x.get("warnings"): r["static"] = r["static"] + [{"rule": "deprecation-warning", "severity": "medium", "detail": w} for w in x["warnings"]]
        out[c["id"]] = r
    return out
