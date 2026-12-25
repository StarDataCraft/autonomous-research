"""Runs inside the sandbox: executes notebook/book cells in one namespace and records each result."""
import ast, contextlib, io, json, os, sys, time, traceback, signal, builtins
job = json.load(open("/job/job.json"))
os.environ.update(MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="", TF_CPP_MIN_LOG_LEVEL="3", HF_HUB_OFFLINE="1", TF_USE_LEGACY_KERAS=job.get("legacy_keras", ""))
import warnings
ns = {"__name__": "__main__"}
seedcode = "import random; random.seed(0)\ntry:\n import numpy; numpy.random.seed(0)\nexcept ImportError: pass\n"
exec(seedcode, {})
if job.get("prelude"): exec(compile(job["prelude"], "<fixtures>", "exec"), ns)
class Timeout(Exception): pass
def alarm(*a): raise Timeout()
signal.signal(signal.SIGALRM, alarm)
out = open("/job/results.jsonl", "w")
for c in job["cells"]:
    rec, buf, t0 = {"id": c["id"]}, io.StringIO(), time.time()
    signal.alarm(job["cell_timeout"])
    try:
        with warnings.catch_warnings(record=True) as W, contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            warnings.simplefilter("always")
            tree = ast.parse(c["code"]); last = None
            if tree.body and isinstance(tree.body[-1], ast.Expr) and not c["code"].rstrip().endswith(";"): last = ast.Expression(tree.body.pop().value)
            exec(compile(tree, c["id"], "exec"), ns)
            if last is not None:
                v = eval(compile(last, c["id"], "eval"), ns)
                if v is not None: rec["value"] = repr(v)[:20000]
        rec["status"] = "ok"
        rec["warnings"] = sorted({f"{w.category.__name__}: {str(w.message)[:200]}" for w in W if issubclass(w.category, (DeprecationWarning, FutureWarning, PendingDeprecationWarning)) and str(c["id"]) == str(w.filename)})
    except Timeout: rec["status"] = "timeout"
    except BaseException as e:
        rec.update(status="error", error=f"{type(e).__name__}: {str(e)[:600]}", missing=getattr(e, "name", None) if isinstance(e, ImportError) else None)
    finally: signal.alarm(0)
    rec["stdout"] = buf.getvalue()[-20000:]; rec["seconds"] = round(time.time() - t0, 3)
    out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
    try:
        import matplotlib.pyplot as plt; plt.close("all")
    except Exception: pass
