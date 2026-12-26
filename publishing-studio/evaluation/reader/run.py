"""python run.py MODEL.gguf : how many planted problems a local model finds, and how often it accuses a clean passage."""
import json, subprocess, sys, time, urllib.request as u, re
from pathlib import Path
D = json.loads((Path(__file__).parent / (sys.argv[2] if len(sys.argv) > 2 else "passages.json")).read_text()); SRV = "/tmp/m/lc/b/bin/llama-server"
PROMPT = (Path(__file__).parent / "prompt_zh.txt").read_text()
def ask(t):
    b = {"messages": [{"role": "user", "content": PROMPT.replace("{TEXT}", t)}], "temperature": 0, "max_tokens": 90, "chat_template_kwargs": {"enable_thinking": False}}
    r = json.load(u.urlopen(u.Request("http://127.0.0.1:8077/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600)); return r["choices"][0]["message"]["content"], r["usage"]["completion_tokens"]
def notes(a, t):
    out = []
    for l in a.split("\n"):
        p = [x.strip(" *「」“”\"") for x in re.split(r"[|｜]", l.strip(" |｜-"))]
        q = re.sub(r"\s", "", p[1]).strip("“”\"「」。，") if len(p) >= 3 else ""
        if len(q) > 1 and q in t: p[1] = q; out.append(p)          # the page also ignores spaces the model adds
    return out
p = subprocess.Popen([SRV, "-m", sys.argv[1], "--port", "8077", "-c", "4096", "-t", "2", "--reasoning-budget", "0"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    time.sleep(2)
    for _ in range(240):
        try: u.urlopen("http://127.0.0.1:8077/health"); break
        except Exception: time.sleep(1)   # 503 while the weights load
    hit = fp = 0; t0 = time.time(); log = []
    for b in D["bad"]:
        a, _ = ask(b["text"]); n = notes(a, b["text"]); h = bool(n); hit += h; print(b["type"], h, a.replace(chr(10), " // "), flush=True); log.append({"type": b["type"], "found": h, "answer": a})
    for t in D["ok"]: a, _ = ask(t); n = notes(a, t); fp += bool(n); print("ok", bool(n), a.replace(chr(10), " // "), flush=True); log.append({"clean": True, "accused": bool(n), "answer": a})
    r = {"model": Path(sys.argv[1]).stem, "found": hit, "of": len(D["bad"]), "clean_accused": fp, "clean": len(D["ok"]), "seconds": round(time.time() - t0)}; print(r); (Path(__file__).parent / f"{r['model']}_{Path(sys.argv[2]).stem if len(sys.argv) > 2 else 'passages'}.json").write_text(json.dumps({**r, "log": log}, ensure_ascii=False, indent=1))
finally: p.terminate(); p.wait()
