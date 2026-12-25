"""Local review interface: standard library only, bound to 127.0.0.1.

Decisions need a reviewer name and are stored as append-only events. A random token in the page
protects the POST endpoint from other web pages open in the same browser."""
from __future__ import annotations
import html, json, secrets, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from . import pandoc as P, japanese as J, pipeline as PL

LOCK = threading.Lock()


def render(mds):
    """Markdown segments -> HTML with native MathML (no network needed). Raw HTML in the text is escaped."""
    if not mds: return []
    ast = P.wrap([b for m in P.md_to_inlines(mds) for b in ({"t": "Div", "c": [["", ["seg"], []], [{"t": "Para", "c": m}]]},)])
    for n in P.walk(ast["blocks"]):
        if n["t"] == "RawInline": n["t"], n["c"] = "Str", n["c"][1]
        if n["t"] == "Link" and n["c"][2][0].split(":")[0].lower() in ("javascript", "data", "vbscript"): n["c"][2][0] = "#"
    return [x.split("</div>")[0] for x in P.write(ast, "html", ["--mathml"]).decode().split('<div class="seg">')[1:]]


CSS = """:root{--bg:#fff;--fg:#1c1e21;--mut:#5d646d;--line:#d9dde2;--acc:#1f5f8b;--soft:#f4f6f8;--bad:#a8321e;--ok:#23683c}
@media(prefers-color-scheme:dark){:root{--bg:#16181b;--fg:#e6e8ea;--mut:#a0a7af;--line:#363b41;--acc:#8cc3ea;--soft:#202428;--bad:#f0937f;--ok:#86cf9d}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.65 "Hiragino Sans","Noto Sans JP","Yu Gothic",system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 20px;display:flex;gap:14px;flex-wrap:wrap;align-items:center;z-index:2}
h1{font-size:17px;margin:0}main{padding:16px 20px;max-width:1500px;margin:auto}.seg-row{display:grid;grid-template-columns:1fr 1fr 300px;gap:18px;padding:14px 0;border-bottom:1px solid var(--line)}
.seg-row>div{min-width:0;overflow-wrap:anywhere}.seg-row p{margin:0}.meta{font-size:12.5px;color:var(--mut)}.st{font-weight:600}.accepted{color:var(--ok)}.rejected{color:var(--bad)}.why{border-top:1px solid var(--line);margin-top:8px;padding-top:6px;font-size:13px}
button,select,input,textarea{font:inherit;color:var(--fg);background:var(--bg);border:1px solid var(--line);border-radius:5px;padding:5px 10px}button{cursor:pointer}button:hover{border-color:var(--acc)}:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
textarea{width:100%;min-height:120px;margin-top:6px}.f{font-size:13px;margin:4px 0}.high,.critical{color:var(--bad)}math{font-size:1.05em}code{background:var(--soft);padding:0 3px;border-radius:3px;overflow-wrap:anywhere}
table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{text-align:left;vertical-align:top;border-bottom:1px solid var(--line);padding:6px 10px 6px 0;overflow-wrap:anywhere}.scroll{overflow-x:auto}
@media(max-width:900px){.seg-row{grid-template-columns:1fr}}"""

JS = """const T=document.body.dataset.token,who=document.getElementById('who');try{who.value=localStorage.sps||''}catch(e){}
who.oninput=()=>{try{localStorage.sps=who.value}catch(e){}};
async function act(id,action,row){if(!who.value.trim()){who.focus();say('Enter your name first: decisions are recorded under it.');return}
let text=null;if(action==='revise'){const t=row.querySelector('textarea');if(t.hidden){t.hidden=false;t.focus();return}text=t.value}
const r=await fetch('/api/decide',{method:'POST',headers:{'Content-Type':'application/json','X-SPS':T},body:JSON.stringify({id,action,text,by:who.value,reason:row.querySelector('.reason').value})});
const d=await r.json();if(d.error){say(d.error);return}const s=row.querySelector('.st');s.textContent=d.status+' · '+d.reviewer;s.className='st '+d.status;if(d.html){row.querySelector('.ja').innerHTML=d.html;row.querySelector('textarea').hidden=true}say(id+': '+d.status)}
function say(m){document.getElementById('msg').textContent=m}
document.querySelectorAll('button[data-a]').forEach(b=>b.onclick=()=>act(b.dataset.id,b.dataset.a,b.closest('.seg-row')));
document.getElementById('flt').onchange=e=>document.querySelectorAll('.seg-row').forEach(r=>{const v=e.target.value,s=r.querySelector('.st').textContent;r.style.display=v==='all'||(v==='correction'?r.dataset.c==='correction':v==='flagged'?r.dataset.f!=='0':s.startsWith(v))?'':'none'})"""


def rows_html(pj, cid, editable=True):
    ch, cur = pj.chapter(cid), J.current(pj)
    fs = {}
    for f in PL.findings(pj):
        if f["chapter"] == cid and f["triage"] != "dismissed": fs.setdefault(f["eid"], []).append(f)
    seg = [e for e in ch.elements if e.translatable]
    zh, ja = render([e.md for e in seg]), render([cur[e.eid]["proposed"] if e.eid in cur else "—" for e in seg])
    E, out = html.escape, []
    for e, a, b in zip(seg, zh, ja):
        t = cur.get(e.eid); x = json.loads(t["evidence"] or "{}") if t and t["evidence"].startswith("{") else {}
        why = "".join(f"<div class=f><b>{E(c['kind'])}</b>: {E(c['reason'])}<br><span class=meta>根拠: {E(c['evidence'])}</span></div>" for c in x.get("corrections", []))
        why += "".join(f"<div class=f>別案: {E(c)}</div>" for c in x.get("alternatives", []))
        fl = fs.get(e.eid, [])
        fh = "".join(f"<div class='f {f['severity']}'>{E(f['severity'])} · {E(f['rule'])} <span class=meta>({f['method']})</span><br>{E(f['message'][:220])}</div>" for f in fl)
        ctl = (f"<div><input class=reason placeholder='Reason (optional)' aria-label='Reason for {t['id']}' style='width:100%;margin:6px 0'>" + " ".join(f"<button data-a={k} data-id={t['id']}>{k.title()}</button>" for k in ("accept", "revise", "reject", "defer")) + f"<textarea hidden aria-label='New wording'>{E(t['proposed'])}</textarea></div>") if t and editable else ""
        st = f"<div class='st {t['status']}'>{t['status']}" + (f" · {E(t['reviewer'])}" if t["reviewer_type"] == "human" else "") + f"</div><div class=meta>{t['id']} · drafted by {E(t['history'][0]['actor'])}</div>" if t else "<div class=st>no draft</div>"
        out.append(f"<div class=seg-row data-c='{t['category'] if t else ''}' data-f={len(fl)}><div lang=zh><div class=meta>{e.eid}</div>{a}</div><div lang=ja><div class=meta>{e.kind}</div><div class=ja>{b}</div>{f'<div class=why>{why}</div>' if why else ''}</div><div>{st}{ctl}{fh}</div></div>")
    return "".join(out)


def serve(pj, port=8765, block=True):
    token = secrets.token_urlsafe(24)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def send(self, body, code=200, ct="text/html; charset=utf-8"):
            b = body.encode(); self.send_response(code); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b)))
            self.send_header("X-Frame-Options", "DENY"); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            if self.headers.get("Host") not in hosts: return self.send("forbidden", 403)
            with LOCK:
                cids = [c.cid for c in pj.chapters()]; cid = self.path.strip("/") or next((c for c in cids if any(e.startswith(c + ".") for e in J.current(pj))), cids[0])
                if cid not in cids: return self.send("not found", 404)
                nav = " ".join(f"<a href='/{c}'{' aria-current=page' if c == cid else ''}>{c}</a>" for c in cids)
                body = rows_html(pj, cid)
            self.send(f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'><title>Review {cid}</title><style>{CSS}</style><body data-token='{token}'><header><h1>{html.escape(pj.config['title'])}</h1><nav>{nav}</nav>"
                      f"<label>Reviewer <input id=who autocomplete=name></label><label>Show <select id=flt><option value=all>all segments<option value=pending>pending<option value=correction>corrections and queries<option value=flagged>with findings<option value=accepted>accepted<option value=rejected>rejected<option value=deferred>deferred</select></label><span id=msg role=status class=meta></span></header><main>{body}</main><script>{JS}</script>")
        def do_POST(self):
            if self.path != "/api/decide" or self.headers.get("Host") not in hosts or not secrets.compare_digest(self.headers.get("X-SPS", ""), token): return self.send('{"error":"forbidden"}', 403, "application/json")
            try:
                d = json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 1 << 20)))
                with LOCK:
                    if d["action"] == "revise": P.md_to_inlines([d["text"]])
                    pj.decide(d["id"], d["action"], d["by"], "human", d.get("text"), d.get("reason", "")); c = pj.change(d["id"])
                r = {"status": c["status"], "reviewer": c["reviewer"], "html": render([c["proposed"]])[0] if d["action"] == "revise" else ""}
            except Exception as e: r = {"error": f"{type(e).__name__}: {e}"}
            self.send(json.dumps(r, ensure_ascii=False), 200, "application/json")

    s = ThreadingHTTPServer(("127.0.0.1", port), H)
    if not block: threading.Thread(target=s.serve_forever, daemon=True).start(); return s, token
    print(f"Review interface: http://127.0.0.1:{port}/  (Ctrl-C to stop)")
    try: s.serve_forever()
    except KeyboardInterrupt: pass
