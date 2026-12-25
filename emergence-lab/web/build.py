"""Assemble the single-file lab: python web/build.py  ->  interactive.html"""
import base64, json, os, subprocess, sys
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); sys.path[:0]=[R,os.path.join(R,"experiments")]
from emlab.engine import _I,_F,DEFAULT,STATS,ASSAY_NAMES,ACTIONS; from emlab.algos import EVAL_CFG; from conditions import MAIN,COOP
subprocess.run(["tsc","-p",R+"/web/tsconfig.json"],check=True)
rd=lambda p,d="":open(os.path.join(R,p),encoding="utf8").read() if os.path.exists(os.path.join(R,p)) else d
spec=dict(ints=_I,floats=_F,defaults=DEFAULT,presets={**MAIN,**COOP},stats=STATS,assay=ASSAY_NAMES,actions=ACTIONS,evalcfg=EVAL_CFG)
wasm=base64.b64encode(open(R+"/build/engine.wasm","rb").read()).decode()
js=lambda i,s,t="text/javascript":f'<script id="{i}" type="{t}">\n{s}\n</script>\n'
data=rd("results/web_data.json","{}")
S=js("s-spec","const SPEC="+json.dumps(spec,indent=0)+";")+js("s-wasm",f'const WASM64="{wasm}";')+js("s-data","const DATA="+data.replace("<","\\u003c")+";")+js("s-engine",rd("build/js/engine.js"))+js("s-algos",rd("build/js/algos.js"))+js("s-worker",rd("build/js/worker.js"),"text/plain")+js("s-zh",rd("build/js/zh.js"))+js("s-lab",rd("build/js/lab.js"))
subprocess.run([sys.executable,R+"/web/story.py"],check=True); h=rd("web/page.html")
for l in ("zh","en"):
    st=rd(f"docs/story.{l}.html"); i=st.index("<h3>"); h=h.replace(f"<!--HERO-{l.upper()}-->",st[:i]).replace(f"<!--STORY-{l.upper()}-->",st[i:].replace('id="fig-',f'id="{l}-fig-'))
h=h.replace("<!--SCRIPTS-->",S)
open(R+"/interactive.html","w",encoding="utf8").write(h); print(len(h)//1024,"KB")
