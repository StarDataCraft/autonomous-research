"""Loads the built lab in headless Chrome, exercises it, saves screenshots. usage: python tests/ui_check.py [outdir]"""
import sys, os, time
from playwright.sync_api import sync_playwright
out=sys.argv[1] if len(sys.argv)>1 else "/tmp"; url="file://"+os.path.abspath(os.path.join(os.path.dirname(__file__),"..","interactive.html"))
with sync_playwright() as p:
    b=p.chromium.launch(executable_path="/usr/bin/google-chrome",args=["--no-sandbox"]); pg=b.new_page(viewport=dict(width=1280,height=1500)); err=[]
    pg.on("pageerror",lambda e:err.append(str(e))); pg.on("console",lambda m:err.append(m.text) if m.type=="error" and "ERR_" not in m.text else None)
    pg.goto(url+"#world",wait_until="domcontentloaded"); time.sleep(6); t0=pg.evaluate("S.e.t"); time.sleep(3); assert pg.evaluate("S.e.t")>t0
    pg.click("#finders [data-f=young]"); time.sleep(1); pg.screenshot(path=out+"/ui_world.png")
    # determinism inside the page and replay
    assert pg.evaluate("(()=>{const h=[];for(let i=0;i<2;i++){S.running=false;reset(SPEC.presets.ALL,3);S.e.step(2500);h.push(S.e.x.hash())}return h[0]===h[1]})()")
    pg.evaluate("S.running=false;reset();advance(9000)"); n=pg.evaluate("S.events.length"); print("events",n)
    if n: assert pg.evaluate("(()=>{replay(S.events[0].t);const h=S.e.t;back();S.running=false;return h<9000&&S.e.t===9000})()")   # one call, so no frame runs in between
    pg.evaluate("location.hash='what-if'"); time.sleep(.3); pg.select_option("#w-n","4"); pg.select_option("#w-T","8000"); pg.click("#w-run"); pg.wait_for_function("document.querySelector('#wstat').textContent.includes('finished')",timeout=180000)
    pg.select_option("#a-B","4000"); pg.click("#a-run"); pg.wait_for_function("document.querySelectorAll('#a-rel button').length==4",timeout=180000); pg.screenshot(path=out+"/ui_whatif.png",full_page=True)
    pg.click("#a-rel button:nth-child(4)"); time.sleep(1); assert pg.evaluate("S.e.n")>0
    for t in ("recorded","story"): pg.evaluate(f"location.hash='{t}'"); time.sleep(.5); pg.screenshot(path=f"{out}/ui_{t}.png",full_page=True)
    pg.set_viewport_size(dict(width=390,height=844))
    for t in ("world","what-if","recorded","story"):
        pg.evaluate(f"location.hash='{t}'"); time.sleep(.4); assert pg.evaluate("document.documentElement.scrollWidth")<=390,t
        if t in("world","story"): pg.screenshot(path=f"{out}/ui_m_{t}.png",full_page=True)
    pg.set_viewport_size(dict(width=1280,height=900)); pg.evaluate("setLang('zh');location.hash='story'"); time.sleep(1); t0=pg.evaluate("S.e.t"); time.sleep(1); assert pg.evaluate("S.e.t")>t0
    pg.screenshot(path=out+"/ui_story_zh.png",full_page=True); pg.click("[data-story=zh] [data-try]"); time.sleep(4); pg.click("#finders [data-f=give]"); time.sleep(1.5); pg.set_viewport_size(dict(width=1280,height=1700)); time.sleep(1); pg.screenshot(path=out+"/ui_world_zh.png")
    assert pg.evaluate("(()=>{S.running=false;reset();S.e.step(20000);return S.e.x.get(3)})()")==10324   # the story's promise
    left=set()
    for t in ("world","what-if","recorded"):
        pg.evaluate(f"location.hash='{t}'"); time.sleep(.6); left|=set(pg.evaluate("""[...document.querySelectorAll('main *')].filter(e=>e.checkVisibility()).flatMap(e=>[...e.childNodes]).filter(n=>n.nodeType===3&&/[A-Za-z]{4,}/.test(n.data)).map(n=>n.data.trim())"""))
    print("untranslated:",left); print("errors:",err); b.close(); assert not err
