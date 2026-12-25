"""Pictures for the two READMEs, taken from the real page: python web/readme_figures.py  (needs Playwright and Chrome)"""
import base64, io, os, time
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright
R=os.path.abspath(os.path.join(os.path.dirname(__file__),"..")); FONT="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
NAMES=["life","contest","prog","shadow","pump","coop","collapse","branch","memory","soil","algo","kin","verdict"]
TXT=dict(zh=lambda t,n:f"第 {t:,} 步    {n:,} 只" if n else f"第 {t:,} 步    全部灭绝",en=lambda t,n:f"Step {t:,}    {n:,} alive" if n else f"Step {t:,}    all dead")
with sync_playwright() as p:
    b=p.chromium.launch(executable_path=os.environ.get("CHROME","/usr/bin/google-chrome"),args=["--no-sandbox"]); pg=b.new_page(viewport=dict(width=940,height=900),device_scale_factor=2)
    pg.goto("file://"+R+"/interactive.html#story",wait_until="domcontentloaded"); time.sleep(5)
    for l in ("zh","en"):
        os.makedirs(f"{R}/figures/{l}",exist_ok=True); pg.evaluate(f"setLang('{l}')"); time.sleep(.5)
        for i,n in enumerate(NAMES,1): pg.locator(f"#{l}-fig-{n}").screenshot(path=f"{R}/figures/{l}/{i:02d}_{n}.png")
    # the collapse, frame by frame, from the engine; yellow lines are gifts
    pg.set_viewport_size(dict(width=900,height=900)); pg.evaluate("storyRun=false;S.running=false;document.querySelector('#dish').style.cssText='width:230px;max-width:none';S.preset='b8_global';S.seed=5;S.over={};reset()"); time.sleep(.3)
    fr=[]; T=[100,1500,3000,4500,6000,7000,8000,8800,9400,9700,9850,9950,10050,10150,10324]
    for t in T:
        d=pg.evaluate(f"(()=>{{S.e.step({t}-S.e.t);draw();return [S.e.t,S.e.n,document.querySelector('#dish').toDataURL()]}})()"); fr.append((d[0],d[1],Image.open(io.BytesIO(base64.b64decode(d[2].split(',')[1]))).convert("RGB")))
    b.close()
assert fr[-1][:2]==(10324,0)
for l in ("zh","en"):
    out=[]
    for t,n,im in fr:
        c=Image.new("RGB",(im.width,im.height+44),"#061716"); c.paste(im,(0,44)); ImageDraw.Draw(c).text((12,8),TXT[l](t,n),font=ImageFont.truetype(FONT,22),fill="#ffe28a"); out.append(c.quantize(64))
    out[0].save(f"{R}/figures/{l}/collapse.gif",save_all=True,append_images=out[1:],duration=[700]*(len(out)-1)+[2600],loop=0)
print([(t,n) for t,n,_ in fr])
