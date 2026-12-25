"""Build the printable card game: cards-zh.pdf and cards-en.pdf (A4, two pages, single-sided)."""
import asyncio, os
from pathlib import Path
from playwright.async_api import async_playwright

HERE = Path(__file__).parent
ICON = [
    '<path d="M-34 60V-8C-34-20-20-20-20-8V-50C-20-62-6-62-6-50V-58C-6-70 9-70 9-58V-48C9-58 24-58 24-46V-26C26-34 38-32 37-22L32 30Q30 52 18 60Z"/>',
    '<path d="M-14-46C-20-22-10-6-10 6C-10 14 10 14 10 6C10-6 20-22 14-46C8-62-8-62-14-46ZM-10 20H10C12 40 8 46 0 46S-12 40-10 20Z" transform="scale(1.25) translate(0 8)"/>',
    '<path class="l" d="M-22-62V62M-22-62H8M-22-31H-4M-22 0H8M-22 31H-4M-22 62H8M34 58V-58M20-42L34-58L48-42"/>',
    '<path d="M-56-46H56V26H4L-24 56V26H-56Z"/>',
    '<path class="l" d="M-52-28H52M-46-24V36M-23-24V36M0-24V36M23-24V36M46-24V36"/>',
    '<path d="M-60-50H60V34H-60Z"/><path fill="#fff" d="M-48-38H-6V-6H-48ZM6-38H48V-6H6Z"/><circle cx="-32" cy="38" r="15"/><circle cx="32" cy="38" r="15"/>']
T = {
 "zh": dict(a="嫌疑人甲", b="嫌疑人乙", flap="现场", fold="沿虚线向后折，藏起下半截",
  c=[("惯用手","左手","右手","左手"),("鞋码","42 码","42 码","44 码"),("身高","高个子","矮个子","高个子"),("口音","本地","本地","外地"),("头发","短发","长发","短发"),("怎么来的","坐车","坐车","走路")],
  h="谁是凶手？", s="2 至 30 人，约 10 分钟。先剪下第一页的六张卡，把下半截向后折好。这一页只给主持人看。",
  st=[("开场","六张卡正面朝上摆开。告诉大家：“嫌疑人只有甲和乙。六条线索，只来得及查三条。你们自己挑。”"),
      ("查案","大家商量选一张，翻开下半截，看现场留下了什么。再请大家说：谁更可疑？有几成把握？记在下面。重复三次。"),
      ("宣判","请大家指认凶手，然后翻开剩下的三张。")],
  g=("线索","第一条","第二条","第三条"), r=("更可疑的是谁","几成把握"),
  e=[("如果三条都选了能区分甲乙的","线索全指向甲，把握越来越高。翻开剩下三张：鞋码、口音、怎么来的，现场和两个人都对不上。"),
     ("如果选中了甲乙一样的线索","现场和两人都不同，说明两个都不是凶手。问大家：当时为什么会选它？有没有人觉得它没用？")],
  wh="为什么会这样", wp="“能区分甲和乙”的线索，只能回答“谁更像”。要发现“两个都不是”，得去查两人一样的地方。那种线索看起来没用，所以常被跳过。",
  q="一起聊三个问题", qs=["你们最近在哪件事上，只在两个答案里挑？","有什么是大家都默认、所以没人查过的？","如果留四分之一的时间去查“没用”的地方，会先查什么？"],
  ev="研究依据：在我们的计算机模拟里，当两个理论都错时，每 100 队中自信选错、毫无察觉的，均匀检查为 20 队，只查能区分的为 36 队。反过来，当其中一个理论是对的，只查能区分的更容易选对。未经同行评审。", u="github.com/StarDataCraft/autonomous-research"),
 "en": dict(a="Suspect A", b="Suspect B", flap="At the scene", fold="Fold back along the dashed line to hide this half",
  c=[("Writes with","Left hand","Right hand","Left hand"),("Shoe size","42","42","44"),("Height","Tall","Short","Tall"),("Accent","Local","Local","From elsewhere"),("Hair","Short","Long","Short"),("Arrived","By bus","By bus","On foot")],
  h="Who did it?", s="2 to 30 people, about 10 minutes. Cut out the six cards on page one and fold the lower half behind. This page is for the host only.",
  st=[("Open","Lay the six cards face up. Say: \"There are only two suspects, A and B. There are six clues and time to check three. You choose.\""),
      ("Investigate","The group picks a card and unfolds it to see what was found at the scene. Ask: who looks guiltier, and how sure are you out of ten? Note it below. Do this three times."),
      ("Accuse","Ask the group to name the culprit. Then unfold the other three cards.")],
  g=("Clue","First","Second","Third"), r=("Who looks guiltier","How sure, out of 10"),
  e=[("If all three clues separated A from B","Everything points to A, and confidence climbs. Now unfold the rest: shoes, accent and arrival match neither of them."),
     ("If they picked a clue where A and B are the same","The scene differs from both, so it was neither. Ask why they chose it. Did anyone say it was useless?")],
  wh="Why this happens", wp="A clue that separates A from B can only answer \"which one fits better?\" To find out that it was neither, you have to check where they are the same. Those clues look useless, so they tend to be skipped.",
  q="Three questions to discuss", qs=["Where are you choosing between only two answers right now?","What does everyone assume, so that nobody has checked it?","With a quarter of your time set aside for \"useless\" checks, what would you look at first?"],
  ev="The evidence: in our computer simulations, when both theories were wrong, 20 teams in 100 confidently picked one and suspected nothing if they checked evenly, and 36 if they checked only what separates the theories. When one theory was right, checking what separates them picked it more often. Not peer reviewed.", u="github.com/StarDataCraft/autonomous-research")}
CSS = """@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;color:#1c0f3a;font:11.5pt/1.5 "Noto Sans CJK SC","Noto Sans SC",sans-serif}h1,h2,h3,p,ol{margin:0}
.p{width:210mm;height:297mm;padding:12mm;break-after:page;overflow:hidden}.p:last-child{break-after:auto}
.g{display:grid;grid-template-columns:repeat(3,62mm);grid-template-rows:repeat(2,136.5mm);justify-content:center}
.c{border:.3mm solid #8d82a8;display:grid;grid-template-rows:86mm 1fr}.f{background:#cdbdff;padding:5mm;display:grid;grid-template-rows:auto 1fr auto;gap:2mm}.f h2{font-size:19pt;line-height:1.2;text-align:center}.f svg{width:34mm;height:34mm;place-self:center;fill:#1c0f3a}.l{fill:none;stroke:#1c0f3a;stroke-width:9;stroke-linecap:round}
.f div{display:flex;justify-content:space-between;align-items:baseline;background:#fff;border-radius:2mm;padding:1.5mm 3mm;font-size:10.5pt}.f div+div{margin-top:1.5mm}.f b{font-size:13pt}.f section{display:block}
.s{border-top:.5mm dashed #1c0f3a;padding:4mm 5mm;display:grid;align-content:space-between;text-align:center}.s small{font-size:8.5pt;color:#5b4f78;line-height:1.35}.s span{font-size:10.5pt}.s strong{display:block;font-size:21pt;line-height:1.2}.x strong{color:#d5310f}
.h{padding:16mm 18mm;display:grid;align-content:space-between}.h h1{font-size:32pt;line-height:1.1;font-weight:900}.h h2{font-size:15pt;line-height:1.3}.h ol{padding-left:6mm}.h li{margin-top:1.5mm}.h>header{display:grid;gap:3mm}
table{width:100%;border-collapse:collapse}th,td{border:.3mm solid #1c0f3a;height:9.5mm;padding:0 3mm;text-align:left;font-weight:400;width:22%}th{background:#cdbdff;font-weight:700}
.e{display:grid;grid-template-columns:1fr 1fr;gap:6mm}.e div{background:#efeaff;border-radius:2mm;padding:4mm 5mm}.e h3{font-size:12pt;line-height:1.35;margin-bottom:1.5mm}.k{font-size:9.5pt;color:#4a3f66}"""

def html(l):
    t = T[l]
    cards = "".join(f'<div class="c {"x" if a == b else ""}"><div class="f"><h2>{n}</h2><svg viewBox="-75 -75 150 150">{ICON[i]}</svg><section><div>{t["a"]}<b>{a}</b></div><div>{t["b"]}<b>{b}</b></div></section></div>'
                    f'<div class="s"><small>{t["fold"]}</small><span>{t["flap"]}<strong>{s}</strong></span><small></small></div></div>' for i, (n, a, b, s) in enumerate(t["c"]))
    li = lambda xs: "".join(f"<li>{x}</li>" for x in xs)
    return f"""<!DOCTYPE html><html lang="{l}"><meta charset="utf-8"><title>{t['h']}</title><style>{CSS}</style><div class="p"><div class="g">{cards}</div></div>
<div class="p h"><header><h1>{t['h']}</h1><p>{t['s']}</p></header><ol>{li(f'<b>{a}</b>　{b}' if l == 'zh' else f'<b>{a}.</b> {b}' for a, b in t['st'])}</ol>
<table><tr>{''.join(f'<th>{x}</th>' for x in t['g'])}</tr>{''.join(f'<tr><th>{x}</th><td></td><td></td><td></td></tr>' for x in t['r'])}</table>
<div class="e">{''.join(f'<div><h3>{a}</h3><p>{b}</p></div>' for a, b in t['e'])}</div><div><h2>{t['wh']}</h2><p>{t['wp']}</p></div><div><h2>{t['q']}</h2><ol>{li(t['qs'])}</ol></div><p class="k">{t['ev']} {t['u']}</p></div></html>"""

async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path=os.environ.get("CHROME")); pg = await b.new_page()
        for l in T:
            await pg.set_content(html(l)); await pg.evaluate("document.fonts.ready")
            await pg.pdf(path=str(HERE / f"cards-{l}.pdf"), prefer_css_page_size=True, print_background=True)
        await b.close()

if __name__ == "__main__":
    asyncio.run(main())
