"""Create a private, offline comparison of a C3 path and subsequent C2 path."""

from pathlib import Path
from html import escape
import sys, json
from urllib.request import urlopen
from packet import packet
from bridge import bridge
from triage import FEED, reports, duplicates


def render(root, c2, i, c3, j, feed):
    if not feed:
        raise ValueError("Report lookup unavailable")
    if c2["camera"] != "c2" or c3["camera"] != "c3":
        raise ValueError("Expected C2 then C3")
    pages = []
    overlaps = []
    for d, k in [(c3, j), (c2, i)]:
        pages.append(escape(packet(root, d, k), quote=True))
        overlaps.extend(duplicates(d, d["tracks"][k], feed))
    checks = bridge(root, c2, i, c3, j)
    a = checks["historical"]
    b = checks["overlay"]
    m = checks["interpolation"]
    matches = "".join(
        f"<li>{escape(r['report'])} · 同时刻 {r['shared']} 个点，5 像素内 {r['close']} 个，中位距离 {r['median_px']:.2f} px</li>"
        for r in overlaps
    )
    label = (
        "与已有报告重合，优先排查重复" if overlaps else "当前报告页未匹配，仍须独立核实"
    )
    agreement = (
        "两种标定均相容"
        if a["compatible"] and b["compatible"]
        else "两种标定未同时通过"
    )
    gap = (
        "间隔帧数据不足"
        if not m
        else f"{m['hits']} / {checks['gap_frames']} 帧有支持 · 平移排名 {m['rank']} / {m['count']}"
    )
    return f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SOHO 双相机复核</title>
<style>body{{background:#071522;color:#e7edf7;max-width:1120px;margin:auto;padding:4vw;font:16px/1.65 system-ui}}
header,nav{{display:flex;gap:12px;flex-wrap:wrap}}article{{background:#132b40;padding:16px;border-radius:10px;flex:1 1 215px}}strong{{display:block;font-size:25px}}b,a{{color:#83e3d2}}h1{{font-size:clamp(23px,4vw,34px)}}p{{color:#bed2e3}}button{{color:white;background:#15374c;padding:12px;border:1px solid #40617a;border-radius:6px}}button.active{{background:#76dacc;color:#042231}}iframe{{width:100%;border:0;height:80vh;margin-top:14px}}</style>
<b>SOHO · LASCO / 本地复核</b><h1>{label}</h1>
<header><article>跨相机时间间隔<strong>{a['gap_hours']:.2f} h</strong></article>
<article>历史标定位置差<strong>{a['position_px']:.2f} px</strong></article>
<article>太阳圆圈标定位置差<strong>{b['position_px']:.2f} px</strong></article></header>
<p>{agreement}。速度差 {a['velocity_px_h']:.2f} C3 像素/小时。{gap}。间隔位置由两个端点插值，不能证明轨道身份。</p>
<ul>{matches}</ul><p>只查阅了<a href="{FEED}">近期报告首页</a>。未匹配不代表无人报告。坐标为预测值，未经项目方确认。请保留在本机。</p>
<nav><button class="active" onclick="flip(0)">C3 · 较早</button><button onclick="flip(1)">C2 · 较晚</button></nav>
<iframe title="C3" srcdoc="{pages[0]}" sandbox="allow-scripts"></iframe>
<iframe title="C2" srcdoc="{pages[1]}" sandbox="allow-scripts" hidden></iframe>
<script>function flip(k){{document.querySelectorAll('iframe').forEach((f,i)=>f.hidden=i!==k);document.querySelectorAll('button').forEach((b,i)=>b.classList.toggle('active',i===k))}}</script></html>"""


if __name__ == "__main__":
    _, root, p2, k2, p3, k3, out = sys.argv
    feed = reports(urlopen(FEED, timeout=30).read().decode())
    Path(out).write_text(
        render(
            Path(root),
            json.loads(Path(p2).read_text()),
            int(k2) - 1,
            json.loads(Path(p3).read_text()),
            int(k3) - 1,
            feed,
        )
    )
