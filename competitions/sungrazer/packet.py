"""Build a private offline review sheet from a forward/point JSON window."""

from pathlib import Path
from base64 import b64encode
from html import escape
from io import BytesIO
import json, sys
from PIL import Image
from inspect_tracks import stack

STYLE = """
body{font:16px/1.55 system-ui;background:#081724;color:#e3eef6;margin:4vw auto;max-width:1100px;padding:0 4vw}
h1{font-size:26px}b,h2{color:#8de2ce}button{border:1px solid #8de2ce;color:inherit;background:#123448;padding:9px 15px;border-radius:7px}
section{display:flex;flex-wrap:wrap;gap:10px}figure{margin:0;padding:7px;background:#123048;border-top:3px solid #527695}
figure.future{border-color:#ffbd6f}figcaption{font-size:13px}
img{display:block;image-rendering:pixelated;width:150px;height:150px}
div{position:relative}div:after{content:"";position:absolute;inset:37%;border:1px solid #71e7d6;border-radius:100%}
.clean div:after{display:none}small{color:#ffbd6f}
"""


def packet(folder, record, k):
    cam = record["camera"]
    if cam not in ("c2", "c3") or not 0 <= k < len(record["tracks"]):
        raise ValueError("Invalid camera or rank")
    xy = record["tracks"][k]
    names = list(record["inputs"])
    if any(Path(n).name != n or not n.endswith(f"_{cam}_1024.jpg") for n in names):
        raise ValueError("Expected local LASCO JPEG filenames")
    stats = stack(folder, record, xy)
    check = record["checks"][k]
    info = "预测越界或对照不足"
    if check:
        info = f"后四帧达标 {check['hits']}/4 · 平移对照排名 {check['rank']}/{check['count']}"
    if stats:
        info += f" · 叠加图最强峰离中心 {stats['peak_distance']} px"
    html = [
        f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>SOHO 轨迹复核</title><style>{STYLE}</style>
    <b>SOHO / LASCO {cam.upper()} · LOCAL</b><h1>轨迹 #{k+1} · 仅供人工复核</h1>
    <p>{info}</p><button onclick="document.body.classList.toggle('clean')">显示或隐藏预测圈</button>
    <p>每格为 51 × 51 像素原图局部，圆心为预测点，坐标从左上起算。<small>橙色为后四帧，未参与拟合。</small>检查亮点是否贯穿圆心，尤其注意横穿的恒星与遮挡边缘。</p><section>"""
    ]
    for j, (name, stamp, (x, y)) in enumerate(
        zip(names, record["times"], xy, strict=True)
    ):
        u, v = round(x), round(y)
        with Image.open(folder / cam / name) as im:
            tile = im.crop((u - 25, v - 25, u + 26, v + 26))
            b = BytesIO()
            tile.save(b, format="PNG")
        src = b64encode(b.getvalue()).decode()
        tag = "future" if j >= len(names) - 4 else "fit"
        html.append(
            f'<figure class="{tag}"><div><img alt="frame {j+1}" src="data:image/png;base64,{src}"></div><figcaption>{escape(stamp[:16].replace("T"," "))} UTC<br>X {x:.1f}　Y {y:.1f}</figcaption></figure>'
        )
    return (
        "".join(html)
        + "</section><p>影像来源 SOHO / ESA & NASA。请对照项目报告和确认清单，勿将预测坐标当作实测位置。</p></html>"
    )


if __name__ == "__main__":
    root, window, rank, output = sys.argv[1:]
    Path(output).write_text(
        packet(Path(root), json.loads(Path(window).read_text()), int(rank) - 1)
    )
