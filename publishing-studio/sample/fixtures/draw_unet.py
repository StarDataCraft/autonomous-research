"""Redraws the U-Net figure from the architecture in listing ch03.code.0008 (channel counts and sizes
follow from the code: three 5x5 convolutions down, three up, max-pool / upsample by 2, additive skips)."""
import sys, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": ["Noto Sans CJK JP"], "svg.fonttype": "path"})
fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.set_xlim(0, 14.4); ax.set_ylim(0, 7.2); ax.axis("off")
def box(x, y, t, s, c): 
    ax.add_patch(plt.Rectangle((x, y), 1.9, 1.05, fc=c, ec="#222", lw=1)); ax.text(x + .95, y + .66, t, ha="center", va="center", fontsize=9.5); ax.text(x + .95, y + .27, s, ha="center", va="center", fontsize=8, color="#333")
def arr(a, b, **k): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", lw=1.1, color=k.get("c", "#222"), ls=k.get("ls", "-"), shrinkA=0, shrinkB=0))
D, U = "#d6e4f0", "#f3e2c7"
box(.1, 5.4, "入力 1", "28×28", "#fff"); box(12.4, 5.4, "出力 1", "28×28", U)
box(2.6, 5.4, "Conv 32", "28×28", D); box(4.0, 3.2, "Conv 64", "14×14", D); box(5.4, 1.0, "Conv 64", "7×7", D)
box(7.5, 1.0, "Conv 64", "7×7", U); box(8.9, 3.2, "Conv 32", "14×14", U)
arr((2.0, 5.92), (2.6, 5.92)); arr((4.1, 5.4), (4.6, 4.25)); arr((5.5, 3.2), (6.0, 2.05)); arr((7.3, 1.52), (7.5, 1.52)); arr((8.8, 2.05), (9.4, 3.2)); arr((10.3, 4.25), (12.7, 5.4))
arr((5.9, 3.72), (8.9, 3.72), ls="--", c="#a33"); arr((4.5, 5.92), (12.4, 5.92), ls="--", c="#a33")
ax.text(3.95, 4.72, "↓2", fontsize=9, ha="right"); ax.text(5.35, 2.52, "↓2", fontsize=9, ha="right"); ax.text(9.35, 2.45, "↑2", fontsize=9); ax.text(11.9, 4.6, "↑2", fontsize=9)
ax.text(8.4, 6.12, "残差接続（加算）", ha="center", fontsize=8.5, color="#a33"); ax.text(7.4, 3.9, "残差接続（加算）", ha="center", fontsize=8.5, color="#a33")
ax.text(4.0, .35, "下降経路", ha="center", fontsize=9.5); ax.text(10.6, .35, "上昇経路", ha="center", fontsize=9.5)
fig.savefig(sys.argv[1], bbox_inches="tight", pad_inches=.03)
