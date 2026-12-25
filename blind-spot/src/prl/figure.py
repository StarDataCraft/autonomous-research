"""Static dot-and-interval figure for the briefing; reads stored results only."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS = [("Errors not selected for detectability", None), ("Three development domains", ("c2c", "A1")), ("Held-out domain", ("c6c", "G1")),
        ("Errors selected to be detectable", None), ("by evenly spread trials", ("c1", "P1")), ("by EIG's own trials", ("c2b", "A1")),
        ("Same-sized error, rivals can refit", None), ("placed where EIG rarely looks", ("c3", "M1")), ("placed where EIG looks most", ("c3", "M2")),
        ("Same-sized error, rivals locked", None), ("placed where EIG rarely looks", ("c5", "L2")), ("placed where EIG looks most", ("c5", "L1"))]


def draw(root, out):
    ink, sub, blue = "#191919", "#666666", "#257de0"
    fig, ax = plt.subplots(figsize=(8, 6.2), dpi=160); fig.patch.set_facecolor("white")
    for y, (lab, ref) in enumerate(ROWS):
        if ref is None:
            ax.text(-.02, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", color=ink, weight="bold", fontsize=9.5); continue
        p = {q["id"]: q for q in json.loads((root / "results" / ref[0] / "summary.json").read_text())["predictions"]}[ref[1]]
        ax.plot([100 * p["lo"], 100 * p["hi"]], [y, y], color=blue, lw=2, solid_capstyle="round"); ax.plot(100 * p["est"], y, "o", ms=8, color=blue, mec="white", mew=1.5)
        ax.text(100 * p["lo"] - 2, y, f"{100 * p['est']:+.1f}", va="center", ha="right", color=ink, fontsize=9.5)
        ax.text(-.02, y, f"{lab}  ({ref[0]})", transform=ax.get_yaxis_transform(), ha="right", va="center", color=sub, fontsize=9.5)
    ax.axvline(0, color=ink, lw=1); ax.set_ylim(len(ROWS) - .4, -.7); ax.set_xlim(-85, 35); ax.set_yticks([])
    ax.grid(axis="x", color="#e6e6e6", lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0, colors=sub, labelsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("EIG minus evenly spread trials: detection rate of the shared error, percentage points\nLeft of zero, EIG misses it more often. Bars: family-adjusted bootstrap intervals over worlds.", color=sub, fontsize=9)
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
