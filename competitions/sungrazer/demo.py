"""Produce a local review sheet for a confirmed historical comet."""

from pathlib import Path
from historical import trial
from point import track
from packet import packet
from datetime import datetime
import sys


def demo(root, output):
    result = trial(root, 1518, True)
    dates = [datetime.fromisoformat(t) for t in result["times"]]
    paths = [root / "c3" / t.strftime("%Y%m%d_%H%M_c3_1024.jpg") for t in dates]
    ranked = track(paths, "c3", True)
    record = dict(
        camera="c3",
        times=result["times"],
        inputs=[p.name for p in paths],
        tracks=[xy.tolist() for _, xy, _ in ranked],
        checks=[c for _, _, c in ranked],
    )
    html = packet(root, record, 0).replace(
        "轨迹 #1 · 仅供人工复核", "SOHO-1518 · 历史回放"
    )
    output.write_text(html)


if __name__ == "__main__":
    demo(Path(sys.argv[1]), Path(sys.argv[2]))
