"""Private C3 watchlist generated from 18 consecutive exposures."""

from pathlib import Path
import sys, json
import numpy as np
from seeds import predict, time
from persistence import report, track
from packet import packet


def scan(root, dest):
    dest.mkdir(exist_ok=True, parents=True)
    paths = sorted((root / "c3").glob("*_c3_1024.jpg"))
    for end in range(len(paths), 17, -9):
        batch = paths[end - 18 : end]
        if (
            max((time(b) - time(a)).total_seconds() for a, b in zip(batch, batch[1:]))
            > 3600
        ):
            continue
        base = np.array(predict(batch))
        if not len(base):
            continue
        r = report(batch, base)
        prefix = batch[-1].stem
        if r["accepted"]:
            pred, _, _ = track(batch, base)
            for rank in r["accepted"]:
                k = rank - 1
                record = dict(
                    camera="c3",
                    inputs=[p.name for p in batch],
                    times=[time(p).isoformat() for p in batch],
                    tracks=[np.vstack((base[k, :12], pred[k])).tolist()],
                    checks=[None],
                )
                html = (
                    packet(root, record, 0)
                    .replace("轨迹 #1", f"轨迹 #{rank}")
                    .replace("预测越界或对照不足", "通过六帧复核，仍需查重")
                    .replace(
                        "橙色为后四帧，未参与拟合。",
                        "最后六帧为逐帧预测，橙色为其中最后四帧。",
                    )
                )
                (dest / f"{prefix}-{rank}.html").write_text(html)
        print(json.dumps(dict(end=prefix, **r)), flush=True)


if __name__ == "__main__":
    scan(Path(sys.argv[1]), Path(sys.argv[2]))
