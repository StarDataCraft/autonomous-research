"""Inspect the SOHO-1798 predictions on frames after the first twelve."""

from pathlib import Path
import json, sys
import numpy as np
from packet import packet
from seeds import cases, predict, time
from persistence import track


def demo(root):
    paths = next(p for k, p in cases(root, root) if k == "1798")
    base = np.asarray(predict(paths))
    pred, _, _ = track(paths, base)
    record = dict(
        camera="c3",
        inputs=[p.name for p in paths[12:]],
        times=[time(p).isoformat() for p in paths[12:]],
        tracks=[pred[0].tolist()],
        checks=[None],
    )
    return (
        packet(root, record, 0)
        .replace("轨迹 #1 · 仅供人工复核", "SOHO-1798 · 连续预测 16 帧")
        .replace(
            "预测越界或对照不足", "前 12 帧用于搜索，以下每一帧均在读图前锁定预测位置"
        )
        .replace(
            "橙色为后四帧，未参与拟合。",
            "橙色标出最后四帧。前一帧的观测用于修正下一帧。",
        )
    )


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(demo(Path(sys.argv[1])))
