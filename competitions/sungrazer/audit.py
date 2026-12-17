"""Score frozen C2 windows and cross-identify a companion in the C3 replay."""

from pathlib import Path
import sys
import json
import numpy as np
from scan import scan


def reference(path, cam):
    positions = {}
    for line in path.read_text().splitlines():
        if f" {cam} " in line:
            date, clock, _, x, y = line.split()[:5]
            positions[date + "T" + clock[:5]] = [float(x), 1024 - float(y)]
    return positions


def compare(record, truth):
    idx = [i for i, t in enumerate(record["times"]) if t[:16] in truth]
    coords = np.array([truth[record["times"][i][:16]] for i in idx])
    if not idx:
        raise ValueError("No shared observation times")
    distances = np.linalg.norm(np.array(record["tracks"])[:, idx] - coords, axis=2)
    med = np.median(distances, axis=1)
    return dict(
        compared=len(idx),
        rank=next((i + 1 for i, v in enumerate(med) if v <= 5), None),
        median_px=med.round(3).tolist(),
        top_errors_px=distances[0].round(3).tolist(),
    )


def audit(root, raw=None):
    output = {}
    for key in ["1559", "1562", "1563", "1565", "recent"]:
        result = (
            scan(root / key, root / "prior", 9)
            if raw is None
            else json.loads((raw / f"{key}.json").read_text())
        )
        if key == "recent":
            truth = {
                "2026-12-16T" + h: xy
                for h, xy in zip(
                    ["01:26", "01:36", "01:48"], [[78, 949], [80, 939], [82, 929]]
                )
            }
        else:
            truth = reference(root / "prior" / key, "C2")
        output[key] = dict(
            **compare(result, truth),
            inputs=result["inputs"],
            top_xy=result["tracks"][0],
            scores=result["scores"],
            null=result["null"],
        )
    case = next(
        r
        for r in map(json.loads, open("results_v2.jsonl"))
        if r["source"] == "soho1510.zip"
    )
    case["tracks"] = [case["top_xy"]]
    output["1509"] = compare(case, reference(root / "prior" / "1509", "C3"))
    return output


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
