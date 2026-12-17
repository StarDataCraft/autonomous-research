"""Check whether the supported peaks move with the extrapolated track."""

from deep_stack import *
from persistence import measure


def audit(root, earlier):
    paths = sorted((root / "c3").glob("*.jpg"))[-24:]
    t = np.array([(time(p) - time(paths[0])).total_seconds() / 3600 for p in paths])
    raw = np.stack([contrast(m) for m in read(paths[12:])])
    drift = json.loads(Path("field_audit.json").read_text())["stellar"]["velocity"]
    clean = subtract(raw, t[12:], drift)
    out = []
    for r in earlier:
        v = np.array(r["velocity"])
        pred = r["xy"] + np.outer(t[12:] - t[:12].mean(), v)
        positions = []
        good = []
        for m, p in zip(raw, pred):
            d, z = measure(m, p)
            positions.append(p + d)
            good.append(z >= 2.5 and np.linalg.norm(d) <= 2.5)
        if sum(good[:4]) < 3 or sum(good[4:]) < 6:
            continue
        actual = np.polyfit(t[12:][good], np.array(positions)[good], 1)[0]
        scores = []
        for dx in range(-20, 21, 5):
            for dy in range(-20, 21, 5):
                q = pred + [dx, dy]
                if np.min(q) < 5 or np.max(q) > 1018:
                    continue
                scores.append(
                    (
                        (dx, dy),
                        float(
                            np.mean(
                                [
                                    np.clip(measure(m, p)[1], 0, 5)
                                    for m, p in zip(clean, q)
                                ]
                            )
                        ),
                    )
                )
        target = dict(scores)[0, 0]
        out.append(
            dict(
                hits=int(sum(good)),
                speed_error=round(float(np.linalg.norm(actual - v)), 2),
                residual_rank=1 + sum(s > target for _, s in scores),
                paths=len(scores),
            )
        )
    return out


if __name__ == "__main__":
    print(
        json.dumps(audit(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())))
    )
