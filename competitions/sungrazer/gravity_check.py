from physics_replay import reference, Path, np, json, sys, datetime
from orbit_gate import chord, read, time
from point import contrast
from persistence import measure


def replay(cat, short):
    pos = []
    negative = []
    for source, root in [("annulus_results.json", cat), ("fine_results.json", short)]:
        for k, r in json.loads(Path(source).read_text()).items():
            ref = reference(root / k, "C3")
            stamps = r["stamps"][:8]
            xy = np.array([ref[s] for s in stamps])
            t = np.array(
                [
                    (
                        datetime.fromisoformat(s) - datetime.fromisoformat(stamps[0])
                    ).total_seconds()
                    / 3600
                    for s in stamps
                ]
            )
            pos.append(chord(t, xy, [512, 512]))
            broken = xy.copy()
            broken[2:6] = xy[2:6][::-1]
            negative.append(chord(t, broken, [512, 512]))
    return dict(
        total=len(pos),
        flagged=sum(x > 0 for x in pos),
        broken_flagged=sum(x > 0 for x in negative),
    )


def current(root, rows):
    out = []
    for item in rows:
        files = [root / "c3" / n for n in item["inputs"]]
        t = np.array([(time(f) - time(files[0])).total_seconds() / 3600 for f in files])
        r = item["track"]
        measured = []
        for f, p in zip(files, np.array(r["xy"] + r["future"]), strict=True):
            d, z = measure(contrast(read([f])[0]), p)
            measured.append(p + d)
        out.append(chord(t, measured, [512, 512]))
    return out


if __name__ == "__main__":
    cat, short, root, items = map(Path, sys.argv[1:])
    print(
        json.dumps(
            dict(
                replay=replay(cat, short),
                excess=current(root, json.loads(items.read_text())),
            )
        )
    )
