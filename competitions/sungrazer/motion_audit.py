"""Screen shortlists, exporting only aggregate counts and anonymous diagnostics."""

from orbit_gate import flags, Path, sys, json, np, time, read, verify_maps, controls
from bridge import center
from starfield import estimate
from collections import Counter


def analyze(root):
    paths = sorted((root / "c3").glob("*.jpg"))
    origin = center(paths, "c3")
    drift = estimate(paths)["velocity"]
    counts = Counter()
    for f in sorted(root.glob("*.jpg.json")):
        d = json.loads(f.read_text())
        if not d["verified"]:
            continue
        ts = [time(Path(p)) for p in d["inputs"][:5]]
        t = np.array([(a - ts[0]).total_seconds() / 3600 for a in ts])
        frames = read([root / "c3" / n for n in d["inputs"]])
        maps = verify_maps(frames[5:], np.median(frames[:5], axis=0).astype("f"))
        for r in d["verified"]:
            flag = flags(t, np.asarray(r["xy"]), origin, drift)
            veto = flag["fast"] or flag["co_moving"]
            counts["all"] += 1
            counts["fast"] += flag["fast"]
            counts["stellar"] += flag["co_moving"]
            counts["demoted"] += veto
            if sum(r["support"]) == 3:
                counts["supported"] += 1
                counts["supported_demoted"] += veto
                c = controls(maps, np.array(r["future"]))
                if c and c["review"]:
                    counts["review"] += 1
                    counts["review_demoted"] += veto
    return dict(counts)


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1]))))
