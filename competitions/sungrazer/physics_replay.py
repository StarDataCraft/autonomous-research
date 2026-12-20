"""Validate conservative motion flags on catalog positions, not fitted lines."""

from orbit_gate import flags, np, Path, json, sys
from audit import reference
from datetime import datetime


def replay(catalog, short):
    result = {}
    for name, root in [("annulus_results.json", catalog), ("fine_results.json", short)]:
        for k, row in json.loads(Path(name).read_text()).items():
            ref = reference(root / k, "C3")
            times = row["stamps"][:8]
            a = datetime.fromisoformat(times[0])
            t = np.array(
                [(datetime.fromisoformat(s) - a).total_seconds() / 3600 for s in times]
            )
            pos = np.array([ref[s] for s in times])
            result[k] = flags(t, pos, np.array([512, 512]), np.array([2.778, 0]))
    return result


if __name__ == "__main__":
    print(json.dumps(replay(*map(Path, sys.argv[1:])), indent=2))
