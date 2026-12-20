"""Grade only after prediction. No coordinates passed to either search."""

from annulus import Path, json, sys, NEW, np
from audit import reference


def rank_of(tracks, truth):
    return next(
        (
            i + 1
            for i, x in enumerate(tracks)
            if np.median(np.linalg.norm(np.asarray(x) - truth, axis=1)) <= 5
        ),
        None,
    )


def score(file, early):
    data = json.loads(file.read_text())
    ref = reference(file.with_suffix(""), "C3")
    truth = np.array([ref[s] for s in data["stamps"]])
    radial = np.linalg.norm(truth - 512, axis=1)
    result = dict(
        new=int(file.stem) in NEW,
        radii=radial.round(2).tolist(),
        hours=(np.datetime64(data["stamps"][-1]) - np.datetime64(data["stamps"][0]))
        / np.timedelta64(1, "h"),
        stamps=data["stamps"],
        hashes=data["hashes"],
    )
    if not result["new"]:
        prior = json.loads(Path("dim_results.json").read_text())["holdout"][file.stem]
        assert prior["hashes"] == data["hashes"]
    for key in ["old", "dual"]:
        result[key] = rank_of(data[key], truth)
        if not result["new"] and key == "old":
            assert result[key] == prior["rank"]
    if early.exists():
        pred = json.loads(early.read_text())
        result["minutes"] = pred["lead_minutes"]
        for key in ["old", "dual"]:
            block = pred[key]
            rank = rank_of(block["tracks"], truth[:8])
            hits = 0
            if rank is not None:
                errors = np.linalg.norm(block["forecast"][rank - 1] - truth[8:], axis=1)
                hits = int((errors <= 5).sum())
            result[key + "_early"] = [rank, hits]
    return result


if __name__ == "__main__":
    root, early = map(Path, sys.argv[1:])
    results = {p.stem: score(p, early / p.name) for p in sorted(root.glob("*.json"))}
    for k, r in results.items():
        print(k, r["old"], r["dual"], r.get("dual_early"), r.get("minutes"))
    Path("annulus_results.json").write_text(json.dumps(results, indent=2) + "\n")
