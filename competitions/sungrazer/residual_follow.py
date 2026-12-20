from auto_follow import *
from deep_stack import subtract, contrast, read
from concurrent.futures import ThreadPoolExecutor


def check(records):
    def get(name):
        f = Exposure(f"{NASA}{name[:4]}/c3/{name[:8]}/{name}")
        if hashlib.sha256(f.read_bytes()).hexdigest() != records[name]["sha256"]:
            raise ValueError(name)
        return f

    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(get, sorted(records)))
    xy = np.array([records[p.name]["xy"] for p in paths])
    t = np.array([(time(f) - time(paths[0])).total_seconds() / 3600 for f in paths])
    maps = np.stack([contrast(x) for x in read(paths)])
    result = {}
    for label, z in [("raw", maps), ("clean", subtract(maps, t, [2.778, 0]))]:
        scores = []
        for dx in range(-20, 21, 5):
            for dy in range(-20, 21, 5):
                x, y = np.rint(xy + [dx, dy]).astype(int).T
                peaks = [
                    m[j - 1 : j + 2, i - 1 : i + 2].max() for m, i, j in zip(z, x, y)
                ]
                scores.append(float(np.mean(np.clip(peaks, 0, 5))))
        result[label] = dict(
            rank=1 + sum(s > scores[40] for s in scores), mean=scores[40]
        )
    return result


if __name__ == "__main__":
    print(json.dumps(check(json.loads(Path(sys.argv[1]).read_text())["c3"])))
