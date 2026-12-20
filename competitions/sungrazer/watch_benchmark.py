"""Paired wall-clock replay with local bytes. No network delay included."""

from fast_watch import Path, clock, follow, read, contrast, json
import sys
from five import preview


def bench(root, batch):
    items = json.loads(batch.read_text())
    last = items[0]["inputs"][-1]
    paths = sorted((root / "c3").glob("*.jpg"))
    k = next(i for i, p in enumerate(paths) if p.name > last)
    out = []
    for i in range(3):
        start = clock.perf_counter()
        if i % 2 == 0:
            preview(paths[k - 4 : k + 1])
        mid = clock.perf_counter()
        frame = paths[k]
        hits = follow(items, frame, contrast(read([frame])[0]))
        end = clock.perf_counter()
        if i % 2:
            preview(paths[k - 4 : k + 1])
        delay = (mid - start) if i % 2 == 0 else clock.perf_counter() - end
        out.append(
            dict(follow_s=round(end - mid, 4), preview_s=round(delay, 4), hits=hits)
        )
    return out


if __name__ == "__main__":
    print(json.dumps(bench(*map(Path, sys.argv[1:])), indent=2))
