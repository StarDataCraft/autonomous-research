"""Incremental LASCO cache and private review."""

from collect import NASA, Path, urlopen, re, ThreadPoolExecutor, Image
from fetch import get
from forward import predict, time
import sys, json, hashlib
from datetime import timedelta, date


def names(day, c):
    base = f"{NASA}{day[:4]}/{c}/{day}/"
    with urlopen(base, timeout=25) as f:
        return sorted(
            set(re.findall(day + r"_\d{4}_" + c + "_1024.jpg", f.read().decode()))
        )


def cache(root, files):
    def one(n):
        day, _, cam, _ = n.split("_")
        path = root / cam / n
        for i in range(3):
            try:
                get(f"{NASA}{day[:4]}/{cam}/{day}/{n}", path)
                with Image.open(path) as im:
                    im.load()
                    if im.size != (1024, 1024):
                        raise ValueError(n)
                return path
            except OSError:
                if i == 2:
                    raise

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(one, files))


def windows(old, new):
    # Newest first; bridge the previous UTC day and limit gaps between searches.
    history = old[-11:] + new
    return [history[end - 12 : end] for end in range(len(history), 11, -4)]


def screen(root, files, cam):
    if len(files) != 12:
        raise ValueError("12 observations required")
    dest = root / (Path(files[-1]).stem + ".json")
    if dest.exists():
        record = json.loads(dest.read_text())
        if list(record["inputs"]) == files and all(
            (root / cam / n).exists()
            and hashlib.sha256((root / cam / n).read_bytes()).hexdigest()
            == record["inputs"][n]
            for n in files
        ):
            return "cached", record
    paths = cache(root, files)
    record = predict(paths, cam)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(dest)
    return "searched", record


def segments(files):
    groups = []
    for f in files:
        if not groups or time(Path(f)) - time(Path(groups[-1][-1])) > timedelta(
            hours=1
        ):
            groups.append([])
        groups[-1].append(f)
    return groups


def refresh(root, day, cam):
    new = names(day.strftime("%Y%m%d"), cam)
    if not new:
        raise OSError("empty index")
    try:
        old = names((day - timedelta(days=1)).strftime("%Y%m%d"), cam)
    except OSError:
        if len(new) < 12:
            raise
        old = []
    batches = []
    for group in reversed(segments(old[-11:] + new)):
        current = [f for f in group if f in new]
        if not current:
            continue
        if len(group) < 12:
            cache(root, current)
            print(cam, "waiting", len(group), "of 12")
            continue
        batches.extend(windows([f for f in group if f not in new], current))
    for files in batches:
        try:
            state, d = screen(root, files, cam)
            print(
                cam,
                files[-1],
                state,
                sum(bool(c and c["review"]) for c in d["checks"]),
                flush=True,
            )
        except (OSError, ValueError) as exc:
            print(cam, files[-1], exc, flush=True)


if __name__ == "__main__":
    from datetime import datetime, timezone

    root = Path(sys.argv[1])
    day = (
        date.fromisoformat(sys.argv[2])
        if len(sys.argv) > 2
        else datetime.now(timezone.utc).date()
    )
    for cam in ["c3", "c2"]:
        try:
            refresh(root, day, cam)
        except OSError as e:
            print(cam, "unavailable", e)
