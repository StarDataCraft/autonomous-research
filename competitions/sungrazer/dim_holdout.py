"""New IDs. Save predictions before reading label coordinates."""

from blind import IDS, get, NRL, Path, load, sys, ThreadPoolExecutor, hashlib, json
from dim import search


def one(n):
    cat = root / str(n)
    dest = cat.with_suffix(".json")
    if dest.exists():
        return
    try:
        get(f"{NRL}comet_txts/soho{n}_xy.txt", cat)
        stamps = sorted(
            {
                line.split()[0] + "T" + line.split()[1][:5]
                for line in cat.read_text().splitlines()
                if " C3 " in line
            }
        )[:12]
        if len(stamps) < 12:
            print(n, "short", len(stamps), flush=True)
            return
        with ThreadPoolExecutor(3) as pool:
            paths = list(pool.map(load, stamps))
        tracks = [xy.round(4).tolist() for _, xy in search(paths)[:10]]
        dest.write_text(
            json.dumps(
                dict(
                    stamps=stamps,
                    tracks=tracks,
                    hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
                )
            )
        )
        print(n, "saved", flush=True)
    except OSError as exc:
        print(n, exc, flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as workers:
        list(workers.map(one, IDS))
