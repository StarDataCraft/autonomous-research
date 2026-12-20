"""Continue the same frozen C3 trajectory within the original six hour limit."""

from auto_follow import *
from residual_follow import check
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw
from point import read
from triage import reports, duplicates


def extend(state, dest, feed):
    cam = "c3"
    origin = datetime(2026, 12, 17, 9, 30)
    times = np.array([(time(Path(n)) - origin).total_seconds() / 3600 for n in state])
    v, p = np.polyfit(times, [r["xy"] for r in state.values()], 1)
    base = NASA + "2026/c3/20261217/"
    with urlopen(base, timeout=20) as r:
        names = sorted(
            set(re.findall(r"20261217_\d{4}_c3_1024.jpg", r.read().decode()))
        )
    names = [n for n in names if origin < time(Path(n)) <= origin + timedelta(hours=6)]
    with ThreadPoolExecutor(4) as pool:
        frames = list(pool.map(Exposure, [base + n for n in names]))
    coords = [p + v * ((time(f) - origin).total_seconds() / 3600) for f in frames]
    hits = evidence(frames, coords)
    sheet = Image.new("RGB", (640, 128 * ((len(frames) + 4) // 5)))
    rows = {}
    for i, (f, xy, hit) in enumerate(zip(frames, coords, hits)):
        x, y = np.rint(xy).astype(int)
        m = read([f])[0][y - 20 : y + 21, x - 20 : x + 21].astype(float)
        tile = (
            Image.fromarray(
                np.clip(110 + 6 * (m - np.median(m)), 0, 255).astype("uint8")
            )
            .resize((123, 123))
            .convert("RGB")
        )
        draw = ImageDraw.Draw(tile)
        draw.text((2, 2), f.name[9:13], fill="orange")
        sheet.paste(tile, ((i % 5) * 128, (i // 5) * 128))
        rows[f.name] = dict(
            xy=xy.tolist(), hit=hit, sha256=hashlib.sha256(f.read_bytes()).hexdigest()
        )
    sheet.save(dest / "follow.png")
    (dest / "positions.json").write_text(json.dumps(rows))
    later = {k: r for k, r in rows.items() if k not in state}
    matches = duplicates(
        dict(camera=cam, times=[time(f).isoformat() for f in frames]),
        coords,
        reports(feed),
    )
    print(
        len(rows),
        sum(hits),
        len(later),
        sum(r["hit"] for r in later.values()),
        matches,
        flush=True,
    )
    if later:
        print(check(later))


if __name__ == "__main__":
    root = Path(sys.argv[2])
    root.mkdir(exist_ok=True)
    extend(
        json.loads(Path(sys.argv[1]).read_text())["c3"],
        root,
        Path(sys.argv[3]).read_text(),
    )
