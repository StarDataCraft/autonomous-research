"""Download public NRL reference files and NASA LASCO benchmark windows."""

from pathlib import Path
from urllib.request import urlopen
import sys
from season import IDS

NRL = "https://sungrazer.nrl.navy.mil/sites/sungrazer/files/"
NASA = "https://soho.nascom.nasa.gov/data/REPROCESSING/Completed/"


def get(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=30) as r:
        data = r.read()
    if data.lstrip().lower().startswith(b"<"):
        raise ValueError(url)
    path.write_bytes(data)


def window(root, folder, stamps):
    for stamp in stamps:
        name = stamp + "_c2_1024.jpg"
        get(f"{NASA}{stamp[:4]}/c2/{stamp[:8]}/{name}", root / folder / name)


def fetch(root):
    for n in IDS + [1509, 1559, 1562, 1563, 1565]:
        get(f"{NRL}comet_txts/soho{n}_xy.txt", root / "prior" / str(n))
    for n in [1559, 1562, 1563, 1565]:
        rows = (root / "prior" / str(n)).read_text().splitlines()
        window(
            root,
            str(n),
            [
                r.split()[0].replace("-", "") + "_" + r.split()[1][:5].replace(":", "")
                for r in rows
                if " C2 " in r
            ],
        )
    window(
        root,
        "recent",
        [
            "20261216_" + s
            for s in "0126 0136 0148 0200 0212 0224 0248 0300 0312 0324 0336 0348".split()
        ],
    )
    for n in [1561, 1312, 1469, 1510, 732, 1264]:
        get(f"{NRL}images/sets/soho{n}.zip", root / f"soho{n}.zip")


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))
