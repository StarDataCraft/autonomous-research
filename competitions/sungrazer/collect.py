"""Cache published 1024-pixel SOHO images by UT date, without reporting."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import argparse, re
from datetime import datetime
from fetch import NASA
from PIL import Image
import io


def collect(root, day, cam):
    base = f"{NASA}{day[:4]}/{cam}/{day}/"
    with urlopen(base, timeout=30) as r:
        names = sorted(
            set(re.findall(day + r"_\d{4}_" + cam + "_1024.jpg", r.read().decode()))
        )
    folder = root / cam
    folder.mkdir(parents=True, exist_ok=True)

    def download(name):
        path = folder / name
        if path.exists():
            return True
        try:
            with urlopen(base + name, timeout=25) as r:
                data = r.read()
            with Image.open(io.BytesIO(data)) as im:
                if im.size != (1024, 1024):
                    return False
                im.load()
            path.write_bytes(data)
            return True
        except OSError as e:
            print(name, str(e), flush=True)
            return False

    with ThreadPoolExecutor(3) as pool:
        print(day, cam, sum(pool.map(download, names)), len(names), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "days",
        nargs="+",
        type=lambda s: datetime.strptime(s, "%Y%m%d").strftime("%Y%m%d"),
    )
    args = parser.parse_args()
    for day in args.days:
        for cam in ["c2", "c3"]:
            collect(args.root, day, cam)
