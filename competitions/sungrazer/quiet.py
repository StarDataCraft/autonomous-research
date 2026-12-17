"""Download non-overlapping C3 controls selected using NRL confirmation dates."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re, sys, time
from urllib.request import urlopen
from fetch import NASA, get

DAYS = [1, 2, 3, 4, 9, 13, 14, 15, 16, 17]
EXTRA = [20100300 + d for d in (1, 2, 3, 4, 5, 6, 19, 20, 21, 22)]


def fetch(root, day):
    date = str(day) if day > 100 else f"201002{day:02}"
    base = f"{NASA}2010/c3/{date}/"
    names = sorted(
        set(
            re.findall(
                date + r"_\d{4}_c3_1024.jpg", urlopen(base, timeout=30).read().decode()
            )
        )
    )[:18]

    def load(name):
        for i in range(4):
            try:
                get(base + name, root / date / name)
                return
            except OSError:
                if i == 3:
                    raise
                time.sleep(i + 1)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(load, names))
    print(date, len(names), flush=True)


if __name__ == "__main__":
    for d in DAYS + EXTRA:
        try:
            fetch(Path(sys.argv[1]), d)
        except OSError as e:
            print(d, e, flush=True)
