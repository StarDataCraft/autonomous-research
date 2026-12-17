"""Prospective rule replay for the five April windows flagged in BANK.md."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import re, sys
from urllib.request import urlopen
from fetch import NASA
from stream import save
from summary_bank import load


class Exposure(BytesIO):
    def __init__(self, url):
        with urlopen(url, timeout=30) as response:
            super().__init__(response.read())
        self.name = url.split("/")[-1]

    def read_bytes(self):
        return self.getvalue()


if __name__ == "__main__":
    controls, output = map(Path, sys.argv[1:])
    for day in ["20100401", "20100412", "20100413", "20100414", "20100415"]:
        dest = output / (day + ".json")
        if dest.exists():
            continue
        base = f"{NASA}2010/c3/{day}/"
        with urlopen(base, timeout=30) as response:
            names = sorted(
                set(re.findall(day + r"_\d{4}_c3_1024.jpg", response.read().decode()))
            )
        assert names[:18] == list(load("inner")[day]["hashes"]) and len(names) >= 22
        with ThreadPoolExecutor(3) as pool:
            extra = list(pool.map(Exposure, [base + n for n in names[18:22]]))
        save([controls / day / n for n in names[:18]] + extra, dest)
