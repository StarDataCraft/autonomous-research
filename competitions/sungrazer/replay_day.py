"""Rebuild the exact December input snapshot, omitting later additions."""

import hashlib, json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fetch import NASA, get
from urllib.error import HTTPError
from time import sleep


def replay(root):
    hashes = json.loads(Path(__file__).with_name("sweep.json").read_text())["inputs"]

    def download(item):
        name, expected = item
        date, clock, cam, _ = name.split("_")
        if cam not in ["c2", "c3"] or Path(name).name != name:
            raise ValueError(name)
        path = root / cam / name
        for attempt in range(4):
            try:
                get(f"{NASA}{date[:4]}/{cam}/{date}/{name}", path)
                break
            except HTTPError as e:
                if e.code != 503 or attempt == 3:
                    raise
                sleep(2**attempt)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Image changed: {name}")

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(download, hashes.items()))
    if {p.name for p in root.glob("c?/*1024.jpg")} != set(hashes):
        raise ValueError("Use a clean directory to avoid extra observations")


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
