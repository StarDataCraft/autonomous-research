"""First six eligible new C3 catalog entries, comparing fixed algorithms."""

from historical import trial, reference, get, NRL
from pathlib import Path
import sys, json
from urllib.error import HTTPError


def run(root):
    used = 0
    for num in Path(__file__).with_name("external_ids.txt").read_text().split():
        try:
            get(f"{NRL}comet_txts/soho{num}_xy.txt", root / num)
        except HTTPError as e:
            if e.code != 404:
                raise
            print(json.dumps(dict(id=num, excluded="missing catalog")), flush=True)
            continue
        n = len(reference(root / num, "C3"))
        if n < 16:
            print(json.dumps(dict(id=num, excluded="under 16", frames=n)), flush=True)
            continue
        for method in [True, "faint"]:
            r = trial(root, int(num), method)
            print(
                json.dumps(dict(method="curve" if method == True else method, **r)),
                flush=True,
            )
        used += 1
        if used == 6:
            break


if __name__ == "__main__":
    run(Path(sys.argv[1]))
