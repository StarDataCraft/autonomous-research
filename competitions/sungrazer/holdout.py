"""Test the next six catalog IDs 1517–1522 with at least 16 C3 times."""

from historical import trial
from fetch import get, NRL
from audit import reference
from pathlib import Path
import json, sys


def run(root):
    for num in range(1517, 1523):
        ref = root / str(num)
        get(f"{NRL}comet_txts/soho{num}_xy.txt", ref)
        n = len(reference(ref, "C3"))
        if n < 16:
            print(json.dumps(dict(target=num, excluded_count=n)), flush=True)
            continue
        for version in [False, True]:
            result = trial(root, num, version)
            print(json.dumps(dict(**result, refine=version)), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
