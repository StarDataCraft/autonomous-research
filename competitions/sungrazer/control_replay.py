"""Count flags in archived background windows without assuming they are empty."""
from pathlib import Path
import sys
import json
from forward import time
from catalog_holdout import predict


def controls(root):
    for day in sorted(root.iterdir()):
        paths = sorted(day.glob('*_c3_1024.jpg'))
        for start in range(len(paths)-11):
            window = paths[start:start+12]
            if all(0 < (time(b)-time(a)).total_seconds() <= 3600
                   for a,b in zip(window,window[1:])):
                yield window
                break


if __name__ == '__main__':
    for paths in list(controls(Path(sys.argv[1])))[:10]:
        flags = predict(paths)
        for flag in flags:
            del flag['xy']
        print(json.dumps(dict(files=[p.name for p in paths], flags=flags)),flush=True)
