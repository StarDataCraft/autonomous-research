"""Freeze proposals before reading reference coordinates. One C3 window per ID."""
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime
import numpy as np
from audit import reference
from fetch import NRL, get
from rapid import cache
from sentinel import screen, candidates, classify


def predict(paths):
    flags = []

    def record(method, files, xy):
        flags.append(dict(method=method, label=classify(files, xy), xy=xy.tolist()))

    screen(paths, [], record)
    for xy in candidates(paths):
        record('longer', paths, xy)
    return flags


def replay(key, dest):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        cat = root / key
        get(f'{NRL}comet_txts/soho{key}_xy.txt', cat)
        stamps = sorted({line.split()[0]+'T'+line.split()[1][:5]
                         for line in cat.read_text().splitlines() if ' C3 ' in line})
        dates = list(map(datetime.fromisoformat, stamps))
        for i in range(len(dates)-11):
            if max((b-a).total_seconds() for a,b in zip(dates[i:i+11],dates[i+1:i+12])) <= 3600:
                break
        else:
            return dict(id=key,status='no_window')
        paths = cache(root,[s.strftime('%Y%m%d_%H%M_c3_1024.jpg') for s in dates[i:i+12]])
        flags = predict(paths)
        saved = dict(inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                     flags=flags)
        (dest/(key+'.json')).write_text(json.dumps(saved))
        ref = reference(cat,'C3')
        truth = np.array([ref[k] for k in stamps[i:i+12]])
        for flag in flags:
            err = np.linalg.norm(np.array(flag.pop('xy'))-truth,axis=1)
            flag['match'] = bool(max(np.median(err[:8]),np.median(err[8:])) <= 5)
        return dict(id=key,status='ok',start=stamps[i],flags=flags)


if __name__ == '__main__':
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True)
    for key in sys.argv[2:]:
        try:
            result = replay(key,dest)
        except Exception as exc:
            result = dict(id=key,status=type(exc).__name__)
        print(json.dumps(result), flush=True)
