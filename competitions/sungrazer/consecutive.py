"""Use consecutive archive frames. Grade only at exact reference timestamps."""
import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit import reference
from catalog_holdout import predict
from fetch import get, NRL
from rapid import names, cache
from forward import time


def run(key, dest):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        cat = root/key
        get(f'{NRL}comet_txts/soho{key}_xy.txt',cat)
        stamps = sorted({line.split()[0]+'T'+line.split()[1][:5]
                         for line in cat.read_text().splitlines() if ' C3 ' in line})
        if len(stamps)<6:
            return dict(id=key,status='short')
        first = datetime.fromisoformat(stamps[0])
        day = first.strftime('%Y%m%d')
        files = [n for n in names(day,'c3') if time(Path(n)) >= first]
        if len(files)<12:
            files += names((first+timedelta(days=1)).strftime('%Y%m%d'),'c3')
        files = files[:12]
        ts = [time(Path(n)) for n in files]
        if len(ts)<12 or any((b-a).total_seconds()>3600 for a,b in zip(ts,ts[1:])):
            return dict(id=key,status='gap')
        paths = cache(root,files)
        flags = predict(paths)
        saved = dict(inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                     flags=flags)
        (dest/(key+'.json')).write_text(json.dumps(saved))
        ref = reference(cat,'C3')
        shared = {i:ref[t.isoformat()[:16]] for i,t in enumerate(ts) if t.isoformat()[:16] in ref}
        early = [i for i in shared if i<8]
        late = [i for i in shared if i>=8]
        grade = len(early)>=4 and len(late)>=2
        for flag in flags:
            xy = np.array(flag.pop('xy'))
            medians = [np.median([np.linalg.norm(xy[i]-shared[i]) for i in group])
                       for group in (early,late) if group]
            flag['match'] = bool(max(medians)<=5) if grade else None
        return dict(id=key,status='ok' if grade else 'sparse',shared=[len(early),len(late)],flags=flags)


if __name__ == '__main__':
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True)
    for key in sys.argv[2:]:
        try:
            item = run(key,dest)
        except Exception as exc:
            item = dict(id=key,status=type(exc).__name__,code=getattr(exc,'code',None))
        print(json.dumps(item), flush=True)
