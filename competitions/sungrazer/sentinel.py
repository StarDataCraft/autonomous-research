"""Rolling LASCO C3 screen. Only aggregate counters leave the process."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
import json
import sys
import time as clock

import numpy as np
from rapid import names, cache
from five import preview, extend
from forward import read, controls, verify_maps, time


def latest(now):
    try:
        files = names(now.strftime('%Y%m%d'), 'c3')
    except HTTPError as exc:
        if exc.code != 404:
            raise
        files = []
    if len(files) < 14:
        files = names((now - timedelta(days=1)).strftime('%Y%m%d'), 'c3') + files
    return files[-14:]


def screen(paths):
    t = np.array([(time(p) - time(paths[0])).total_seconds()/3600 for p in paths])
    if np.any(np.diff(t) <= 0) or np.any(np.diff(t) > 1):
        return None
    rows = [r for r in extend(paths[:8], preview(paths[:5])) if all(r['support'])]
    if not rows:
        return 0
    frames = read(paths)
    bg = np.median(frames[:5], axis=0).astype('f')
    first = verify_maps(frames[5:8], bg)
    last = verify_maps(frames[8:], bg) if len(paths) == 12 else None
    count = 0
    for row in rows:
        c = controls(first, np.asarray(row['future']))
        if not c or not c['review']:
            continue
        if last is not None:
            v, p = np.polyfit(t[:5], row['xy'], 1)
            c = controls(last, p + np.outer(t[8:], v))
            if not c or not c['review']:
                continue
        count += 1
    return count


def poll():
    now = datetime.now(timezone.utc)
    files = latest(now)
    if len(files) < 8:
        return {'status': 'insufficient'}
    age = (now - time(Path(files[-1])).replace(tzinfo=timezone.utc)).total_seconds()/60
    if not 0 <= age <= 180:
        return {'status': 'stale', 'age_min': int(age)}
    result = {'status': 'ok', 'age_min': int(age)}
    with TemporaryDirectory() as root:
        paths = cache(Path(root), files)
        for n in (8, 12):
            values = [screen(paths[end-n:end]) for end in range(len(paths), max(n-1,len(paths)-3), -1)]
            result[str(n)] = dict(windows=sum(v is not None for v in values),
                                  flags=sum(v or 0 for v in values))
            if not values or None in values:
                result['status'] = 'partial'
    return result


def main(loop):
    while True:
        try:
            result = poll()
        except Exception as exc:
            result = {'status': 'error', 'type': type(exc).__name__}
        result['utc'] = datetime.now(timezone.utc).isoformat()
        print(json.dumps(result), flush=True)
        if not loop:
            return int(result['status'] != 'ok')
        clock.sleep(1800)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:] == ['--loop']))
