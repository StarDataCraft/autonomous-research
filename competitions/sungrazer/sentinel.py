"""Rolling LASCO C3 screen. Only aggregate counters leave the process."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
import json
import sys
import time as clock

import numpy as np
from continuity import recover
from longer import candidates
from stellar import classify
from readiness import readiness
from collections import Counter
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


def screen(paths, secondary=None, on_track=None):
    t = np.array([(time(p) - time(paths[0])).total_seconds()/3600 for p in paths])
    if np.any(np.diff(t) <= 0) or np.any(np.diff(t) > 1):
        return None
    rows = [r for r in extend(paths[:8], preview(paths[:5])) if sum(r['support']) >= (2 if len(paths)==12 else 3)]
    if not rows:
        return 0
    frames = read(paths)
    bg = np.median(frames[:5], axis=0).astype('f')
    first = verify_maps(frames[5:8], bg)
    last = verify_maps(frames[8:], bg) if len(paths) == 12 else None
    joint = np.concatenate((first,last)) if last is not None and secondary is not None else None
    count = 0
    for row in rows:
        q = np.asarray(row['future'])
        a = controls(first, q)
        strict = bool(a and a['review'] and all(row['support']))
        if last is not None:
            v, p = np.polyfit(t[:5], row['xy'], 1)
            future = p + np.outer(t[8:], v)
            b = controls(last, future)
            strict = bool(strict and b and b['review'])
            recovered = not strict and joint is not None and recover(
                    a, b, controls(joint, np.vstack((q, future))), row['support'])
            if recovered:
                secondary.append(1)
            if on_track is not None and (strict or recovered):
                xy = p + np.outer(t, v)
                on_track('strict' if strict else 'secondary', paths, xy)
        count += int(strict)
    return count


def record_review(reviews, method, paths, xy):
    try:
        label = classify(paths, xy)
    except Exception:
        # Preserve the original trigger on diagnostic failure.
        label = 'unknown'
    reviews[method][label] += 1


def poll(priority=False, files=None):
    now = datetime.now(timezone.utc)
    if files is None:
        files = latest(now)
    if len(files) < 8:
        return {'status': 'insufficient'}
    age = (now - time(Path(files[-1])).replace(tzinfo=timezone.utc)).total_seconds()/60
    if not 0 <= age <= 180:
        return {'status': 'stale', 'age_min': int(age)}
    coverage = readiness(files, now)
    files = files[-coverage['continuous']:]
    if len(files) < 8:
        return dict(status='waiting', coverage=coverage)
    result = {'status': 'ok', 'age_min': int(age), 'coverage': coverage}
    with TemporaryDirectory() as root:
        paths = cache(Path(root), files)
        reviews = {method: Counter() for method in ('strict','secondary','longer')}
        def on_track(method, files, xy):
            record_review(reviews, method, files, xy)

        secondary = []
        for n in ((12, 8) if len(files) >= 12 else (8,)):
            values = [screen(paths[end-n:end], secondary, on_track) for end in range(len(paths), max(n-1,len(paths)-3), -1)]
            result[str(n)] = dict(windows=sum(v is not None for v in values),
                                  flags=sum(v or 0 for v in values))
            if priority and n == 12 and len(values) == 3 and None not in values and sum(values):
                result['stellar_review'] = reviews
                result['secondary_only'] = len(secondary)
                result['priority_alert'] = True
                return result
            if not values or None in values:
                result['status'] = 'partial'
        result["secondary_only"] = len(secondary)
        if len(files) < 12:
            result['status'] = 'preview'
        if result['status'] == 'ok':
            try:
                for end in range(len(paths), max(11,len(paths)-3), -1):
                    window = paths[end-12:end]
                    for xy in candidates(window):
                        record_review(reviews, 'longer', window, xy)
                result['longer_flags'] = sum(reviews['longer'].values())
            except Exception:
                # A research failure must not suppress primary notifications.
                result['longer_flags'] = None
        result['stellar_review'] = reviews
    return result


def main(loop):
    while True:
        try:
            start = clock.monotonic()
            files = None
            if '--manifest' in sys.argv:
                manifest = Path(sys.argv[sys.argv.index('--manifest')+1])
                files = json.loads(manifest.read_text())
            result = poll(priority='--priority' in sys.argv, files=files)
            result['elapsed_s'] = round(clock.monotonic()-start, 2)
        except Exception as exc:
            result = {'status': 'error', 'type': type(exc).__name__}
        result['utc'] = datetime.now(timezone.utc).isoformat()
        print(json.dumps(result), flush=True)
        if not loop:
            return int(result['status'] != 'ok' and not (result['status']=='preview' and '--preview' in sys.argv))
        clock.sleep(1800)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:] == ['--loop']))
