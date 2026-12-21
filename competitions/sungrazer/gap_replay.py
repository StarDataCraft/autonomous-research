"""Replay missed C3 endpoints without sending historical alerts."""
import json
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from sentinel import names, cache, screen, candidates, record_review, time


def replay(start, stop):
    if not timedelta(0) < stop-start <= timedelta(days=1):
        raise ValueError('Use a UTC interval of at most one day')
    day = start.date()-timedelta(days=1)
    files = []
    while day <= stop.date():
        files.extend(names(day.strftime('%Y%m%d'),'c3'))
        day += timedelta(days=1)
    with TemporaryDirectory() as root:
        for i, name in enumerate(files):
            if not start < time(Path(name)) <= stop:
                continue
            window = files[max(0,i-11):i+1]
            if len(window)<12 or any(time(Path(b))-time(Path(a)) > timedelta(hours=1)
                                     for a,b in zip(window,window[1:])):
                yield dict(end=name[:13], status='gap')
                continue
            paths = cache(Path(root), window)
            reviews = {key:Counter() for key in ('strict','secondary','longer')}

            def collect(method, frames, xy):
                record_review(reviews,method,frames,xy)

            screen(paths, [], collect)
            for xy in candidates(paths):
                collect('longer',paths,xy)
            yield dict(end=name[:13], status='scanned', reviews=reviews)


if __name__ == '__main__':
    for row in replay(*map(datetime.fromisoformat,sys.argv[1:])):
        print(json.dumps(row),flush=True)
