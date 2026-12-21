"""Bounded replay of late and unprocessed C3 windows, including gap recovery."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from urllib.error import HTTPError
import hashlib
import json
import os

from sentinel import names, cache, screen, candidates, time, preview
from reacquire import recover

API = 'https://api.github.com/repos/StarDataCraft/autonomous-research/'
MARK = 'C3 coverage '


def public(path):
    with urlopen(API+path,timeout=10) as response:
        return json.load(response)


def prior():
    runs = public('actions/workflows/soho.yml/runs?branch=main&per_page=6')
    for run in runs['workflow_runs']:
        if run['status'] != 'completed':
            continue
        jobs = public(f"actions/runs/{run['id']}/jobs")['jobs']
        for job in jobs:
            if not any(s['name']=='Historical C3 checks' for s in job.get('steps',[])):
                continue
            for notice in public(f"check-runs/{job['id']}/annotations"):
                message = notice['message']
                if message.startswith(MARK):
                    return set(json.loads(message[len(MARK):]))
    return set()


def windows(files, now):
    stamps = [time(Path(n)) for n in files]
    for end in range(len(files),10,-1):
        if not now-timedelta(hours=8) <= stamps[end-1] <= now:
            continue
        for size in (12,11):
            if end<size:
                continue
            ts = stamps[end-size:end]
            gaps = [i for i,(a,b) in enumerate(zip(ts,ts[1:])) if b-a>timedelta(hours=1)]
            if size==12 and gaps:
                continue
            if size==11 and (gaps != [4] or ts[5]-ts[4]>timedelta(hours=6)):
                continue
            group = files[end-size:end]
            key = hashlib.sha256('|'.join(group).encode()).hexdigest()[:16]
            yield key,group


def process(root, group):
    paths = cache(root,group)
    if len(paths)==11:
        seeds = preview(paths[:5])
        trials = list(recover(paths[:5],paths[5:],seeds)) if seeds else []
        return dict(gap_trials=len(trials),recovered=sum(b is not None for a,b in trials))
    secondary = []
    return dict(strict=screen(paths,secondary),secondary=len(secondary),longer=len(candidates(paths)))


def run():
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    today = now.strftime('%Y%m%d')
    yesterday = (now-timedelta(days=1)).strftime('%Y%m%d')
    files = names(yesterday,'c3')
    try:
        files.extend(names(today,'c3'))
    except HTTPError as error:
        if error.code != 404:
            raise
    todo = dict(windows(files,now))
    try:
        seen = prior() & todo.keys()
    except (OSError,ValueError,KeyError):
        print('::warning::Coverage history unavailable. Rechecking recent windows.')
        seen = set()
    root = Path(os.environ['RUNNER_TEMP'])
    scan = root/'scan.json'
    if scan.exists():
        row = json.loads(scan.read_text())
        if row.get('status')=='ok' and not row.get('priority_alert') and row.get('longer_flags') is not None:
            batch = json.loads((root/'frames.json').read_text())
            for end in range(len(batch),max(11,len(batch)-3),-1):
                key = hashlib.sha256('|'.join(batch[end-12:end]).encode()).hexdigest()[:16]
                if key in todo:
                    seen.add(key)
    pending = [k for k in todo if k not in seen]
    results = []
    with TemporaryDirectory() as directory:
        for key in pending[:6]:
            results.append(process(Path(directory),todo[key]))
            seen.add(key)
    print('::notice::'+MARK+json.dumps(sorted(seen)))
    print('::notice::'+json.dumps(dict(replayed=results,remaining=len(todo)-len(seen))))


if __name__=='__main__':
    run()
