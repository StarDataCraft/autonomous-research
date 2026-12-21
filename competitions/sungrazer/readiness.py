"""Report data availability before launching a C3 scan."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from forward import time


def readiness(files, now):
    if not files:
        return dict(mode='waiting', continuous=0, needed=12)
    times = [time(Path(name)).replace(tzinfo=timezone.utc) for name in files]
    age = (now-times[-1]).total_seconds()/60
    start = 0
    gap = None
    for i, (a,b) in enumerate(zip(times,times[1:]), 1):
        minutes = (b-a).total_seconds()/60
        if minutes <= 0:
            raise ValueError('Non-increasing observation times')
        if minutes > 60:
            start = i
            gap = int(minutes)
    n = len(times)-start
    mode = 'scan' if n >= 12 else 'preview' if n >= 8 else 'waiting'
    if not 0 <= age <= 180:
        mode = 'stale'
    return dict(mode=mode,continuous=n,needed=max(0,12-n),gap_min=gap,
                age_min=int(age),latest=files[-1][:13])


if __name__ == '__main__':
    from sentinel import latest
    now = datetime.now(timezone.utc)
    files = latest(now)
    report = readiness(files, now)
    if 'RUNNER_TEMP' in os.environ:
        (Path(os.environ['RUNNER_TEMP'])/'frames.json').write_text(json.dumps(files))
    print(json.dumps(report))
    if 'GITHUB_OUTPUT' in os.environ:
        with open(os.environ['GITHUB_OUTPUT'],'a') as output:
            print('mode='+report['mode'],file=output)
