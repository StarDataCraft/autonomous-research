"""Check actual SOHO scans using gh. Tests and skipped jobs do not count."""
from datetime import datetime, timezone, timedelta
import json
import subprocess

REPO = 'StarDataCraft/autonomous-research'
STEP = 'Scan NASA C3 frames'
LEGACY = 'Run python -m pip install --no-cache-dir -q -r requirements.txt'


def api(path):
    command = ['gh','api',f'repos/{REPO}/actions/{path}']
    return json.loads(subprocess.check_output(command,text=True))


def assess(runs, jobs, now):
    pending = None
    for run in runs:
        if run['status'] in ('queued','waiting','pending','in_progress','requested'):
            return dict(status='busy',run=run['id'])
        if run['conclusion'] != 'success':
            continue
        for job in jobs(run['id']):
            for step in job.get('steps',[]):
                if step['conclusion'] != 'success':
                    continue
                if step['name'] not in (STEP,LEGACY,'Check NASA C3 availability','C3 preview only'):
                    continue
                completed = datetime.fromisoformat(step['completed_at'])
                if now - timedelta(minutes=45) <= completed <= now:
                    if step['name'] not in (STEP,LEGACY):
                        if pending is None or pending['run'] == run['id']:
                            mode = 'preview' if step['name']=='C3 preview only' else 'waiting'
                            pending = dict(status=mode,run=run['id'],scan_due=True)
                        continue
                    return dict(status='healthy',run=run['id'],event=run['event'],
                                completed=step['completed_at'])
    return pending or dict(status='overdue')


if __name__=='__main__':
    runs = api('workflows/soho.yml/runs?branch=main&per_page=100')['workflow_runs']
    now = datetime.now(timezone.utc)
    recent = [r for r in runs if datetime.fromisoformat(r['updated_at']) >= now-timedelta(minutes=45)]
    result = assess(recent,lambda rid:api(f'runs/{rid}/jobs')['jobs'],now)
    result['scheduled_in_page'] = sum(r['event']=='schedule' for r in runs)
    print(json.dumps(result))
