"""Recheck a locked private batch without updating its fitted model."""
import json,sys,hashlib
from pathlib import Path
from fast_watch import follow
from point import read,contrast,time
from orbit_gate import assess
from triage import reports

def audit(root,batch,raw):
    times={r['inputs'][-1] for r in batch}
    if len(times)!=1:raise ValueError('Mixed windows')
    cutoff=time(Path(times.pop()))
    paths=[p for p in sorted((root/'c3').glob('*jpg')) if 0<(time(p)-cutoff).total_seconds()<=21600][:10]
    feed=reports(raw)
    out=assess(root,batch,feed)
    later=[follow(batch,p,contrast(read([p])[0])) for p in paths]
    for i,r in enumerate(out):
        r['extended_hits']=[h[i] for h in later]
        assert r['extended_hits'][:len(r['hits'])]==r['hits']
    return dict(feed_size=len(feed),candidates=out,images={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})

if __name__=='__main__':
    root,b,f=map(Path,sys.argv[1:])
    print(json.dumps(audit(root,json.loads(b.read_text()),f.read_text()),indent=2))
