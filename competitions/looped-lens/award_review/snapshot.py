"""Summarize the public standings without credentials. Save new snapshots separately."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen
from sys import argv

URL = 'https://ndif-looped-lens-challenge.hf.space/api/leaderboard'


def profile(r):
    scores = [b['metrics']['pass_rate'] for b in r['breakdown']]
    total = r['metrics']['pass_rate']
    assert len(scores)==5 and abs(sum(scores)/5-total)<0.000051
    layers = re.search(r'Layers read: ([0-9, ]+)',r['message'])
    return dict(rank=r['rank'],score=total,parts=scores,
                visits=[int(x) for x in layers[1].split(',')] if layers else [])


def summarize(data, as_of):
    assert data['phase']==2
    rows = [r for r in data['rows'] if not r['baseline']]
    ranked = sorted([r for r in rows if r['rank']],key=lambda r:r['rank'])
    assert len(ranked)==len(set(r['team'] for r in ranked))
    base, = [profile(r) for r in data['rows'] if r['baseline']]
    podium = [profile(r) for r in ranked[:3]]
    comparison = []
    for p in [base,*podium]:
        same = [r for r in rows if profile(r)['visits']==p['visits']]
        comparison.append(dict(visits=p['visits'], submissions=len(same),
                               teams=len(set(r['team'] for r in same)),
                               best=max(profile(r)['score'] for r in same)))
    return dict(source=URL, retrieved_utc=as_of,phase=2,teams=len(ranked),submissions=len(rows),
                public_top_three=podium,rank_10=profile(ranked[9])['score'],starter=base,
                using_same_visits=comparison, gap_starter_to_third=round(podium[2]['score']-base['score'],5),
                gap_by_component=[round((s-t)/5,5) for s,t in zip(podium[2]['parts'],base['parts'])])


if __name__=='__main__':
    if len(argv)>1:
        board = json.loads(Path(argv[1]).read_text())
        stamp = argv[2]
    else:
        with urlopen(URL+'?phase=2',timeout=25) as f:
            board = json.load(f)
        stamp = datetime.now(timezone.utc).isoformat()
    print(json.dumps(summarize(board,stamp),indent=2))
