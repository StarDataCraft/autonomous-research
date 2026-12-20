"""Conditional follow-up test on catalog seeds plus translated negative controls."""
import json, sys
from pathlib import Path
from audit import reference
from five import extend, preview, contrast
from forward import read, time, verify_maps, np
from continuity import classify


def replay(root):
    files = {time(p).isoformat()[:16]:p for p in (root/'c3').glob('*.jpg')}
    for cat in sorted(root.glob('*')):
        if not cat.name.isdigit() or not cat.is_file():
            continue
        ref = reference(cat,'C3')
        stamps = sorted(ref.keys() & files.keys())
        for start in range(len(stamps)-11):
            keys = stamps[start:start+12]
            paths = [files[k] for k in keys]
            t = np.array([(time(f)-time(paths[0])).total_seconds()/3600 for f in paths])
            if np.diff(t).max()>1:
                continue
            seed = np.array([ref[k] for k in keys[:5]])
            seeds = [seed] + [seed+[x,y] for x in range(-80,81,20)
                              for y in range(-80,81,20) if x or y]
            blind = preview(paths[:5])
            n = len(seeds)
            seeds.extend(blind)
            rows = extend(paths[:8],seeds)
            frames = read(paths)
            bg = np.median(frames[:5],axis=0).astype('f')
            maps = verify_maps(frames[5:],bg)
            scores = []
            for r in rows:
                v,p = np.polyfit(t[:5],r['xy'],1)
                q = p + np.outer(t[5:],v)
                if (q<4).any() or (q>1019).any():
                    scores.append(None)
                else:
                    scores.append(classify(maps,q,r['support']))
            if scores[0] is None:
                continue
            null = [a for a in scores[1:n] if a is not None]
            truth = np.array([ref[k] for k in keys])
            matches = []
            sustained = []
            for r,score in zip(rows[n:],scores[n:]):
                v,p = np.polyfit(t[:5],r['xy'],1)
                err = np.linalg.norm(p+np.outer(t,v)-truth,axis=1)
                if score and np.median(err[:8]) <= 5 and np.median(err[8:]) <= 5:
                    sustained.append(score)
                if score and np.median(err) <= 5:
                    matches.append(score)
            peaks = []
            for frame,(x,y) in zip(frames,np.rint(truth).astype(int)):
                peaks.append(float(contrast(frame)[max(0,y-1):y+2,max(0,x-1):x+2].max()))
            blind_ok = [any(m[i] for m in matches) for i in range(2)]
            counts = [sum(int(m[i]) for m in scores[n:] if m) for i in range(2)]
            confirmed = [sum(int(m[i]) for m in sustained) for i in range(2)]
            yield dict(flags=counts,sustained=confirmed,id=cat.name,stamps=keys,peak=round(float(np.median(peaks)),3),blind=blind_ok,seed_hits=sum(rows[0]['support']),
                       strict=scores[0][0],combined=scores[0][1],controls=len(null),
                       null=np.sum(null,axis=0).tolist())
            break


if __name__ == '__main__':
    for folder in sys.argv[1:]:
        for row in replay(Path(folder)):
            print(json.dumps(row),flush=True)
