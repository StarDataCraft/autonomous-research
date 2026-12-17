"""Blind linear track search on the NRL Sungrazer training GIF archives."""
import io, zipfile, sys, json, re, hashlib
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree
from PIL import Image

def peaks(frame, background):
    diff = frame - background
    score = gaussian_filter(diff, 1.25) - gaussian_filter(diff, 4)
    y,x = np.where((score == maximum_filter(score, 7)) & (score > 0))
    keep = (x>5)&(y>5)&(x<1019)&(y<1019)&((x>350)|(y<960))
    x,y = x[keep],y[keep]
    order=np.argsort(-score[y,x])
    bins=(x//64)+(y//64)*16
    counts=np.zeros(256,int)
    chosen=[]
    for k in order:
        if counts[bins[k]]<4:
            chosen.append(k)
            counts[bins[k]]+=1
    return np.column_stack([x,y])[chosen]

def tracks(t, points):
    # Generate endpoint hypotheses, then vote on intervening frames.
    trees = [cKDTree(p) for p in points]
    candidates = []
    for i in sorted({0, 1, len(t)//4}):
        for j in range(len(t)-1,len(t)-1-min(2,len(t)//3),-1):
            a,b = np.repeat(points[i],len(points[j]),axis=0),np.tile(points[j],(len(points[i]),1))
            v = (b-a)/(t[j]-t[i])
            ok = (np.linalg.norm(v,axis=1)>5)&(np.linalg.norm(v,axis=1)<90)&(np.abs(v[:,1])>2)
            ok &= (np.linalg.norm(b-512,axis=1)<np.linalg.norm(a-512,axis=1)-12)
            v = v[ok]
            start = a[ok]-t[i]*v
            votes = np.zeros(len(v))
            for k,tree in enumerate(trees):
                d,idx = tree.query(start+t[k]*v,distance_upper_bound=4)
                votes += np.maximum(0,1-(d/4)**2)*(1-idx/2200)
            for m in np.argsort(-votes)[:60]:
                candidates.append((float(votes[m]), start[m]+t[:,None]*v[m]))
    out = []
    for score,xy in sorted(candidates,key=lambda item:-item[0]):
        if all(np.mean(np.linalg.norm(xy-other,axis=1))>6 for other in out):
            out.append(xy)
        if len(out)==20:
            break
    return out

def run(path):
    z=zipfile.ZipFile(path)
    files=sorted(n for n in z.namelist() if n.endswith('.gif'))
    times=[datetime.strptime(n[-15:-4],'%y%m%d_%H%M') for n in files]
    t=np.array([(d-times[0]).total_seconds()/3600 for d in times])
    frames=np.stack([np.asarray(Image.open(io.BytesIO(z.read(n))).convert('L')) for n in files])
    bg=np.median(frames,axis=0).astype('f')
    points=[peaks(f,bg) for f in frames]
    found=tracks(t,points)
    # Read labels only after ranking is frozen.
    labels={}
    for line in z.read(next(n for n in z.namelist() if n.endswith('positions.txt'))).decode('latin1').splitlines():
        if re.match(r'^20\d\d/',line):
            date,clock,x,y,*_=line.split()
            labels[datetime.strptime(date+clock[:5],'%Y/%m/%d%H:%M')]=[int(x),int(y)]
    truth=np.array([labels.get(d,[np.nan,np.nan]) for d in times])
    valid=np.isfinite(truth[:,0])
    assert valid.sum()>=len(files)*0.8
    errors=[float(np.median(np.linalg.norm((xy-truth)[valid],axis=1))) for xy in found]
    return dict(source=Path(path).name,sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        frames=len(files),matched=int(valid.sum()),first_within_5px=next((i+1 for i,e in enumerate(errors) if e<=5),None),
        median_errors_px=np.round(errors,2).tolist(),times=[d.isoformat() for d in times],
        top_xy=np.round(found[0],1).tolist() if found else [])

if __name__=='__main__':
    for path in sys.argv[1:]:
        result=run(path)
        print(json.dumps(result),flush=True)
