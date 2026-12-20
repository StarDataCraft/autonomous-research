"""Separate 8+4 recovery path. Keep the full time grid for curved extrapolation."""
from annulus import np, time, contrast, read, subtract, rank, combine
from forward import controls,verify_maps


def candidates(paths):
    if len(paths)!=12:
        raise ValueError('need 12 images')
    t=np.array([(time(f)-time(paths[0])).total_seconds()/3600 for f in paths])
    if np.any(np.diff(t)<=0) or np.any(np.diff(t)>1):
        return []
    train=read(paths[:8])
    z=subtract(np.stack([contrast(f) for f in train]),t[:8],[2.778,0])
    tracks=combine(rank(t,z,(110,325),wide=True),rank(t,z,(305,505)))
    held=verify_maps(read(paths[8:]),np.median(train,axis=0).astype('f'))
    result=[]
    for _,xy in tracks:
        c=controls(held,xy[8:])
        if c and c['review']:
            result.append(xy)
    return result


if __name__=='__main__':
    from audit import reference,Path,json,sys
    for line in open(sys.argv[1]):
        row=json.loads(line)
        root=next(Path(d) for d in sys.argv[2:] if (Path(d)/row['id']).exists())
        paths=[root/'c3'/(k.replace('-','').replace(':','').replace('T','_')+'_c3_1024.jpg') for k in row['stamps']]
        found=candidates(paths)
        ref=reference(root/row['id'],'C3')
        truth=np.array([ref[k] for k in row['stamps']])
        errors=[np.linalg.norm(xy-truth,axis=1) for xy in found]
        print(json.dumps(dict(id=row['id'],flags=len(found),
              matched=sum(int(np.median(e)<=5) for e in errors),
              sustained=sum(int(np.median(e[:8])<=5 and np.median(e[8:])<=5) for e in errors))),flush=True)
