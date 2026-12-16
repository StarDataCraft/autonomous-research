"""One additional frozen test, with both previous policies as paired controls."""
from hashlib import sha256
from pathlib import Path
import sys
import json
import numpy as np
import torch
from tokenizers import Tokenizer
from collect_data import HERE, VISITS, partition
from reserve import EXTRA
from fit_map import head,digest
from retrieve import predict,load_entry
from merge import merge
from score import paired
from replay import tensor
from transfer import judge


@torch.no_grad()
def run(cache):
    torch.set_num_threads(2)
    path = cache/'residual'
    manifest = json.loads((HERE/'reserve_data.json').read_text())
    payload = (path/'reserve.json').read_bytes()
    assert sha256(payload).hexdigest()==manifest['sha256']
    rows = json.loads(payload)
    raw = torch.stack([tensor(path/(q['id']+'.bin')).view(10,2304) for q in rows])
    assert torch.isfinite(raw).all()
    lens,bank = load_entry(cache)
    table = lens.classes()
    scale = tensor(cache/'norm.weight-0000000000.bin').float()
    w = head(cache)
    gain = json.loads((HERE/'dev.json').read_text())['gain']
    base,new = [predict(raw,g,scale,w,bank,lens) for g in [0,gain]]
    mix = torch.tensor([merge(a,b,table) for a,b in zip(base.flatten(0,1).tolist(),
                                                        new.flatten(0,1).tolist())]).view_as(base)
    assert torch.equal(base[:,:,0],mix[:,:,0])
    assert all(len({table[t] for t in line})==10 for line in mix.flatten(0,1).tolist())
    tok = Tokenizer.from_file(str(cache/'tokenizer.json'))
    result = dict(states=digest(raw),n=len(rows),gain=gain,outputs={},counts={},comparisons={})
    scores = {}
    for name,ids in [('original',base),('translated',new),('merge',mix)]:
        counts,passed = judge([(None,q) for q in rows],tok,ids,VISITS,list(manifest['families']))
        result['counts'][name] = counts
        result['outputs'][name] = digest(ids)
        scores[name] = np.array([float((q['family'],q['id']) in passed) for q in rows])
        assert int(scores[name].sum())==len(passed)
    trained = {q['intermediate'].strip().lower() for q in json.loads((path/'fit.json').read_text())}
    trained.update(str(q['target']) for q in partition(cache)[0]['train'])
    seen = np.array([q['intermediate'].strip().lower() in trained for q in rows])
    extra = np.array([q['family'] in EXTRA for q in rows])
    for label,mask in [('all',np.ones(len(rows),bool)),('seen',seen),('unseen',~seen),
                       ('additional',extra),('earlier_families',~extra)]:
        subset = [q for q,keep in zip(rows,mask) if keep]
        report = dict(n=len(subset),passes={k:int(v[mask].sum()) for k,v in scores.items()})
        for name in ['original','translated']:
            report[name] = paired(subset,scores[name][mask],scores['merge'][mask])
        result['comparisons'][label] = report
        print(label,len(subset),report['passes'],report['original']['macro'],
              report['original']['interval95'],report['translated']['interval95'])
    c = result['comparisons']
    result['passes_gate'] = all(c['all'][m]['interval95'][0]>0 for m in ['original','translated']) and (
        c['unseen']['passes']['merge']>=c['unseen']['passes']['original'])
    (HERE/'merged.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
