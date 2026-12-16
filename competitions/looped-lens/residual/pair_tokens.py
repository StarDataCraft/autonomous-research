"""Full-vocabulary readout on the previously studied matched arithmetic pairs."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from tokenizers import Tokenizer
from collect_data import HERE, VISITS, partition
from fit_map import head, digest
from retrieve import load_entry, predict, vocab
from replay import tensor
from merge import merge
from evaluate import ci


@torch.no_grad()
def run(cache):
    torch.set_num_threads(2)
    sets,pairs,_ = partition(cache)
    items = {q['id']:q for q in sets['test']}
    ids = [p[k] for p in pairs for k in ['left','right']]
    targets = np.array([str(items[k]['target']) for k in ids]).reshape(-1,2)
    finals = np.array([p['final'] for p in pairs])
    path = cache/'probe'
    locations = {r['id']:r for r in json.loads((path/'locations.json').read_text())}
    def get(key):
        r = locations[key]
        with (path/r['file']).open('rb') as f:
            f.seek(r['offset']*221184)
            raw = torch.frombuffer(bytearray(f.read(221184)),dtype=torch.bfloat16).view(48,2304)
        return raw[VISITS]
    raw = torch.stack([get(k) for k in ids])
    assert len(ids)==182 and torch.isfinite(raw).all()
    lens,bank = load_entry(cache)
    table = lens.classes()
    scale = tensor(cache/'norm.weight-0000000000.bin').float()
    w = head(cache)
    gain = json.loads((HERE/'dev.json').read_text())['gain']
    base,new = [predict(raw,g,scale,w,bank,lens) for g in [0,gain]]
    mix = torch.tensor([merge(a,b,table) for a,b in zip(base.flatten(0,1).tolist(),
                                                        new.flatten(0,1).tolist())]).view_as(base)
    words = vocab(Tokenizer.from_file(str(cache/'tokenizer.json')))
    summary = dict(visits=VISITS,pairs=len(pairs),states=digest(raw),models={})
    measures = {}
    for name,readouts in [('original',base),('translated',new),('merge',mix)]:
        t = np.array([words[i] for i in readouts.flatten().tolist()]).reshape(len(pairs),2,10,10)
        own = t==targets[:,:,None,None]
        other = t==targets[:,::-1,None,None]
        both = own.any(3).all(1)
        swapped = other.any(3).all(1)
        exclusive = (own.any(3)&~other.any(3)).all(1)
        top = own[:,:,:,0].all(1)
        report = {k:dict(per_visit=x.sum(0).tolist(),pair_visits=int(x.sum()),
                         rate=float(x.mean()),any_visit=int(x.any(1).sum()))
                  for k,x in [('both',both),('swapped',swapped),('exclusive',exclusive),('first',top)]}
        measures[name] = both.mean(1)-swapped.mean(1)
        report['both_minus_swapped'] = ci(measures[name],finals)
        summary['models'][name] = report
        print(name,report)
    summary['difference_in_differences'] = {k:ci(measures[k]-measures['original'],finals)
                                            for k in ['translated','merge']}
    (HERE/'pair_tokens.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
