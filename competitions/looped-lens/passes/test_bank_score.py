"""Synthetic tests only. No pretrained activations or network."""
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file,load_file
from bank_score import manifest,credit,summarize,evaluate,load_visit,DEFAULT,VISITS,MODEL,DIGEST
from score_bank import metrics


def run():
    torch.set_num_threads(2)
    order,groups,finals=manifest()
    labels=load_file(str(DEFAULT))['values']
    good=torch.zeros(len(order),len(labels))
    bad=good.clone()
    for _,l,r,a,b in groups:
        good[l,labels==a]=good[r,labels==b]=1
        bad[l,labels==b]=bad[r,labels==a]=1
    results=[]
    for fixture,expected in [(good,1.),(bad,0.),(good*0,.5)]:
        c=credit(fixture,labels,groups)
        assert (c==expected).all() and c.mean()==metrics(fixture,labels,groups)['all']['assignment']
        results.append(c)
    x,y,z=results
    report=summarize(np.stack([x]*3+[z]*3+[y]*3+[z]),finals)
    assert report['delta']==-1 and report['interval95']==[-1,-1]
    print('Perfect, swapped, tied, and known pass-change fixtures passed for 768 pairs.')
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        h={k:torch.zeros(2304,dtype=torch.bfloat16) for k in reversed(order)}
        for v in VISITS:
            save_file(h,str(folder/f'v{v}.safetensors'),metadata=dict(model=MODEL,source=DIGEST,visit=str(v)))
        actual=evaluate(folder)
        for part in actual['assignment'].values():
            assert part['passes']==[.5]*3 and part['interval95']==[0.,0.]
        print('Ten synthetic files, shuffled IDs and four subgroup summaries passed.')
        first=folder/'v9.safetensors'
        for visit,fixture in [(13,h),(9,dict(list(h.items())[1:])),(9,dict(h,bad=torch.zeros(2304))),
                              (9,{**h,order[0]:torch.zeros(2303)}),(9,{**h,order[0]:torch.full((2304,),float('nan'))})]:
            save_file(fixture,str(first),metadata=dict(model=MODEL,source=DIGEST,visit=str(visit)))
            try:
                load_visit(first,9,order)
            except ValueError:
                continue
            raise AssertionError('Malformed export accepted')
        print('Rejected wrong visit, missing or extra IDs, invalid width and non-finite state.')
    print('No live model call or competition submission.')


if __name__=='__main__':
    run()
