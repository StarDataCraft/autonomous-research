"""Select one epoch across visits using only development accuracy."""
from pathlib import Path
import sys
import json
from hashlib import sha256
import torch
from torch import nn
from safetensors.torch import save_file, load_file
from partitions import VISITS,partition
from train import load,labels
from nonlinear import features,read,SEEDS
from collect_data import HERE

EPOCHS = [4,8,16,24,32]


def fit(cache,linear=False):
    name = "linear" if linear else "nonlinear"
    torch.set_num_threads(2)
    splits,_,values = partition(cache)
    train,dev = [load(cache,s) for s in ['train','dev']]
    y,d = [labels(splits[s],values) for s in ['train','dev']]
    folder = cache/'residual'
    accuracy = {}
    for j,v in enumerate(VISITS):
        path = folder/f'{name}-{v}.safetensors'
        prefix = f'v{v}.'
        center = nn.functional.normalize(train[:,j],dim=-1).mean(0)
        x = features(train[:,j],center)
        banks = {i:{prefix+'center':center} for i in EPOCHS}
        for seed in SEEDS:
            torch.manual_seed(seed+v*1000)
            model = nn.Sequential(nn.Linear(2304,128),nn.Identity() if linear else nn.GELU(),nn.Linear(128,len(values)))
            optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
            for epoch in range(1,max(EPOCHS)+1):
                for idx in torch.randperm(len(y)).split(256):
                    optimizer.zero_grad(set_to_none=True)
                    loss = nn.functional.cross_entropy(model(x[idx]),y[idx])
                    loss.backward()
                    optimizer.step()
                if epoch in banks:
                    banks[epoch].update({prefix+str(seed)+'.'+k:t.half() for k,t in model.state_dict().items()})
        if linear:
            for bank in banks.values():
                bank['linear'] = torch.tensor(1)
        accuracy[v] = [int((read(b,dev[:,j],v).argmax(1)==d).sum()) for b in banks.values()]
        save_file({f'{e}.{k}':t.clone() for e,b in banks.items() for k,t in b.items()},str(path))
        print(v,accuracy[v],flush=True)
    totals = torch.tensor(list(accuracy.values())).sum(0)
    epoch = EPOCHS[int(totals.argmax())]
    result = {'values':torch.tensor(values)}
    for v in VISITS:
        for k,t in load_file(str(folder/f'{name}-{v}.safetensors')).items():
            if k.startswith(str(epoch)+'.'):
                result[k.split('.',1)[1]]=t
    path = HERE/(name+'.safetensors')
    save_file(result,str(path))
    restored = load_file(str(path))
    for j,v in enumerate(VISITS):
        assert int((read(restored,dev[:,j],v).argmax(1)==d).sum())==accuracy[v][EPOCHS.index(epoch)]
    meta = dict(seeds=SEEDS,epochs=EPOCHS,dev_n=len(d),correct=accuracy,epoch=epoch,
                sha256=sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size,
                torch=torch.__version__)
    (HERE/(name+'_selection.json')).write_text(json.dumps(meta,indent=2)+'\n')
    print(meta)


if __name__=='__main__':
    fit(Path(sys.argv[1]),'--linear' in sys.argv)
