"""Full-support KL refinement of low-rank residual maps. No question labels."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import torch
from safetensors.torch import save_file,load_file
from data import ROOT, VISITS, records, dump
from collect_data import VISITS as BASE
from replay import tensor
from fit_map import head,digest
from lens import adapt,unit

RANK=64
EPOCHS=4
SEED=1712
SPLITS=['fit','dev','audit']


def norm(x,scale):
    x=x.float()
    return (scale*x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)).bfloat16()


def load_examples(cache,split):
    path=cache/'passes'
    rows=records(cache,split)
    h=torch.stack([tensor(cache/'residual'/(r['id']+'.bin')).view(10,2304) for r in rows])
    x=h[:,[BASE.index(v) for v in VISITS]]
    def select(name,dtype,width):
        files={s:tensor(path/(Path(s).stem+'.'+name+'.bin'),dtype).view(-1,width)
               for s in {r['shard'] for r in rows}}
        return torch.stack([files[r['shard']][r['row']] for r in rows])
    y=select('final',torch.bfloat16,2304)
    top=select('top_ids',torch.int32,100)
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    return x,y,top


def project(z,w):
    return torch.cat([b@w.T for b in z.split(192)])


def logprob(scores):
    return (30*torch.tanh(scores.float()/30)).log_softmax(1)


def kl(student,teacher):
    return (teacher.exp()*(teacher-logprob(student))).sum(1)


def summarize(logits,ref):
    all_kl=[]
    for s,t in zip(logits.split(64),ref.split(64)):
        all_kl.extend(kl(s,logprob(t)).tolist())
    return dict(kl=sum(all_kl)/len(all_kl),top1=int((logits.float().argmax(1)==ref.float().argmax(1)).sum()))


def initialize(h,z,y):
    center=unit(h).mean(0)
    x=unit(h)-center
    delta=y.float()-z.float()
    mean=delta.mean(0)
    u=delta-mean
    _,vec=torch.linalg.eigh(u.T@u)
    basis=vec[:,-RANK:].T.contiguous()
    gram=x@x.T
    gram.diagonal().add_(.1)
    enc=x.T@torch.linalg.solve(gram,u@basis.T)
    return center,basis,enc,mean@basis.T


def parameters(v,center,basis,enc,bias):
    return {f'v{v}.{name}':t.detach().clone().contiguous() for name,t in
            zip(['center','basis','encoder','bias'],[center,basis,enc,bias])}


def fit_visit(v,h,z,y,ref,w,n):
    torch.manual_seed(SEED+v)
    center,basis,enc,bias=initialize(h[:n],z[:n],y[:n])
    feats=unit(h)-center
    # All 200058 logits participate in the loss. Accumulate the correction in FP32.
    projected=torch.cat([basis@part.float().T for part in w.split(8192)],1)
    base=project(z,w)
    opt=torch.optim.Adam([enc.requires_grad_(),bias.requires_grad_()],lr=.08)
    history=[]
    banks=[]
    for epoch in range(EPOCHS+1):
        if epoch:
            for i in torch.randperm(n).split(64):
                opt.zero_grad(set_to_none=True)
                coeff=feats[i]@enc+bias
                s=base[i].float()+coeff@projected
                loss=kl(s,logprob(ref[i])).mean()
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
                del loss,s,coeff
        bank=parameters(v,center,basis,enc,bias)
        banks.append(bank)
        scores=project(adapt(h[n:],z[n:],bank,v),w)
        history.append(summarize(scores,ref[n:]))
        print('visit',v,'epoch',epoch,history[-1],flush=True)
    return banks,history


def teacher(y,w,top):
    ref=project(y,w)
    hits=int((ref.float().argmax(1)==top[:,0]).sum())
    overlap=sum(len(set(x)&set(t[:10])) for x,t in zip(ref.float().topk(10).indices.tolist(),top.tolist()))
    print('teacher replay',hits,len(ref),overlap,flush=True)
    assert hits/len(ref)>.95 and overlap/len(ref)>9
    return ref,dict(n=len(ref),first=hits,top10_overlap=overlap)


def fit(cache):
    torch.set_num_threads(2)
    w=head(cache)
    scale=tensor(cache/'norm.weight-0000000000.bin').float()
    train,dev=[load_examples(cache,k) for k in SPLITS[:2]]
    x,y,top=[torch.cat(pair) for pair in zip(train,dev)]
    n=len(train[0])
    y=norm(y,scale)
    ref,check=teacher(y,w,top)
    output=dict(seed=SEED,rank=RANK,train=n,dev=len(x)-n,teacher=check,
                inputs=digest(x),normalized_final=digest(y),history={},torch=torch.__version__)
    banks=[{} for _ in range(EPOCHS+1)]
    for j,v in enumerate(VISITS):
        h=x[:,j]
        tmp,hist=fit_visit(v,h,norm(h,scale),y,ref,w,n)
        for b,t in zip(banks,tmp):
            b.update(t)
        output['history'][v]=hist
        dump(cache/'passes/progress.json',output)
        save_file({f'e{k}.{name}':t for k,b in enumerate(tmp) for name,t in b.items()},
                  str(cache/'passes'/f'checkpoint-{v}.safetensors'))
    best=min(range(1,EPOCHS+1),key=lambda i:sum(r[i]['kl'] for r in output['history'].values()))
    output['epoch']=best
    for label,i in [('ridge',0),('tuned',best)]:
        file=ROOT/(label+'.safetensors')
        save_file(banks[i],str(file))
        saved=load_file(str(file))
        assert all(torch.equal(t,saved[k]) for k,t in banks[i].items())
        output[label]=sha256(file.read_bytes()).hexdigest()
    dump(ROOT/'selection.json',output)


def restore(label):
    path=ROOT/(label+'.safetensors')
    assert sha256(path.read_bytes()).hexdigest()==json.loads((ROOT/'selection.json').read_text())[label]
    return load_file(str(path))


def audit(cache):
    torch.set_num_threads(2)
    w=head(cache)
    scale=tensor(cache/'norm.weight-0000000000.bin').float()
    x,y,top=load_examples(cache,'audit')
    ref,check=teacher(norm(y,scale),w,top)
    out=dict(teacher=check,inputs=digest(x),visits={})
    for j,v in enumerate(VISITS):
        h=x[:,j]
        z=norm(h,scale)
        row={}
        for name in ['plain','ridge','tuned']:
            pred=z if name=='plain' else adapt(h,z,restore(name),v)
            row[name]=summarize(project(pred,w),ref)
        out['visits'][v]=row
        print(v,row,flush=True)
    dump(ROOT/'fidelity.json',out)


if __name__=='__main__':
    {'fit':fit,'audit':audit}[sys.argv[2]](Path(sys.argv[1]))
