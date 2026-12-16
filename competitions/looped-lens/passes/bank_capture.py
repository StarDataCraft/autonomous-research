"""Resumable collection for our own 1,536 prompts. Default mode only validates the inputs."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import torch
from safetensors.torch import load_file,save_file
from safetensors import safe_open

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'loop_probe/controls/questions.jsonl'
DIGEST='0bf627e5c00c7fe38530ad45c15662b2b8e6ab9dc2e45ae6c54174d8af35b0a2'
MODEL='thinkingmachines/Inkling-2-Mini'
VISITS=[9,13,17,21,25,29,33,37,41,47]
CHUNK=16


def inputs(tok):
    assert sha256(SOURCE.read_bytes()).hexdigest()==DIGEST
    rows=[]
    for line in SOURCE.read_text().splitlines():
        q=json.loads(line)
        ids=tok.encode(q['model_input'],add_special_tokens=False)
        if hasattr(ids,'ids'):
            ids=ids.ids
        if q['read_position']!=len(ids)-1 or tok.decode([ids[-1]],skip_special_tokens=False)!=q['read_token']:
            raise ValueError('Read position or token mismatch')
        rows.append((q['id'],dict(input_ids=torch.tensor([ids]),attention_mask=torch.ones(1,len(ids),dtype=torch.long))))
    assert len({r[0] for r in rows})==len(rows)==1536
    return rows


def capture(model,batch,remote):
    import nnsight
    addresses=[(v,0) if v<18 else (6+(v-6)%12,(v-6)//12) if v<42 else (v-24,0) for v in VISITS]
    opts={'remote':True} if remote else {}
    with model.session(**opts):
        result=nnsight.save([])
        for tensors in batch:
            with model.trace(tensors) as tracer:
                for layer,run in addresses:
                    for _ in tracer.iter[run]:
                        h=model.model.language_model.layers[layer].inputs[0][0]
                        result.append(h[0,-1].detach().cpu().clone())
    return torch.stack(result).reshape(len(batch),len(VISITS),-1)


def collect(folder,rows,run,width=2304,label=MODEL):
    folder.mkdir(parents=True,exist_ok=True)
    paths=[]
    for i in range(0,len(rows),CHUNK):
        batch=rows[i:i+CHUNK]
        path=folder/f'part-{i:04d}.safetensors'
        meta=dict(model=label,source=DIGEST,visits=json.dumps(VISITS),
                  ids=sha256(json.dumps([k for k,_ in batch]).encode()).hexdigest())
        def validate(t):
            if t.shape!=(len(batch),len(VISITS),width) or not t.is_floating_point() or not t.isfinite().all():
                raise ValueError('Invalid captured batch')
        if not path.exists():
            t=run([x for _,x in batch])
            validate(t)
            tmp=path.with_suffix('.partial')
            save_file({'h':t.contiguous()},str(tmp),metadata=meta)
            tmp.replace(path)
        with safe_open(str(path),framework='pt') as f:
            if f.metadata()!=meta:
                raise ValueError('Incompatible checkpoint')
            validate(f.get_tensor('h'))
        paths.append(path)
    return paths


def export(folder,paths,rows,label=MODEL):
    for j,v in enumerate(VISITS):
        states=torch.cat([load_file(str(p))['h'][:,j] for p in paths])
        target=folder/f'v{v}.safetensors'
        tmp=target.with_suffix('.partial')
        save_file({k:h.clone() for (k,_),h in zip(rows,states,strict=True)},str(tmp),
                  metadata=dict(model=label,source=DIGEST,visit=str(v)))
        tmp.replace(target)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer',type=Path,help='Pinned local tokenizer.json for offline checks')
    parser.add_argument('--remote',type=Path,help='Opt in to NDIF collection into this directory')
    args=parser.parse_args()
    if not args.remote:
        from tokenizers import Tokenizer
        if not args.tokenizer:
            parser.error('Offline mode requires --tokenizer')
        print(len(inputs(Tokenizer.from_file(str(args.tokenizer)))),'verified inputs. No inference.')
        return
    from nnsight import TransformersModel,CONFIG
    from transformers import AutoTokenizer
    import os
    if not (os.getenv('NDIF_API_KEY') or CONFIG.API.APIKEY):
        raise SystemExit('NDIF access is required')
    rows=inputs(AutoTokenizer.from_pretrained(MODEL))
    model=TransformersModel(MODEL)
    paths=collect(args.remote,rows,lambda xs:capture(model,xs,True))
    export(args.remote,paths,rows)
    print('Exported',len(rows),'states per visit under',args.remote)


if __name__=='__main__':
    main()
