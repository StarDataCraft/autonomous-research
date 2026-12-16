"""Tiny random Inkling architecture fixture. No pretrained weights or remote execution."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from tokenizers import Tokenizer
import torch
from torch import nn
import nnsight
from transformers import Inkling2LoopTextConfig,Inkling2LoopForCausalLM
from bank_capture import capture,inputs,collect,export,VISITS
from safetensors.torch import load_file


class Fixture(nn.Module):
    def __init__(self):
        super().__init__()
        cfg=Inkling2LoopTextConfig(vocab_size=128,unpadded_vocab_size=128,hidden_size=32,
            num_attention_heads=2,num_key_value_heads=1,head_dim=16,
            swa_num_attention_heads=2,swa_num_key_value_heads=1,swa_head_dim=16,
            rel_extent=64,d_rel=4,moe_intermediate_size=16,n_routed_experts=4,
            num_experts_per_tok=2,loop_gate_rank=8,eos_token_id=127,use_cache=False)
        cfg._attn_implementation='eager'
        self.model=nn.Module()
        self.model.language_model=Inkling2LoopForCausalLM(cfg).model

    def forward(self,tensors):
        return self.model.language_model(**tensors).last_hidden_state


def main(cache):
    torch.set_num_threads(2)
    torch.manual_seed(17)
    rows=inputs(Tokenizer.from_file(str(cache/'tokenizer.json')))
    print(len(rows),'verified IDs and read positions.')
    fixture=Fixture().eval()
    batch=[dict(input_ids=torch.tensor([[3,7,19,t]]),attention_mask=torch.ones(1,4,dtype=torch.long)) for t in [1,2]]
    values=[]
    handles=[layer.register_forward_pre_hook(lambda m,x:values.append(x[0][0,-1].detach().clone()))
             for layer in fixture.model.language_model.layers]
    with torch.no_grad():
        for b in batch:
            fixture(b)
    for h in handles:
        h.remove()
    assert len(values)==96
    expected=torch.stack(values).reshape(2,48,32)[:,VISITS]
    observed=capture(nnsight.NNsight(fixture),batch,False)
    torch.testing.assert_close(observed,expected)
    assert not torch.equal(expected[:,0],expected[:,3])
    print('Ten NNsight visits matched raw PyTorch hooks for two toy inputs across 48 calls each.')
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        calls=[]
        def synth(xs):
            calls.append(len(xs))
            return torch.stack([torch.full((10,32),float(x['input_ids'].sum())) for x in xs])
        subset=rows[:19]
        collect(folder,subset[:16],synth,32,'fixture')
        parts=collect(folder,subset,synth,32,'fixture')
        assert calls==[16,3]
        export(folder,parts,subset,"fixture")
        for v in VISITS:
            result=load_file(str(folder/f'v{v}.safetensors'))
            assert set(result)=={r[0] for r in subset}
            assert all(result[key][0]==float(x['input_ids'].sum()) for key,x in subset)
        try:
            collect(folder,subset[::-1],synth,32,'fixture')
        except ValueError:
            pass
        else:
            raise AssertionError('Reordered metadata accepted')
        print('Synthetic checkpoint resume, export and row-order rejection passed. No NDIF call.')


if __name__=='__main__':
    main(Path(sys.argv[1]))
