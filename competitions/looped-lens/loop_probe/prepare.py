"""Validate and pack the ten fixed visits, with no choice of visit based on labels."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer
import torch
from partitions import partition, VISITS, HERE


def prepare(cache):
    splits, pairs, vocab = partition(cache)
    root = cache/'probe'
    tok = Tokenizer.from_file(str(cache/'tokenizer.json'))
    locations = json.loads((root/'locations.json').read_text())
    by_id = {q['id']:q for items in splits.values() for q in items}
    assert set(by_id) == {r['id'] for r in locations}
    selected = {}
    current = None
    hashes = set()
    checksum = hashlib.sha256()
    for r in locations:
        q = by_id[r['id']]
        assert tok.encode(q['text'],add_special_tokens=False).ids == r['ids']
        assert r['position'] == len(r['ids'])-1
        if current != r['file']:
            current = r['file']
            part = (root/current).read_bytes()
            assert len(part) == int(Path(current).stem.split('-')[-1])*48*2304*2
            states = torch.frombuffer(bytearray(part),dtype=torch.bfloat16).view(-1,48,2304)
            assert torch.isfinite(states).all()
            assert torch.equal(states[:,6],states[:,18]) and torch.equal(states[:,6],states[:,30])
        idx = r['offset']
        block = memoryview(part)[idx*221184:(idx+1)*221184]
        digest = hashlib.sha256(block).digest()
        assert digest not in hashes
        hashes.add(digest)
        checksum.update(r['id'].encode()+b'\0'+digest)
        selected[r['id']] = states[idx,VISITS].float().numpy()
    assert len(hashes) == len(by_id)
    summary = dict(activation_sha256=checksum.hexdigest(), unique_rows=len(hashes), visits=VISITS,
                   checks=['full token sequence','last-token position','loop resets','finite','distinct raw states'])
    for split in ['train','dev','test']:
        arr = np.stack([selected[q['id']] for q in splits[split]])
        np.save(root/(split+'.npy'),arr)
        summary[split] = hashlib.sha256(arr.tobytes()).hexdigest()
    (HERE/'activation_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    torch.set_num_threads(2)
    prepare(Path(sys.argv[1]))
