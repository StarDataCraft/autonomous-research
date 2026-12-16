"""Check overlap, paired arithmetic, diagnostic controls and the recorded decision."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from fetch_numeric import remaining, ARITH, CONTROL
from uncertainty import summarize

ROOT = Path(__file__).resolve().parent


def check(cache):
    results = {}
    hashes = {sha256((cache/str(i)/'raw').read_bytes()).digest() for i in range(10)}
    for name in ['val','test','reference','fresh','lexical']:
        for file in (cache/name).glob('[0-9]*.bin'):
            hashes.add(sha256(file.read_bytes()).digest())
    assert len(hashes) == 1241
    for name, items in remaining(cache):
        folder = cache/name
        plan = folder/'rows.json'
        assert json.dumps(items, sort_keys=True) == plan.read_text()
        digest = sha256(plan.read_bytes())
        for i in range(len(items)):
            h = sha256((folder/f'{i}.bin').read_bytes()).digest()
            assert h not in hashes
            hashes.add(h)
            digest.update(h)
        r = json.loads((ROOT/f'numeric_{name}.json').read_text())
        assert digest.hexdigest() == r['rows_sha256']
        for f,t in r['paired'].items():
            assert r['counts']['lexical'][f] == [t['losses']+t['both'],sum(t.values())]
            assert r['counts']['reserve'][f] == [t['gains']+t['both'],sum(t.values())]
        assert r['lists'] == 10*len(items)
        results[name] = r
    print(len(hashes),'distinct IDs, input strings and raw state hashes')
    a, c = results['arithmetic'], results['control']
    assert set(a['paired']) == set(ARITH) and set(c['paired']) == set(CONTROL)
    boot = summarize(dict(selected='reserve',paired={'reserve':a['paired']},
                          counts=dict(plain=a['counts']['lexical'],reserve=a['counts']['reserve']),
                          macro=dict(plain=a['macro']['lexical'],reserve=a['macro']['reserve'])))
    boot['positive_interval'] = boot.pop('advance')
    assert boot == a['interval']
    for mode in ['matched','mismatched']:
        obs = a['assignment']
        change = sum(obs['reserve'][f][mode]-obs['lexical'][f][mode] for f in ARITH)/len(ARITH)
        assert change == a[mode+'_delta']
        print(mode,'macro difference in percentage points',round(100*change,3))
    gates = {'positive interval':boot['positive_interval'],
             'no control family loss':all(t['gains']>=t['losses'] for t in c['paired'].values()),
             'matched improvement exceeds mismatched':a['matched_delta']>a['mismatched_delta']}
    print('Decision checks',gates)
    print('Advance to broader testing',all(gates.values()))


if __name__=='__main__':
    check(Path(sys.argv[1]))
