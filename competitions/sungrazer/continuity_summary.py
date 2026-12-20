"""Report target-level recovery separately from the count of unmatched flags."""
import json
from pathlib import Path


def read(name):
    return [json.loads(s) for s in Path(name).read_text().splitlines()]


def summarize():
    rows = sorted(read('continuity.jsonl'), key=lambda r:r['peak'])
    long = {r['id']:r for r in read('longer.jsonl')}
    assert len(rows)==len(long)==len(set(r['id'] for r in rows))
    out = {}
    for key,group in [('all',rows),('lower_contrast',rows[:len(rows)//2])]:
        metrics = {'n':len(group),'max_peak':group[-1]['peak'],
                   'translated':sum(r['controls'] for r in group)}
        for i,label in enumerate(['strict','combined','longer']):
            flags = sum(r['flags'][i] if i<2 else long[r['id']]['flags'] for r in group)
            count = [r['sustained'][i] if i<2 else long[r['id']]['sustained'] for r in group]
            metrics[label] = dict(flags=flags,unmatched=flags-sum(count),
                                  targets=sum(bool(c) for c in count))
            if i<2:
                metrics[label].update(translated_hits=sum(r['null'][i] for r in group),
                                      seeded=sum(r[label] for r in group))
        metrics['union'] = sum(bool(r['sustained'][1] or long[r['id']]['sustained']) for r in group)
        out[key] = metrics
    return out


if __name__=='__main__':
    print(json.dumps(summarize(),indent=2))
