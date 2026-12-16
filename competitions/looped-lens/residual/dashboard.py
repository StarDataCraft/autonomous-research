"""Build a portable report with aggregate evidence only."""
from pathlib import Path
import json
root = Path(__file__).resolve().parent
def load(key):
    return json.loads((root/(key+'.json')).read_text())
record = {k:load(k+'_scores') for k in ['transfer','audit','test','lexical']}
record['probe'] = load('comparison')
record['strata'] = load('strata')
record['merge'] = {k:dict(n=v['n'],passes=v['passes']) for k,v in load('merged')['comparisons'].items()}
template = (root/'template.html').read_text()
assert template.count('/*DATA*/')==1
(root/'report.html').write_text(template.replace('/*DATA*/',json.dumps(record,ensure_ascii=False).replace('</','<\\/')))
