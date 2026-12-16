from pathlib import Path
import json

root=Path(__file__).resolve().parent
data={name:json.loads((root/(name+'.json')).read_text()) for name in
      ['trajectory','crossfit','transfer','fidelity','specificity','bravo_val','bravo_test']}
text=(root/'view.html.in').read_text()
(root/'report.html').write_text(text.replace('/*RESULTS*/',json.dumps(data,ensure_ascii=False).replace('</','<\\/')))
