"""Build the standalone paired comparison from summary data only."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAMES = {'plain_starter': 'Plain · Starter', 'agreement_starter': 'Agreement · Starter',
         'plain_spread': 'Plain · Spread', 'agreement_spread': 'Agreement · Spread'}
TASKS = {'calendar': 'Calendar', 'math_one': 'Arithmetic',
         'hop_landmark': 'Landmarks', 'hop_person': 'People'}
STYLE = """
*{box-sizing:border-box}
body{background:#f6f6f0;color:#182c30;font:16px/1.5 system-ui,sans-serif;margin:0 auto;max-width:970px;padding:40px 22px}
h1{font:normal clamp(33px,6vw,64px)/1.03 Georgia,serif;letter-spacing:-.035em;margin:.35em 0}
h2{font-size:19px;margin:1.7em 0 .4em}
p{max-width:72ch;margin:10px 0 22px}
small,summary,footer{font-size:14px;color:#425859}
header{font:600 13px monospace;letter-spacing:.08em;color:#086454;border-top:4px solid;padding-top:16px}
input{position:absolute;opacity:0}
label{display:inline-block;cursor:pointer;border-radius:6px;margin:5px 5px 0 0;padding:9px 12px;background:#e4e9e3;font-weight:600;font-size:14px}
input:checked+label{color:white;background:#155c55}
input:focus-visible+label{outline:3px solid #ce732b;outline-offset:2px}
section{display:none}
#val:checked~.val,#test:checked~.test{display:block}
.row{display:grid;grid-template-columns:185px 1fr 66px 75px;align-items:center;gap:14px;margin:10px 0;font-size:15px;font-variant-numeric:tabular-nums}
.track{background:#dfe6e1;height:15px;border-radius:2px;overflow:hidden}
.fill{background:#14796c;height:100%}
.agreement .fill{background:#af501b}
.num{text-align:right}
.scroller{overflow:auto}
table{width:100%;border-collapse:collapse;font:14px/1.45 system-ui;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:10px 6px;border-bottom:1px solid #d3dbd4}
th:first-child,td:first-child{text-align:left}
td:first-child{white-space:nowrap}
thead{background:#e4e9e3}
summary{cursor:pointer;font-weight:bold}
details,footer{margin-top:26px;border-top:1px solid #c1cfc9;padding-top:14px}
@media(max-width:640px){body{padding:24px 14px}.row{grid-template-columns:1fr 65px 65px;gap:4px;font-size:14px}.track{grid-row:2;grid-column:1/-1;height:9px}table{min-width:510px}label{font-size:13px}}
@media print{section{display:block}input,label{display:none}.val{break-before:page}}
"""


def table(headers, rows):
    head = ''.join(f'<th scope="col">{s}</th>' for s in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{s}</td>' for s in row) + '</tr>' for row in rows)
    return f'<div class="scroller"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def panel(split, result):
    total = {'val': 152, 'test': 288}[split]
    name = {'val': 'Validation', 'test': 'Holdout'}[split]
    totals = {}
    output = [f'<section class="{split}"><h2>{name} · Mean accuracy across four families</h2>',
              '<small>Bars use a 0–100% scale. Counts on the right pool all questions.</small>']
    by_family = []
    for method, title in NAMES.items():
        c = result['counts'][method]
        assert set(c) == set(TASKS) and sum(d for _, d in c.values()) == total
        assert all(0 <= n <= d and d > 0 for n, d in c.values())
        totals[method] = sum(n for n, _ in c.values())
        rate = sum(n / d for n, d in c.values()) / len(c)
        assert abs(rate - result['macro'][method]) < 1e-10
        output.append(f'<div class="row {method.split("_")[0]}"><span>{title}</span>'
                      f'<div class="track"><div class="fill" style="width:{rate:.4%}"></div></div>'
                      f'<b class="num">{rate:.2%}</b><small class="num">{totals[method]}/{total}</small></div>')
        by_family.append([title] + [f'{c[k][0]}/{c[k][1]}' for k in TASKS])
    output += ['<h2>Passed questions by family</h2>', table(['Readout · Visits', *TASKS.values()], by_family)]
    pairs = []
    for contrast, stats in result['paired'].items():
        a, b = contrast.split(' vs ')
        left, right, both = (stats[k] for k in ('left_only', 'right_only', 'both_pass'))
        assert left + both == totals[a] and right + both == totals[b]
        neither = total - left - right - both
        assert min(left, right, both, neither) >= 0
        pairs.append([NAMES[a], NAMES[b], left, right, both, neither])
    output += ['<h2>Which questions changed?</h2>',
               table(['A', 'B', 'A only', 'B only', 'Both', 'Neither'], pairs), '</section>']
    return ''.join(output)


def build():
    data = json.loads((ROOT / 'matched.json').read_text())
    assert data['val']['schedules'] == data['test']['schedules']
    schedules = ''.join(f'<p><b>{k.title()}</b> &nbsp; {", ".join(map(str, visits))}</p>'
                        for k, visits in data['test']['schedules'].items())
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Inkling 2 Mini · Readout study</title><style>{STYLE}</style>
<body><header>INKLING 2 MINI &nbsp; / &nbsp; OFFLINE REPLAY &nbsp; / &nbsp; 01</header>
<h1>Where to read a looped model</h1>
<p>Does adding support from earlier blocks help when both methods read the same ten layer visits?
Compare a plain logit lens and Agreement on two fixed schedules.</p>
<input id="test" type="radio" name="split" checked><label for="test">Holdout · 288</label>
<input id="val" type="radio" name="split"><label for="val">Validation · 152</label>
{panel('test', data['test'])}{panel('val', data['val'])}
<details><summary>Visit schedules and scoring</summary>{schedules}
<p>Agreement weights saved block directions by positive cosine similarity to the current state.
Each visit returns ten tokens. The organizer's string matcher scores the readouts.
Family accuracies receive equal weight, even when family sizes differ.</p></details>
<footer>Exploratory analysis of public CHARLIE activations and restart families by garipovroma.
The paired comparisons were designed after seeing the first holdout scores.
No official NDIF score or ranking. All data in this file are aggregate counts.</footer></body></html>"""
    (ROOT / 'report.html').write_text(html + '\n')


if __name__ == '__main__':
    build()
