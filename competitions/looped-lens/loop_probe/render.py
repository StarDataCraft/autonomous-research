"""Render a self-contained browser report from aggregate measurements and original pairs."""
import csv
import json
from partitions import HERE


def render():
    with (HERE/'controls/pairs.csv').open() as f:
        bank = list(csv.DictReader(f))
    met = json.loads((HERE/'results.json').read_text())
    template = (HERE/'report.template.html').read_text()
    data = json.dumps({'stats':met,'questions':bank},separators=(',',':')).replace('<',r'\u003c')
    (HERE/'report.html').write_text(template.replace('/*REPORT_DATA*/',data))


if __name__ == '__main__':
    render()
