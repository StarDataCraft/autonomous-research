"""Separate target recovery, track mismatch and incremental notification burden."""
from collections import Counter
import json
from pathlib import Path


def summarize(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    scored = [row for row in rows if row['status']=='ok']
    out = {'status':dict(Counter(row['status'] for row in rows))}
    for branch in ('strict','all','moving_extra'):
        matched = alerts = unmatched = added_empty = 0
        for row in scored:
            flags = row['flags']
            strict = [f for f in flags if f['method']=='strict']
            if branch == 'strict':
                flags = strict
            elif branch == 'moving_extra':
                flags = [f for f in flags if f['method']=='strict' or f['label']=='moving']
            found = any(f['match'] for f in flags)
            matched += found
            alerts += bool(flags)
            unmatched += sum(not f['match'] for f in flags)
            added_empty += bool(flags) and not strict and not found
        out[branch] = dict(targets=matched,flagged_windows=alerts,
                           unmatched_tracks=unmatched,extra_windows_without_match=added_empty)
    return out


if __name__=='__main__':
    report = {p:summarize(Path(p+'.jsonl')) for p in ('catalog_holdout','consecutive')}
    print(json.dumps(report,indent=2))
