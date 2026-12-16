"""Refit regression models on SplitCheck folds and export a Foldwise 2 CSV."""
import argparse
import csv
from pathlib import Path

import numpy as np

from blend.study.transfer import pair, splits, weight


def check_assignment(path, original, groups):
    with open(path, encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ['row','original_fold','exposed','group_fold']:
            raise ValueError('Expected a SplitCheck assignment CSV')
        records = list(reader)
    if len(records) != len(groups) or len(original) != len(groups):
        raise ValueError('Row count mismatch')
    targets = {}
    observed = {}
    result = []
    for i, (row, old, g) in enumerate(zip(records, original, groups), 1):
        if len(row) != 4 or row[:2] != [str(i),str(old)]:
            raise ValueError(f'Row order or initial fold mismatch at row {i}')
        if not row[3].isascii() or not row[3].isdigit() or len(row[3])>9:
            raise ValueError(f'Invalid fold at row {i}')
        fold = int(row[3])
        if targets.setdefault(g, fold) != fold:
            raise ValueError(f'Group spans multiple evaluation folds at row {i}')
        observed.setdefault(g, set()).add(old)
        result.append(fold)
    if any(row[2] != str(int(len(observed[g])>1)) for row,g in zip(records,groups)):
        raise ValueError('Exposure flag disagrees with original group membership')
    if set(result) != set(original) or not 2 <= len(set(result)) <= 100:
        raise ValueError('At least two original folds must be preserved')
    return np.array(result)


def fit_nested(x, y, groups, folds, seed=7):
    """Use fixed outer labels. Each inner fit sees only its outer training groups."""
    x, y, groups, folds = map(np.asarray, (x, y, groups, folds))
    if x.ndim != 2 or any(v.shape != (len(x),) for v in (y, groups, folds)):
        raise ValueError('Misaligned feature, target, group or fold array')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Expected finite numeric predictors and targets')
    if not np.issubdtype(folds.dtype, np.integer) or not 2 <= len(np.unique(folds)) <= 100:
        raise ValueError('Expected 2–100 integer folds')
    if folds.min()<0 or folds.max()>999999999:
        raise ValueError('Use nonnegative fold IDs up to nine digits')
    # GroupKFold shuffles sorted identities. Factor by first occurrence so
    # a bijective renaming, e.g. 2 -> "2", cannot change the inner splits.
    mapping = {}
    groups = np.array([mapping.setdefault(g, len(mapping)) for g in groups])
    output = np.zeros((len(y),5))
    for fold in np.unique(folds):
        tr, te = np.where(folds!=fold)[0], np.where(folds==fold)[0]
        if np.intersect1d(groups[tr],groups[te]).size:
            raise ValueError(f'Group overlap in fold {fold}')
        k = min(4, len(np.unique(groups[tr])))
        if k < 2:
            raise ValueError(f'Need at least two training groups outside fold {fold}')
        inner = np.empty((2,len(tr)))
        for i,j in splits(groups[tr], k, seed, True):
            inner[:,j] = pair(x,y,tr[i],tr[j])
        w = weight(inner, y[tr])
        a,b = pair(x,y,tr,te)
        output[te] = np.column_stack([folds[te],y[te],a,b,np.full(len(te),w)])
    if not np.isfinite(output).all() or (np.abs(output)>1e100).any():
        raise ValueError('Numeric output exceeds Foldwise range')
    return output


def run(source, assignment, destination):
    if Path(destination).exists():
        raise FileExistsError('Choose a new output path')
    with open(source,encoding='utf-8-sig',newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader,[])
        if header[:3] != ['fold','group','y'] or len(header)<4:
            raise ValueError('Use fold,group,y followed by numeric feature columns')
        raw = list(reader)
    if not raw or any(len(r)!=len(header) or not r[1].strip() for r in raw):
        raise ValueError('Empty group or invalid row width')
    original = np.array([int(r[0]) for r in raw])
    groups = np.array([r[1].strip() for r in raw])
    folds = check_assignment(assignment,original,groups)
    data = np.array([r[2:] for r in raw],dtype=float)
    output = fit_nested(data[:,1:],data[:,0],groups,folds)
    with open(destination, 'x', encoding='utf-8') as stream:
        np.savetxt(stream,output,header='fold,y,a,b,w',comments='',delimiter=',',
                   fmt=['%d']+['%.17g']*4)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('assignment')
    parser.add_argument('destination')
    args=parser.parse_args()
    run(args.source,args.assignment,args.destination)
