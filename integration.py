"""Browser-to-Python-to-browser check, with an outer-label perturbation test."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
from playwright.sync_api import sync_playwright

from blend.study.transfer import data
from nested import check_assignment, fit_nested, run


def verify(cache, tmp, browser):
    x,y,g=data('airfoil',cache)
    page=browser.new_page(offline=True)
    page.set_content(Path('splitcheck/index.html').read_text())
    table=Path('splitcheck/example.csv')
    rows=list(csv.DictReader(table.read_text().splitlines()))
    initial=np.array([int(r['fold']) for r in rows])
    np.testing.assert_array_equal(g,[int(r['group']) for r in rows])
    source=tmp/'source.csv'
    np.savetxt(source,np.column_stack([initial,g,y,x]),delimiter=',',comments='',
               header='fold,group,y,freq,angle,chord,velocity,thickness',
               fmt=['%d','%d']+['%.17g']*6)
    page.set_input_files('#file',str(table))
    page.get_by_text('1503 / 1503 行',exact=True).wait_for(timeout=3000)
    with page.expect_download() as event:
        page.click('#download')
    assignment=event.value.path()
    dest=tmp/'pred.csv'
    results=run(source,assignment,dest)
    folds=results[:,0].astype(int)
    print('Airfoil',len(y),'rows',len(set(g)),'groups',len(set(folds)),'folds')
    relabelled=fit_nested(x,y,1000-g,folds)
    np.testing.assert_allclose(results,relabelled,atol=1e-10,rtol=0)
    print('Renaming text groups with reversed numeric IDs leaves predictions unchanged')
    changed=y.copy()
    changed[folds==0]+=100
    alt=fit_nested(x,changed,g,folds)
    np.testing.assert_allclose(results[folds==0,2:],alt[folds==0,2:],atol=1e-10,rtol=0)
    assert (np.abs(results[folds!=0,2:]-alt[folds!=0,2:])>1e-4).any()
    print('Perturbing outer fold 0 labels by +100 leaves its predictions and weights unchanged')
    for mode in ('order','overlap','truncate','flags'):
        corrupted=list(csv.reader(assignment.read_text().splitlines()))
        if mode=='order':
            corrupted[1],corrupted[2]=corrupted[2],corrupted[1]
        elif mode=='overlap':
            corrupted[1][-1]=str((int(corrupted[1][-1])+1)%5)
        elif mode=='flags':
            corrupted[1][2]='0'
        else:
            corrupted.pop()
        path=tmp/'bad.csv'
        with path.open('w',newline='') as f:
            csv.writer(f).writerows(corrupted)
        try:
            check_assignment(path,initial,g)
        except ValueError:
            continue
        raise AssertionError(mode)
    print('Rejected reordered rows, overlap, truncated assignment and incorrect exposure flag')
    page.close()
    page=browser.new_page(offline=True)
    page.set_content(Path('blend/index.html').read_text())
    page.set_input_files('#file',str(dest))
    page.get_by_text('RMSE · 外部权重',exact=True).wait_for(timeout=3000)
    with page.expect_download() as event:
        page.click('#save')
    report=json.loads(event.value.path().read_text())
    assert report['n']==len(y) and report['mode']=='provided'
    _,_,a,b,w=results.T
    for name,pred in dict(A=a,B=b,equal=(a+b)/2,blend=w*a+(1-w)*b).items():
        np.testing.assert_allclose(report['scores'][name],np.sqrt(np.mean((pred-y)**2)),rtol=0,atol=1e-10)
    print('All four browser scores match Python within 1e-10')
    print({k:round(v,6) for k,v in report['scores'].items()})
    page.close()


if __name__=='__main__':
    cache=Path(sys.argv[1]) if len(sys.argv)>1 else Path('blend/study/.cache')
    cache.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory() as tmp, sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/usr/bin/chromium')
        verify(cache,Path(tmp),browser)
        browser.close()
