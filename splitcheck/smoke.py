from pathlib import Path
import csv
import json
from playwright.sync_api import sync_playwright

def get(page,selector):
    with page.expect_download(timeout=3000) as event:
        page.click(selector)
    return event.value.path().read_text()

with sync_playwright() as p:
    browser=p.chromium.launch(executable_path='/usr/bin/chromium')
    for width in (360, 820, 1240):
        page=browser.new_page(viewport={'width':width,'height':940},offline=True)
        errors=[]
        page.on('pageerror',lambda e: errors.append(str(e)))
        page.on('request',lambda r: errors.append(r.url) if r.url.startswith('http') else None)
        page.set_content(Path('index.html').read_text())
        assert '33.33%' in page.inner_text('#report')
        page.set_input_files('#file','example.csv')
        page.get_by_text('1503 / 1503 行',exact=True).wait_for(timeout=3000)
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        summary=json.loads(get(page,'#json'))
        assert summary['shared']==106 and summary['exposed']==1503
        output=list(csv.DictReader(get(page,'#download').splitlines()))
        groups=list(csv.DictReader(Path('example.csv').read_text().splitlines()))
        assert len(groups)==len(output)
        after='fold,group\n'+''.join(f"{o['group_fold']},{g['group']}\n" for o,g in zip(output,groups))
        page.fill('#input',after)
        assert page.locator('#download').is_hidden()
        page.click('#run')
        assert json.loads(get(page,'#json'))['exposed']==0
        page.fill('#input','fold,group\n0,x\n1,x')
        page.click('#run')
        assert page.locator('#download').is_hidden()
        assert page.locator('#json').is_visible()
        page.fill('#input','broken')
        page.click('#run')
        assert page.locator('#json').is_hidden()
        page.click('#reset')
        assert '33.33%' in page.inner_text('#report')
        assert not errors, errors
        print(width,'offline, CSV, JSON, round trip, layout, invalid input, impossible split, reset OK')
        page.close()
    browser.close()
