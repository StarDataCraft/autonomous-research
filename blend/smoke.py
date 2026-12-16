"""Exercise offline workflows in Chromium from the blend directory."""
from playwright.sync_api import sync_playwright
from pathlib import Path
import json
import csv
import math


def download(page, button):
    with page.expect_download() as event:
        page.click(button)
    return event.value.path().read_text()


with sync_playwright() as p:
    browser=p.chromium.launch(executable_path='/usr/bin/chromium')
    for width in (375,1280):
        page=browser.new_page(viewport={'width':width,'height':900},offline=True)
        errors=[]
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: errors.append(r.url) if r.url.startswith('http') else None)
        page.set_content(Path('index.html').read_text())
        assert page.locator('strong').count()==1
        assert '比等权平均高' in page.inner_text('#versusEqual')
        page.set_input_files('#file','sample.csv')
        page.locator('strong').filter(has_text='54.957').wait_for(timeout=3000)
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        result=json.loads(download(page,'#save'))
        assert result['n']==442 and result['mode']=='refit'
        page.set_input_files('#file','study/yacht.csv')
        page.get_by_text('RMSE · 外部权重',exact=True).wait_for(timeout=3000)
        page.click('#result summary')
        assert page.locator('tbody tr').count()==5
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        result=json.loads(download(page,'#save'))
        assert result['mode']=='provided' and result['n']==308
        records=list(csv.DictReader(download(page,'#pred').splitlines()))
        assert len(records)==308
        rmse=math.sqrt(sum(float(r['residual'])**2 for r in records)/len(records))
        assert abs(rmse-result['scores']['blend'])<1e-10
        page.fill('#data','bad')
        page.click('#run')
        assert page.locator('#save').is_hidden() and page.locator('#pred').is_hidden()
        page.click('#demo')
        assert page.locator('#save').is_visible() and page.locator('#pred').is_visible()
        assert not errors, errors
        print(width,'offline, two schemas, layout, fold table, both exports, invalidation, reset OK')
        page.close()
    browser.close()
