"""Exercise the report without access to a network."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright

root=Path(__file__).resolve().parent
with sync_playwright() as api:
    browser=api.chromium.launch(executable_path='/usr/bin/chromium',headless=True)
    for width in (360,1280):
        page=browser.new_page(viewport={'width':width,'height':900},offline=True)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.set_content((root/'report.html').read_text())
        for m in ['raw','native','head','ridge']:
            page.select_option('#mode',m)
            assert page.locator('svg circle').count()==12
            assert page.locator('#slope div').count()==4
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        for k in json.loads((root/'transfer.json').read_text())['slices']:
            page.select_option('#slice',k)
            assert page.locator('#bars .line').count()==4
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        for s in ['val','test']:
            data=json.loads((root/f'bravo_{s}.json').read_text())
            page.select_option('#stage',s)
            assert page.locator('#allocation .line').count()==len(data['methods'])
            assert str(data['unseen']) in page.inner_text('#decision')
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        assert not errors and 'undefined' not in page.inner_text('body')
        print('Passed offline Chromium',width,'px, 4 methods, 8 retrieval slices and 2 BRAVO partitions.')
        page.close()
    browser.close()
