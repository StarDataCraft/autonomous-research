from playwright.sync_api import sync_playwright
from pathlib import Path
import json
with sync_playwright() as p:
    b=p.chromium.launch(executable_path='/usr/bin/chromium')
    for width in (375,1280):
        page=b.new_page(viewport={'width':width,'height':900},offline=True)
        page.set_content(Path('index.html').read_text())
        assert page.locator('strong').count()==1
        page.set_input_files('#file','sample.csv')
        page.get_by_text('54.957',exact=True).wait_for(timeout=3000)
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        with page.expect_download() as download:
            page.click('#save')
        assert json.loads(download.value.path().read_text())['n']==442
        page.fill('#data','bad')
        page.click('#run')
        assert page.locator('#save').is_hidden()
        page.click('#demo')
        assert page.locator('#save').is_visible()
        print(width,'offline, import, layout, export, invalidation, reset OK')
    b.close()
