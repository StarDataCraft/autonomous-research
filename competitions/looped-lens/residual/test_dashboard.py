from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path='/usr/bin/chromium',headless=True)
    for width in [360,1280]:
        page = browser.new_page(viewport=dict(width=width,height=900),offline=True)
        errors = []
        page.on('pageerror',lambda err:errors.append(str(err)))
        page.set_content(Path('report.html').read_text())
        for key,n,expected in [('transfer',11,'49.5%'),('audit',7,'63.4%'),('lexical',5,'61.4%'),('test',4,'56.6%')]:
            page.locator(f'[data-set={key}]').click()
            for mode in ['coverage','primary']:
                page.locator('#metric').select_option(mode)
                assert page.locator('#chart .line').count()==n
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                assert 'undefined' not in page.locator('body').inner_text()
                if mode=='primary':
                    assert page.locator('#stat strong').nth(1).inner_text()==expected
        for mode in ['both_top1','rows_top1','assignment']:
            page.locator('#mode').select_option(mode)
            assert page.locator('#probe .line').count()==10
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        assert not errors,errors
        print('Offline Chromium at',width,'px passed all datasets, both metrics and all probe views.')
        page.close()
    browser.close()
