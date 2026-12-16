"""Optional offline browser smoke tests, with no calls to public URLs."""
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
with sync_playwright() as api:
    browser = api.chromium.launch(executable_path='/usr/bin/chromium',headless=True)
    for width in [390,1280]:
        p = browser.new_page(viewport={'width':width,'height':920},offline=True)
        errors = []
        p.on('pageerror',lambda e:errors.append(str(e)))
        p.set_content((ROOT/'report.html').read_text())
        for key, value in [('assignment','69.2%'),('both_top1','5.5%'),('rows_top1','22.4%'),('rows_top5','49.6%')]:
            p.locator(f'[data-key={key}]').click()
            assert p.locator('.cell').count()==10
            assert p.locator('.primary strong').inner_text()==value
            assert p.evaluate('document.documentElement.scrollWidth <= innerWidth')
        p.locator('[data-key=assignment]').click()
        assert p.locator('#count').inner_text()=='1 / 768'
        p.locator('#reveal').click()
        assert p.locator('#answer').inner_text().endswith('46')
        for kind in ['add','multiply','subtract']:
            p.locator('#family').select_option(kind)
            assert p.locator('#count').inner_text()=='1 / 256'
            p.locator('#prev').click()
            assert p.locator('#count').inner_text()=='256 / 256'
            p.locator('#reveal').click()
            assert p.locator('#a').inner_text()!=p.locator('#b').inner_text()
            p.locator('#next').click()
            assert not p.locator('#answer').inner_text()
        assert not errors
        print('Verified four metrics, all three filters, wraparound, reveal and reset at',width,'px')
        p.close()
    browser.close()
