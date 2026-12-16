"""Optional browser smoke test. Run from this folder with Playwright and Chromium."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json
results=json.loads(Path('matched.json').read_text())
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True)
    for width in [390,1280]:
        page=browser.new_page(viewport={'width':width,'height':900},offline=True)
        errors=[]
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.set_content(Path("report.html").read_text())
        for split in ['test','val','test']:
            page.locator(f'label[for="{split}"]').click()
            assert page.locator(f'section.{split}').is_visible()
            assert page.locator("section:visible").count()==1
            assert page.locator("section:visible tbody tr").count()==9
            assert page.locator('section:visible b.num').all_text_contents()==[f'{v:.2%}' for v in results[split]['macro'].values()]
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.locator('summary').click()
        assert page.get_by_text('12, 24, 34',exact=False).is_visible()
        assert not errors
        print("Passed offline split changes, percentages, counts, page width and schedule details at",width,"px")
        page.close()
    browser.close()
