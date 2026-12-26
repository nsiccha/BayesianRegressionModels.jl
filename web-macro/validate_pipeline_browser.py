"""Check the running macro app, including the default fit and preset buttons.

Start the app with its web-macro/app project, then run
    python web-macro/validate_pipeline_browser.py http://127.0.0.1:8121/
with Playwright and Chromium.
"""
import shutil
import sys
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import expect, sync_playwright


with sync_playwright() as playwright:
    browser = playwright.chromium.launch(
        executable_path=shutil.which("google-chrome") or shutil.which("chromium"),
        headless=True)
    try:
        page = browser.new_page()
        page.goto(sys.argv[1], timeout=180_000)
        form = page.locator("#brm-macro-form")
        output = page.locator("#brm-macro-output")
        # The default stage polls until both constrained draws and the
        # Pathfinder fit have been prepared. A cold Stan build can take minutes.
        output.locator("h3", has_text="StanFit (Pathfinder)").wait_for(timeout=900_000)
        expect(output.locator("h3", has_text="StanGenerate")).to_be_visible()

        # A preset used to fetch Parse, the first tab, even from Transform.
        form.get_by_role("button", name="2. Transform", exact=True).click()
        transform = output.locator("h3", has_text="2. parse!")
        transform.wait_for(timeout=120_000)
        preset = form.get_by_role("button", name="Poisson", exact=True)
        formula = preset.get_attribute("data-formula")
        assert formula and "Poisson" in formula
        editor = form.locator("textarea[name=formula]")
        assert editor.input_value() != formula
        with page.expect_request(lambda r: "/stage/" in urlsplit(r.url).path) as sent:
            preset.click()
        url = urlsplit(sent.value.url)
        assert url.path.rstrip("/").endswith("/stage/transform"), url.path
        submitted, = parse_qs(url.query)["formula"]
        assert submitted.replace("\r\n", "\n") == formula
        expect(editor).to_have_value(formula)
        # The old result has the same heading. Wait for the new AST first.
        expect(output.locator("pre", has_text="Poisson").first).to_be_visible(timeout=120_000)
        expect(transform).to_be_visible()
        expect(form.locator(".tab-row a.contrast")).to_have_text("2. Transform")
        print("PIPELINE_BROWSER_ACCEPTANCE_COMPLETE")
    finally:
        browser.close()
