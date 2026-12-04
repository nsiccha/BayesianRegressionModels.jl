#!/usr/bin/env python3
"""Check both sort directions on the synthetic card exported by the Julia check.

kb-playwright-python web-macro/validate_example_markdown_browser.py <output-dir>
"""
from pathlib import Path
import shutil
import sys

from playwright.sync_api import sync_playwright

output = Path(sys.argv[1]).resolve()
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(
        executable_path=shutil.which("google-chrome") or shutil.which("chromium"),
        headless=True, args=["--no-sandbox"])
    try:
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto((output / "index.html").as_uri())
        table = page.locator(".brm-example-card table")
        assert table.count() == 1
        headers = table.locator("thead th")
        assert headers.nth(1).get_attribute("onclick") is None
        for direction, expected in (("ascending", ["Alpha", "Beta"]),
                                    ("descending", ["Beta", "Alpha"])):
            headers.nth(2).click()
            rows = table.locator("tbody tr").evaluate_all(
                "rows => rows.map(r => Array.from(r.cells).map(c => c.textContent))")
            assert [r[0] for r in rows if len(r) > 1] == expected, rows
            labels = [r[0] for r in rows]
            for name in ("Alpha", "Beta"):
                assert labels[labels.index(name) + 1] == name.lower() + " detail", labels
            assert labels.count("extra full row") == 1
            assert headers.nth(2).get_attribute("aria-sort") == direction
        assert not errors, errors
        (output / "sorted.html").write_text(page.content())
    finally:
        browser.close()
print("EXAMPLE_MARKDOWN_BROWSER_COMPLETE")
