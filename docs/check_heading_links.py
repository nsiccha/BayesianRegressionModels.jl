"""Check fragment navigation on the rendered model syntax page in Chromium."""

import os
import sys

from playwright.sync_api import sync_playwright


def check_heading(page, heading, action):
    # VitePress schedules outline navigation on the next animation frame.
    top, margin = page.locator(f"h2#{heading}").evaluate("""async element => {
        await document.fonts.ready
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
        return [element.getBoundingClientRect().top, parseFloat(getComputedStyle(element).scrollMarginTop)]
    }""")
    print(page.viewport_size["width"], action, heading, top, "expected", margin)
    assert page.url.endswith("#" + heading)
    assert abs(top - margin) <= 1, (heading, top, margin)


def check_links(browser, url, width, theme):
    headings = ("Reusable-components", "Drawing-new-subjects-in-a-compiled-reader")
    for direct, outline in (headings, headings[::-1]):
        # A fresh visit scrolls to the fragment before the comparisons become tabs.
        page = browser.new_page(viewport={"width": width, "height": 1200}, color_scheme=theme)
        try:
            page.goto(f"{url}#{direct}")
            page.locator(".backend-comparison__tab").first.wait_for()
            check_heading(page, direct, "direct")

            menu = page.locator(".VPLocalNavOutlineDropdown > button")
            if menu.is_visible():
                menu.click()
            link = page.locator(f'a.outline-link[href="#{outline}"]:visible')
            # Click on the title text, even when the link spans the entire row.
            link.click(position={"x": 12, "y": link.bounding_box()["height"] / 2})
            page.locator(".VPLocalNavOutlineDropdown .items").wait_for(state="hidden", timeout=3000)
            check_heading(page, outline, "outline")
        finally:
            page.close()


if __name__ == "__main__":
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
        try:
            for theme in ("light", "dark"):
                print(theme)
                for width in (1400, 980):
                    check_links(browser, sys.argv[1], width, theme)
        finally:
            browser.close()
