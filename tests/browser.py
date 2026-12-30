"""Optional browser check against the published dataset. Requires Playwright with Chromium."""

import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright


def check(browser, url):
    errors = []
    page = browser.new_page(viewport={"width": 1360, "height": 940})
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    expect(page.locator("#name")).to_have_text("Goal #0001")
    expect(page.locator("#objects")).to_have_attribute("visibility", "visible")
    page.click("#forward")
    expect(page.locator("#step")).to_have_text("1 / 55")
    page.click("#play")
    page.wait_for_function('Number(document.querySelector("#scrub").value) >= 14')
    page.click("#play")
    if os.environ.get("SCREENSHOTS"):
        output = Path(os.environ["SCREENSHOTS"])
        output.mkdir(exist_ok=True, parents=True)
        page.screenshot(path=output / "desktop.png")
        for tick in (0, 19, 55):
            page.locator("#scrub").fill(str(tick))
            page.locator("#scene").screenshot(path=output / f"step-{tick}.png")
    page.click("#reset")
    expect(page.locator("#step")).to_have_text("0 / 55")
    page.click("#next")
    expect(page.locator("#name")).to_have_text("Goal #0002")
    page.click("#prev")
    page.click("#newer")
    expect(page.locator(".row").first).to_contain_text("#0051")
    page.click("#older")
    page.click('[data-value="failure"]')
    expect(page.locator(".row")).to_have_count(4)
    page.select_option("#suite", "all")
    expect(page.locator(".row")).to_have_count(5)
    page.select_option("#suite", "grid")
    expect(page.locator(".row")).to_have_count(1)
    expect(page.locator("#name")).to_have_text("Goal #0518")
    assert page.url.endswith("#grid-52-15263/518")
    page.reload()
    expect(page.locator("#result")).to_have_text("Failure")
    page.fill("#find", "299")
    expect(page.locator(".row")).to_have_count(9)
    page.fill("#find", "")
    page.click('[data-value="success"]')
    page.select_option("#order", "long")
    expect(page.locator("#step")).to_have_text("0 / 80")
    page.select_option("#length", "35")
    expect(page.locator("#step")).to_have_text("0 / 35")
    page.select_option("#speed", "4")
    page.click("#play")
    expect(page.locator("#step")).to_have_text("35 / 35")
    assert page.get_attribute("#plan", "points") == " ".join(
        page.get_attribute("#travelled", "points").split()[:-1]
    )
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(url + "#test0-53-72100/266")
    page.evaluate("window.scrollTo(0, 0)")
    expect(page.locator("#name")).to_have_text("Goal #0266")
    expect(page.locator("#result")).to_have_text("Failure")
    if os.environ.get("SCREENSHOTS"):
        page.screenshot(path=output / "mobile.png", full_page=True)
    for width in [320, 390, 768, 1024]:
        page.set_viewport_size({"width": width, "height": 800})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.fill("#find", "99999")
    expect(page.locator("#play")).to_be_disabled()
    page.fill("#find", "1")
    page.select_option("#length", "")
    expect(page.locator("#objects")).to_have_attribute("visibility", "visible")
    page.keyboard.press("Tab")
    page.locator("h1").click()
    page.keyboard.press("ArrowRight")
    expect(page.locator("#step")).to_have_text("1 / 55")
    page.keyboard.press("r")
    expect(page.locator("#step")).to_have_text("0 / 55")
    page.goto(url + "#how-we-used-ai")
    page.reload()
    expect(page.locator("#objects")).to_have_attribute("visibility", "visible")
    expect(page.locator("#how-we-used-ai")).to_be_in_viewport()
    expect(page).to_have_url(url + "#how-we-used-ai")
    assert not errors, errors
    page.close()


if __name__ == "__main__":
    docs = Path(__file__).resolve().parents[1] / "docs"
    with ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=docs)
    ) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as p:
                chromium = p.chromium.launch()
                check(chromium, f"http://127.0.0.1:{server.server_port}/")
                chromium.close()
        finally:
            server.shutdown()
