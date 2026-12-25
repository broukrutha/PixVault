"""Drives the real page in a browser. Skipped when Playwright is not installed."""

import json
import os
import threading
import time

import pytest

sync_api = pytest.importorskip("playwright.sync_api")
import uvicorn

from pixvault import seal
from pixvault.api import create_app

pytestmark = pytest.mark.browser
PORT = 5917
SITE = f"http://localhost:{PORT}/"


@pytest.fixture(scope="module")
def browser():
    server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=PORT, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    with sync_api.sync_playwright() as p:
        # CHROMIUM_PATH points at an existing browser when Playwright's own copy is not installed.
        chrome = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
        yield chrome
        chrome.close()
    server.should_exit = True
    thread.join(5)


@pytest.fixture
def page(browser):
    context = browser.new_context(viewport={"width": 375, "height": 760})
    page = context.new_page()
    page.problems = []
    page.on("pageerror", lambda e: page.problems.append(str(e)))
    page.on("console", lambda m: page.problems.append(m.text) if m.type == "error" and "422" not in m.text else None)
    page.on("request", lambda r: page.problems.append("outside request: " + r.url) if not r.url.startswith((SITE, "blob:", "data:")) else None)
    yield page
    context.close()
    assert page.problems == []


@pytest.mark.parametrize("name", ["home", "protect", "check", "takedown", "how"])
def test_pages_fit_a_phone_and_stay_offline(page, name):
    ready(page, name)
    assert page.locator("h1:visible").count() == 1
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def ready(page, name):
    page.goto(SITE + "#/" + name)
    page.wait_for_selector("[data-version]:not(:empty)", state="attached")


def test_quick_clicks_end_on_the_last_page(page):
    ready(page, "home")
    for name in ("check", "how", "takedown"):
        page.click(f"nav a[href='#/{name}']")
    page.wait_for_selector("#page-takedown:visible")
    page.wait_for_function("() => getComputedStyle(document.getElementById('wipe')).visibility === 'hidden'")
    assert page.locator("h1:visible").inner_text().startswith("Get a fake")
    page.go_back()
    page.go_back()
    page.go_back()
    page.wait_for_selector("#page-home:visible")
    assert page.locator("#scene #face").count() == 1


def test_home_hands_a_photo_to_protect(page, portrait, tmp_path):
    portrait.save(tmp_path / "me.jpg")
    # The answer is made up here, so this test does not need the face models.
    page.route("**/api/inspect", lambda r: r.fulfill(json={"faces": [[0.3, 0.1, 0.6, 0.4]], "metadata": [], "location": False}))
    ready(page, "home")
    page.set_input_files("#h-drop input", str(tmp_path / "me.jpg"))
    page.wait_for_selector(".face:visible")
    assert "1 face found" in page.inner_text("#p-found")


def test_everything_is_readable_with_motion_off(browser):
    context = browser.new_context(viewport={"width": 1280, "height": 800}, reduced_motion="reduce")
    page = context.new_page()
    ready(page, "home")
    page.wait_for_timeout(300)
    hidden = page.evaluate("() => [...document.querySelectorAll('#page-home :is(h1, h2, p, a, strong)')].filter((n) => n.textContent.trim() && !n.closest('.cue, [hidden]') && n.offsetParent && getComputedStyle(n).opacity !== '1').length")
    assert hidden == 0
    context.close()


def test_an_edit_leads_to_a_removal_request(page, portrait, tmp_path):
    edited = portrait.copy()
    edited.paste((250, 220, 0), (380, 40, 480, 140))
    edited.save(tmp_path / "copy.jpg", quality=75)

    ready(page, "check")
    page.click("#c-start")
    assert "Add the copy" in page.inner_text("#c-copy-error")
    page.set_input_files("#c-copy", str(tmp_path / "copy.jpg"))
    # Checking against a seal keeps this test free of the face models.
    (tmp_path / "original.seal.json").write_text(json.dumps(seal.create(portrait, {}, [])))
    page.set_input_files("#c-ref", str(tmp_path / "original.seal.json"))
    page.wait_for_selector("#c-rosette path", state="attached")  # the seal draws its own pattern
    page.click("#c-start")
    page.wait_for_selector("#c-result:visible")
    assert "Edited" in page.inner_text("#c-verdict")
    assert page.locator(".region").count() == 1

    page.click("#c-takedown")
    page.click("#t-start")
    page.wait_for_selector("#t-summary:visible")
    assert page.locator("#t-summary a").count() == 5
    for field, value in {"name": "A. Person", "email": "a@example.com", "platform": "Example", "links": "https://example.com/1"}.items():
        page.fill(f"#t-{field}", value)
    page.check("#t-confirmed")
    page.click("#t-start")
    page.wait_for_selector("#t-result:visible")
    letter = page.input_value("#t-text")
    assert "Signed: A. Person" in letter and "part of the picture was changed" in letter
