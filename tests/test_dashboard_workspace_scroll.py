"""The dashboard workspaces must remain scrollable on short screens."""

from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parents[1] / "server" / "static"


@pytest.mark.parametrize("workspace", ["facts", "entities", "obsidian", "satellites"])
def test_workspace_scrolls_to_bottom(workspace):
    with playwright.sync_playwright() as runtime:
        try:
            browser = runtime.chromium.launch(timeout=10_000)
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Playwright Chromium is not installed")
            raise
        page = browser.new_page(viewport={"width": 390, "height": 500}, java_script_enabled=False)
        html = (ROOT / "index.html").read_text()
        css = (ROOT / "css/index.css").read_text()
        html = html.replace('<link rel="stylesheet" href="/static/css/index.css">', f"<style>{css}</style>")
        page.set_content(html, timeout=10_000)
        result = page.evaluate("""workspace => {
          document.querySelectorAll('.view').forEach(view => { view.hidden = view.id !== workspace; });
          const view = document.getElementById(workspace);
          const content = workspace === 'satellites' ? document.getElementById('satellites-stage') : view;
          const marker = document.createElement('div');
          marker.style.height = '1200px';
          marker.style.flexShrink = '0';
          content.appendChild(marker);
          view.scrollTo({top: view.scrollHeight, behavior: 'instant'});
          return {scrollTop: view.scrollTop, bottom: marker.getBoundingClientRect().bottom,
                  viewBottom: view.getBoundingClientRect().bottom};
        }""", workspace)
        assert result["scrollTop"] > 0
        assert result["bottom"] <= result["viewBottom"] + 1
        browser.close()
