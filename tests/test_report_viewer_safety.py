"""Existing saved reports remain readable and safe in the document viewer."""

from bs4 import BeautifulSoup

from server.routes_chat import _render_markdown_document


def test_report_viewer_preserves_tables_and_citations():
    html = _render_markdown_document(
        "| Team [1] | Driver |\n| --- | --- |\n| Example | Avery |\n"
    )
    table = BeautifulSoup(html, "html.parser").find("table")
    assert table is not None
    assert "Team [1]" in table.get_text(" ", strip=True)
    assert "Avery" in table.get_text(" ", strip=True)


def test_report_viewer_removes_active_content():
    html = _render_markdown_document(
        '<script>alert(1)</script><a href="javascript:alert(1)" onclick="alert(2)">link</a>'
    )
    soup = BeautifulSoup(html, "html.parser")
    assert soup.find("script") is None
    assert soup.find("a").get("href") is None
    assert soup.find("a").get("onclick") is None
