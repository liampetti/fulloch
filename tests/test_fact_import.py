"""Fact-import tests: parsing, preview, atomic merge, route wiring.

The import is a one-time copy of previously collected facts: bounded Markdown
in, parsed candidates + duplicates + invalid lines previewed, confirmed entries
merged atomically. The stored facts file is appended to, never overwritten.
"""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from server.dashboard import create_app
from server.lifecycle import READY, AppContext, Lifecycle
from tools import notes, notes_root
from tools.notes_storage import IMPORT_MAX_BYTES, parse_facts_markdown

TODAY = "2026-06-15"


class _StubIndex:
    def search(self, query, k=3):
        return []


@pytest.fixture
def facts_dir(tmp_path, monkeypatch):
    """Fresh notes root with index/after-write stubbed out."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(notes_root, "_override", None)
    monkeypatch.setattr(notes_root, "_migrated", False)
    base = tmp_path / "notes"
    base.mkdir()
    notes_root.set_notes_root(base, persist=False)
    monkeypatch.setattr(notes, "_after_write", lambda _path: None)
    monkeypatch.setattr(notes, "_get_index", lambda: _StubIndex())
    return base


class TestParsing:
    def test_dated_and_undated_items(self):
        parsed = parse_facts_markdown(
            "# My facts\n\n- [2024-03-01] Works at Acme\n* Prefers window seats\n",
            TODAY,
        )
        assert parsed["facts"] == [
            {"date": "2024-03-01", "text": "Works at Acme"},
            {"date": TODAY, "text": "Prefers window seats"},
        ]
        assert parsed["invalid"] == []
        assert parsed["truncated"] is False

    def test_until_marker_preserved_verbatim(self):
        parsed = parse_facts_markdown("- Allergic to peanuts [until 2027-01-01]\n", TODAY)
        assert parsed["facts"][0]["text"] == "Allergic to peanuts [until 2027-01-01]"

    def test_paragraphs_and_numbered_items_flagged_invalid(self):
        parsed = parse_facts_markdown(
            "Some prose paragraph.\n1. numbered item\n- valid fact\n",
            TODAY,
        )
        assert parsed["facts"] == [{"date": TODAY, "text": "valid fact"}]
        assert parsed["invalid"] == ["Some prose paragraph.", "1. numbered item"]

    def test_duplicates_within_import_collapse(self):
        parsed = parse_facts_markdown(
            "- Works at Acme\n-   works   at ACME  \n- Other\n",
            TODAY,
        )
        assert len(parsed["facts"]) == 2
        assert parsed["facts"][0]["text"] == "Works at Acme"

    def test_empty_list_item_invalid(self):
        parsed = parse_facts_markdown("- \n- fine\n", TODAY)
        assert parsed["invalid"] == ["-"]
        assert len(parsed["facts"]) == 1

    def test_oversized_input_truncates(self):
        markdown = "\n".join(f"- fact {i}" for i in range(2001))
        parsed = parse_facts_markdown(markdown, TODAY)
        assert parsed["truncated"] is True
        assert len(parsed["facts"]) <= 500


class TestPreviewAndMerge:
    def test_preview_duplicates_use_normalized_comparison(self, facts_dir):
        notes.remember_fact("Works at Acme")
        result = notes.preview_fact_import("-   WORKS   at ACME\n- New fact\n")
        assert len(result["duplicates"]) == 1
        assert result["facts"][0]["text"] == "WORKS   at ACME"

    def test_import_merges_only_confirmed_indices(self, facts_dir):
        result = notes.import_facts(
            "- [2024-01-01] First\n- [2024-01-02] Second\n- [2024-01-03] Third\n",
            [0, 2],
        )
        assert result["added"] == 2
        stored = (facts_dir / "fulloch_facts.md").read_text()
        assert "First" in stored and "Third" in stored
        assert "Second" not in stored

    def test_import_never_overwrites_existing_file(self, facts_dir):
        notes.remember_fact("Original fact")
        before = (facts_dir / "fulloch_facts.md").read_text()
        notes.import_facts("- Added later\n", [0])
        after = (facts_dir / "fulloch_facts.md").read_text()
        assert after.startswith(before.rstrip("\n"))
        assert "Added later" in after

    def test_import_skips_existing_duplicates(self, facts_dir):
        notes.remember_fact("Works at Acme")
        result = notes.import_facts("- works at acme\n- Brand new\n", [0, 1])
        assert result["added"] == 1
        assert result["skipped"] == 1

    def test_import_ignores_out_of_range_indices(self, facts_dir):
        result = notes.import_facts("- Only one\n", [0, 5, -1])
        assert result["added"] == 1

    def test_import_requires_valid_dates(self, facts_dir):
        # Parser only emits valid dates; a hand-built dict with a bad date is
        # still refused by the merge.
        from tools.notes_storage import merge_facts

        result = merge_facts([{"date": "not-a-date", "text": "x"}, {"date": "2024-01-01", "text": "y"}])
        assert result["added"] == 1


class TestRoutes:
    @pytest.fixture
    def client(self, facts_dir, tmp_path, monkeypatch):
        config = tmp_path / "config.yml"
        config.write_text("general: {}\n")
        assistant = SimpleNamespace(
            greeting_text="", register_turn_listener=lambda _fn: None, _history=[],
            _turn_lock=None, _turn_arbiter=SimpleNamespace(owner=None), _laya_context=None,
        )
        context = AppContext(lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(config))
        return TestClient(create_app(context=context))

    def test_preview_route(self, client):
        r = client.post("/facts/import/preview", json={"markdown": "- [2024-01-01] Hi\nparagraph\n"})
        assert r.status_code == 200
        body = r.json()
        assert body["facts"] == [{"date": "2024-01-01", "text": "Hi"}]
        assert body["invalid"] == ["paragraph"]

    def test_import_route_merges_and_returns_facts(self, client):
        r = client.post("/facts/import", json={"markdown": "- [2024-01-01] Imported\n", "confirmed": [0]})
        assert r.status_code == 200
        body = r.json()
        assert body["added"] == 1
        assert any(f["text"] == "Imported" for f in body["facts"])

    def test_import_route_rejects_oversized_markdown(self, client):
        big = "- " + "x" * IMPORT_MAX_BYTES
        r = client.post("/facts/import/preview", json={"markdown": big})
        assert r.status_code == 413

    def test_import_route_unconfirmed_adds_nothing(self, client):
        r = client.post("/facts/import", json={"markdown": "- Fact\n", "confirmed": []})
        assert r.status_code == 200
        assert r.json()["added"] == 0
        assert client.get("/facts").json()["facts"] == []

    def test_facts_routes_report_prompt_block_capacity(self, client):
        # The example config (used by the suite) sets no facts block: the
        # default 1600-char cap applies and an empty list never warns.
        assert client.get("/facts").json()["capacity"] == {
            "used": 0, "max": notes.FACTS_BLOCK_MAX_CHARS, "warn": False, "full": False,
        }
        body = client.post("/facts", json={"text": "A fact"}).json()
        assert body["capacity"]["used"] > 0
        assert not body["capacity"]["warn"]
        # Deleting brings the list back to empty capacity.
        assert client.delete("/facts/0").json()["capacity"]["used"] == 0
        # Import commits carry the same payload as the plain routes.
        body = client.post("/facts/import", json={"markdown": "- Imported\n", "confirmed": [0]}).json()
        assert body["added"] == 1
        assert body["capacity"]["used"] > 0
