"""Tests for the markdown notes tool module.

The fixture redirects the shared notes root to a fresh temporary directory and
stubs index work. Transport tests patch the owning Obsidian transport module.
"""

import queue
from pathlib import Path

import pytest

from tools import notes, notes_obsidian, notes_root  # noqa: E402


class _StubHit:
    """Minimal stand-in for a NotesIndex Chunk in semantic-search results."""

    def __init__(self, file):
        self.file = file


class _StubIndex:
    """Fake embedding index: returns whatever (score, hit) pairs it's given."""

    def __init__(self, results=None):
        self._results = results or []

    def search(self, query, k=3):
        return self._results[:k]


@pytest.fixture
def notes_dir(tmp_path, monkeypatch):
    """Point the notes module at a fresh tmp directory.

    `_after_write` and `_get_index` are stubbed so these tests don't trigger
    the real sentence-transformers model load — the indexing hook is exercised
    by test_notes_index.py. The default stub index returns no hits; tests that
    exercise the semantic fallback re-patch `_get_index` with seeded results.

    `monkeypatch.chdir(tmp_path)` keeps the `persist=False` write (and any
    later `set_notes_root` call) out of the project's real `data/` dir;
    resetting `_override`/`_migrated` first means a leaked state from a prior
    test can't survive into this one.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(notes_root, "_override", None)
    monkeypatch.setattr(notes_root, "_migrated", False)
    base = tmp_path / "notes"
    base.mkdir()
    notes_root.set_notes_root(base, persist=False)
    monkeypatch.setattr(notes, "DAILY_SUBDIR", "daily")
    monkeypatch.setattr(notes, "_after_write", lambda _path: None)
    monkeypatch.setattr(notes, "_get_index", lambda: _StubIndex())
    (base / "daily").mkdir()
    return base


def test_insert_at_obsidian_cursor_queues_explicit_text(monkeypatch):
    commands = queue.Queue()
    monkeypatch.setattr(notes_obsidian, "_command_queue", commands)
    monkeypatch.setitem(notes.config, "obsidian", {"allow_edit_delete": True})

    assert notes.insert_at_obsidian_cursor("## Daily tasks") == (
        "Sent that text to the cursor in your active Obsidian note."
    )
    assert commands.get_nowait() == {"type": "insert", "text": "## Daily tasks"}


def test_notes_index_is_persisted_in_project_data_not_beside_vault(tmp_path, monkeypatch):
    import tools.notes_index as notes_index

    monkeypatch.chdir(tmp_path)
    vault = tmp_path / "vault"
    vault.mkdir()
    captured = {}

    class FakeIndex:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(notes, "_indexes", {})
    monkeypatch.setattr(notes_index, "NotesIndex", FakeIndex)
    monkeypatch.setattr(notes_root, "get_notes_root", lambda: vault)

    notes._get_index()

    assert captured["notes_root"] == vault
    # Each vault keeps its own .npy/.json pair under data/notes_index/<digest>/.
    index_path = captured["index_path"]
    assert index_path.parent.parent == Path("data/notes_index")
    assert index_path.stem == "notes_index"


def test_rename_active_obsidian_note_requires_a_connected_plugin(monkeypatch):
    monkeypatch.setattr(notes_obsidian, "_command_queue", None)
    monkeypatch.setitem(notes.config, "obsidian", {"allow_edit_delete": True})

    assert notes.rename_active_obsidian_note("Daily tasks") == (
        "Obsidian isn't connected, so I can't rename its active note."
    )


def test_replace_selected_obsidian_text_queues_replacement(monkeypatch):
    commands = queue.Queue()
    monkeypatch.setattr(notes_obsidian, "_command_queue", commands)
    monkeypatch.setitem(notes.config, "obsidian", {"allow_edit_delete": True})

    assert notes.replace_selected_obsidian_text("Project notes") == (
        "Sent a request to replace the selected text in Obsidian."
    )
    assert commands.get_nowait() == {"type": "replace_selection", "text": "Project notes"}


def test_replace_selected_obsidian_text_is_disabled_by_default(monkeypatch):
    monkeypatch.setattr(notes_obsidian, "_command_queue", queue.Queue())
    monkeypatch.setitem(notes.config, "obsidian", {"allow_edit_delete": False})

    assert notes.replace_selected_obsidian_text("Project notes") == (
        "Obsidian editing is disabled in the dashboard for safety."
    )


class TestSlugify:
    def test_lowercases_and_hyphenates(self):
        assert notes._slugify("My Boiler Note") == "my-boiler-note"

    def test_strips_punctuation(self):
        assert notes._slugify("Shopping list!! (urgent)") == "shopping-list-urgent"

    def test_collapses_whitespace(self):
        assert notes._slugify("  multiple   spaces  ") == "multiple-spaces"

    def test_empty_falls_back(self):
        assert notes._slugify("") == "note"
        assert notes._slugify("!!!") == "note"


class TestWriteRead:
    def test_write_creates_file_with_title_header(self, notes_dir):
        result = notes.write_note("Shopping", "buy milk")
        assert "Saved" in result
        path = notes_dir / "shopping.md"
        assert path.exists()
        body = path.read_text()
        assert body.startswith("# Shopping")
        assert "buy milk" in body

    def test_write_appends_when_note_exists(self, notes_dir):
        notes.write_note("Shopping", "buy milk")
        result = notes.write_note("Shopping", "buy bread")
        assert "Added" in result
        # Both the original and the new content are present
        body = (notes_dir / "shopping.md").read_text()
        assert "buy milk" in body
        assert "buy bread" in body

    def test_read_finds_by_exact_title(self, notes_dir):
        notes.write_note("Boiler", "Vaillant ecoTEC")
        result = notes.read_note("Boiler")
        assert "Vaillant ecoTEC" in result
        # Markdown header is stripped for spoken output
        assert "#" not in result
        assert result.artifact == {
            "type": "note",
            "title": "boiler",
            "excerpt": "Vaillant ecoTEC",
            "truncated": False,
            "path": "boiler.md",
        }

    def test_read_does_not_repeat_title(self, notes_dir):
        # The leading `# <title>` header duplicates the spoken `Note '<title>':`
        # prefix, so it should be stripped — the title is spoken exactly once.
        notes.write_note("Sydney to Perth route", "The drive takes four days.")
        result = notes.read_note("Sydney to Perth route")
        assert "The drive takes four days." in result
        assert result.lower().count("sydney to perth route") == 1

    def test_read_keeps_a_non_title_first_heading(self, notes_dir):
        # A first heading that isn't the title carries content — don't drop it.
        notes.write_note("Recipes", "# Carbonara\n\nEggs and pancetta.")
        result = notes.read_note("Recipes")
        assert "Carbonara" in result
        assert "Eggs and pancetta." in result

    def test_read_fuzzy_match_on_substring(self, notes_dir):
        notes.write_note("Vaillant Boiler Notes", "service due July")
        result = notes.read_note("boiler")
        assert "service due July" in result

    def test_read_missing_note(self, notes_dir):
        result = notes.read_note("nonexistent")
        assert "couldn't find" in result.lower()

    def test_read_falls_back_to_semantic_on_topic_query(self, notes_dir, monkeypatch):
        # Title shares no literal overlap with the query, so _find_note misses
        # and the semantic index resolves it instead.
        notes.write_note(
            "climate-living-advice-australia",
            "Tasmania is the top pick for future climate resilience.",
        )
        monkeypatch.setattr(
            notes,
            "_get_index",
            lambda: _StubIndex([(0.62, _StubHit("climate-living-advice-australia.md"))]),
        )
        result = notes.read_note("climate change in Australia")
        assert "Tasmania" in result

    def test_semantic_fallback_respects_score_threshold(self, notes_dir, monkeypatch):
        notes.write_note("some-note", "body text here")
        from core.relevance import relevance_floor

        below = relevance_floor() - 0.05
        monkeypatch.setattr(
            notes,
            "_get_index",
            lambda: _StubIndex([(below, _StubHit("some-note.md"))]),
        )
        result = notes.read_note("totally unrelated topic")
        assert "couldn't find" in result.lower()


class TestAppend:
    def test_append_adds_to_existing_note(self, notes_dir):
        notes.write_note("Shopping", "buy milk")
        result = notes.append_to_note("Shopping", "buy bread")
        assert "Added" in result
        body = (notes_dir / "shopping.md").read_text()
        assert "buy milk" in body
        assert "buy bread" in body

    def test_append_refuses_when_not_found(self, notes_dir):
        result = notes.append_to_note("ghost", "anything")
        assert "couldn't find" in result.lower()

    def test_append_falls_back_to_semantic_on_topic_query(self, notes_dir, monkeypatch):
        # Title shares no literal overlap with the query, so _find_note misses
        # and the semantic index resolves the target note to append to.
        notes.write_note(
            "climate-living-advice-australia",
            "Tasmania is the top pick for future climate resilience.",
        )
        monkeypatch.setattr(
            notes,
            "_get_index",
            lambda: _StubIndex([(0.62, _StubHit("climate-living-advice-australia.md"))]),
        )
        result = notes.append_to_note("climate change in Australia", "Darwin is tropical.")
        assert "Added" in result
        body = (notes_dir / "climate-living-advice-australia.md").read_text()
        assert "Darwin is tropical." in body

    def test_append_does_not_semantic_write_into_daily_note(self, notes_dir, monkeypatch):
        # Regression: a date-like title with no literal match must not fall
        # through to the loose semantic index and silently append into the
        # nearest daily journal.
        daily = notes_dir / "daily" / "2026-06-05.md"
        daily.write_text("# Friday\n\n- 09:00 had coffee\n")
        monkeypatch.setattr(
            notes,
            "_get_index",
            lambda: _StubIndex([(0.62, _StubHit("daily/2026-06-05.md"))]),
        )
        result = notes.append_to_note("2026 06 16", "Example standings update.")
        assert result.startswith("Reactive question:")
        assert "Example standings update." not in daily.read_text()

    def test_append_refuses_literal_match_on_daily_note(self, notes_dir):
        # A date title literally exact-matches a daily file's slug; appending
        # there would edit another day's journal. Must refuse, not write.
        daily = notes_dir / "daily" / "2026-06-05.md"
        daily.write_text("# Friday\n\n- 09:00 had coffee\n")
        result = notes.append_to_note("2026 06 05", "Example standings update.")
        assert result.startswith("Reactive question:")
        # Steer the content to a general note, never back into a daily log.
        assert "write_note" in result
        assert "append_to_today" not in result
        assert "Example standings update." not in daily.read_text()

    def test_append_ignores_low_confidence_semantic_match(self, notes_dir, monkeypatch):
        # A weak topical match (below the stricter write threshold) must not
        # trigger a silent write — reads tolerate it, writes don't.
        notes.write_note("some-note", "body text here")
        weak = notes.WRITE_SEMANTIC_MIN_SCORE - 0.05
        monkeypatch.setattr(
            notes,
            "_get_index",
            lambda: _StubIndex([(weak, _StubHit("some-note.md"))]),
        )
        result = notes.append_to_note("totally unrelated", "should not land")
        assert result.startswith("Reactive question:")
        assert "should not land" not in (notes_dir / "some-note.md").read_text()

    def test_append_to_today_creates_dated_file(self, notes_dir):
        result = notes.append_to_today("Took the bins out")
        assert "Logged" in result
        daily_files = list((notes_dir / "daily").glob("*.md"))
        assert len(daily_files) == 1
        body = daily_files[0].read_text()
        assert "Took the bins out" in body
        # Header includes the date
        assert body.startswith("#")

    def test_append_to_today_reuses_existing_file(self, notes_dir):
        notes.append_to_today("entry one")
        notes.append_to_today("entry two")
        daily_files = list((notes_dir / "daily").glob("*.md"))
        assert len(daily_files) == 1
        body = daily_files[0].read_text()
        assert "entry one" in body
        assert "entry two" in body

    def test_read_today_reads_back_logged_entries(self, notes_dir):
        notes.append_to_today("Took the bins out")
        notes.append_to_today("Called the plumber")
        result = notes.read_today()
        assert "Took the bins out" in result
        assert "Called the plumber" in result
        # Markdown markers stripped for TTS — no bullet/hash characters.
        assert "#" not in result and "- " not in result

    def test_read_today_when_nothing_logged(self, notes_dir):
        result = notes.read_today()
        assert "don't have any notes logged today" in result.lower()

    def test_read_today_ignores_non_date_arg_and_uses_today(self, notes_dir):
        """The SLM may pass the literal word 'today' — fall back to today's file."""
        notes.append_to_today("real entry")
        result = notes.read_today("today")
        assert "real entry" in result

    def test_read_today_reads_specific_past_date(self, notes_dir):
        (notes_dir / "daily" / "2026-06-08.md").write_text(
            "# Monday 08 June 2026\n\n- 09:00 yesterday entry\n"
        )
        result = notes.read_today("2026-06-08")
        assert "yesterday entry" in result
        assert "on 2026-06-08" in result

    def test_read_today_rejects_path_traversal_date(self, notes_dir):
        """A non-date arg can't escape the daily folder; it resolves to today."""
        result = notes.read_today("../../facts")
        assert "don't have any notes logged today" in result.lower()


class TestSearch:
    def test_search_finds_matches_across_notes(self, notes_dir):
        notes.write_note("Boiler", "Vaillant ecoTEC, last serviced March")
        notes.write_note("Shopping", "milk, bread, eggs")
        result = notes.search_notes("vaillant")
        assert "Vaillant" in result or "vaillant" in result.lower()
        assert "boiler" in result.lower()

    def test_search_case_insensitive(self, notes_dir):
        notes.write_note("Recipes", "Pasta carbonara")
        result = notes.search_notes("PASTA")
        assert "carbonara" in result.lower()

    def test_search_no_match(self, notes_dir):
        notes.write_note("Boiler", "Vaillant")
        result = notes.search_notes("submarine")
        assert "didn't find" in result.lower()

    def test_search_empty_query(self, notes_dir):
        result = notes.search_notes("")
        assert "something to search" in result.lower()

    def test_search_matches_reworded_multiword_query(self, notes_dir):
        # The old exact-phrase match missed any rewording; AND-of-terms (with
        # stopwords dropped and plural tolerance) finds it regardless of order.
        notes.write_note("Sydney to Perth route", "Best stops along the way.")
        result = notes.search_notes("what's your note about the Sydney Perth routes")
        assert "sydney to perth route" in result.lower()

    def test_search_requires_all_terms(self, notes_dir):
        notes.write_note("Sydney trip", "ferries and beaches")
        notes.write_note("Perth trip", "swan river")
        # No single note contains both "sydney" and "perth", so neither matches.
        result = notes.search_notes("Sydney Perth")
        assert "didn't find" in result.lower()

    def test_search_hits_route_through_agent_loop(self, notes_dir):
        # Hybrid hits carry the Reactive-question prefix so the SLM filters them.
        notes.write_note("Boiler", "Vaillant ecoTEC")
        result = notes.search_notes("vaillant")
        assert result.startswith("Reactive question:")
        assert result.artifact["type"] == "notes_search"
        assert result.artifact["query"] == "vaillant"
        assert result.artifact["matches"][0]["title"] == "boiler"
        assert result.artifact["matches"][0]["path"] == "boiler.md"

    def test_search_preserves_nested_duplicate_titles(self, notes_dir, monkeypatch):
        for folder in ("one", "two"):
            (notes_dir / folder).mkdir()
            (notes_dir / folder / "same.md").write_text("Shared keyword", encoding="utf-8")
        monkeypatch.setattr(notes, "_semantic_search", lambda _query: [])
        matches = notes.search_notes("keyword").artifact["matches"]
        assert {match["path"] for match in matches} == {"one/same.md", "two/same.md"}


class TestQueryTerms:
    def test_drops_stopwords(self):
        terms = notes._query_terms("what's your note about the Sydney Perth route")
        assert "sydney" in terms
        assert "perth" in terms
        assert "route" in terms
        assert "the" not in terms
        assert "note" not in terms
        assert "about" not in terms

    def test_falls_back_when_all_stopwords(self):
        # A query that's nothing but stopwords keeps the raw tokens rather than
        # returning empty (which would match every note).
        assert notes._query_terms("what is the") == ["what", "is", "the"]

    def test_term_in_is_plural_tolerant(self):
        assert notes._term_in("routes", "the sydney to perth route")
        assert notes._term_in("route", "the sydney to perth routes")
        assert not notes._term_in("perth", "sydney harbour notes")


class TestRememberFact:
    def test_remembers_with_date_stamp(self, notes_dir):
        result = notes.remember_fact("The boiler is a Vaillant ecoTEC")
        assert "remember" in result.lower()
        facts = (notes_dir / "fulloch_facts.md").read_text()
        assert "Vaillant ecoTEC" in facts
        # Date stamp in [YYYY-MM-DD] form
        import re

        assert re.search(r"\[\d{4}-\d{2}-\d{2}\]", facts)

    def test_appends_multiple_facts(self, notes_dir):
        notes.remember_fact("fact one")
        notes.remember_fact("fact two")
        facts = (notes_dir / "fulloch_facts.md").read_text()
        assert "fact one" in facts
        assert "fact two" in facts


class TestList:
    def test_list_empty(self, notes_dir):
        result = notes.list_notes()
        assert "don't have any" in result.lower()

    def test_list_returns_titles(self, notes_dir):
        notes.write_note("Boiler", "x")
        notes.write_note("Shopping List", "y")
        result = notes.list_notes()
        assert "boiler" in result.lower()
        assert "shopping list" in result.lower()


class TestRecallFacts:
    def test_returns_empty_when_facts_file_missing(self, notes_dir):
        assert notes.recall_facts() == ""

    def test_returns_empty_when_only_header_present(self, notes_dir):
        (notes_dir / "fulloch_facts.md").write_text("# Long-term facts\n\n")
        assert notes.recall_facts() == ""

    def test_returns_known_facts_block_when_populated(self, notes_dir):
        notes.remember_fact("The boiler is a Vaillant ecoTEC")
        notes.remember_fact("Wife is allergic to peanuts")
        block = notes.recall_facts()
        assert block.startswith("## Known facts about the user")
        assert "Vaillant ecoTEC" in block
        assert "peanuts" in block
        # Header is stripped — we already supply our own framing
        assert "# Long-term facts" not in block

    def test_skips_blank_lines(self, notes_dir):
        (notes_dir / "fulloch_facts.md").write_text(
            "# Long-term facts\n\n\n- [2026-05-20] fact one\n\n\n"
        )
        block = notes.recall_facts()
        assert "fact one" in block
        # No empty lines between the block header and the bullet
        assert "\n\n\n" not in block

    def test_block_is_capped_and_keeps_the_most_recent_facts(self, notes_dir):
        for index in range(40):
            notes.remember_fact(f"Fact number {index} " + "detail " * 12)
        block = notes.recall_facts()
        # The cap keeps the newest tail on a line boundary and marks the gap.
        assert "(earlier facts omitted)" in block
        assert "Fact number 39" in block
        assert "Fact number 0 " not in block
        assert len(block) <= notes.FACTS_BLOCK_MAX_CHARS + 64


class TestFactsCapacity:
    def test_empty_file_reports_default_cap_without_warning(self, notes_dir):
        assert notes.facts_capacity() == {
            "used": 0, "max": notes.FACTS_BLOCK_MAX_CHARS, "warn": False, "full": False,
        }

    def test_warning_at_eighty_percent_of_configured_cap(self, notes_dir, monkeypatch):
        monkeypatch.setattr("tools._config.config", {"facts": {"block_max_chars": 1000}})
        # "- [2026-01-01] " is 15 chars; 785 more makes the body exactly 80%
        # of the configured cap — the warning fires on equality.
        (notes_dir / "fulloch_facts.md").write_text("- [2026-01-01] " + "x" * 785 + "\n")
        cap = notes.facts_capacity()
        assert cap == {"used": 800, "max": 1000, "warn": True, "full": False}

    def test_full_when_body_exceeds_cap_and_block_truncates(self, notes_dir, monkeypatch):
        monkeypatch.setattr("tools._config.config", {"facts": {"block_max_chars": 500}})
        (notes_dir / "fulloch_facts.md").write_text(
            "- [2026-01-01] " + "a" * 486 + "\n- [2026-01-02] " + "b" * 486 + "\n"
        )
        cap = notes.facts_capacity()
        assert cap["used"] == 1003
        assert cap["warn"] and cap["full"]
        block = notes.recall_facts()
        assert "(earlier facts omitted)" in block
        assert len(block) <= 500 + 64

    def test_expired_facts_do_not_count_toward_capacity(self, notes_dir, monkeypatch):
        monkeypatch.setattr("tools._config.config", {"facts": {"block_max_chars": 1000}})
        # The `[until …]` marker sits right after the date stamp — that is the
        # position fact_is_current() recognises.
        (notes_dir / "fulloch_facts.md").write_text(
            "- [2026-01-01] [until 2020-01-01] old\n- [2026-01-02] " + "x" * 100 + "\n"
        )
        cap = notes.facts_capacity()
        assert cap["used"] == 15 + 100
        assert not cap["warn"]

    def test_config_cap_is_clamped_and_invalid_falls_back(self, monkeypatch):
        monkeypatch.setattr("tools._config.config", {"facts": {"block_max_chars": 10}})
        assert notes.facts_block_max_chars() == notes.FACTS_BLOCK_MIN_CHARS
        monkeypatch.setattr("tools._config.config", {"facts": {"block_max_chars": 999_999}})
        assert notes.facts_block_max_chars() == notes.FACTS_BLOCK_HARD_MAX
        monkeypatch.setattr("tools._config.config", {"facts": {"block_max_chars": "abc"}})
        assert notes.facts_block_max_chars() == notes.FACTS_BLOCK_MAX_CHARS
        monkeypatch.setattr("tools._config.config", {})
        assert notes.facts_block_max_chars() == notes.FACTS_BLOCK_MAX_CHARS


class TestFactsCrud:
    def test_list_facts_empty_when_no_file(self, notes_dir):
        assert notes.list_facts() == []

    def test_list_facts_parses_each_line(self, notes_dir):
        notes.remember_fact("fact one")
        notes.remember_fact("fact two")
        facts = notes.list_facts()
        assert len(facts) == 2
        assert facts[0]["index"] == 0
        assert facts[0]["text"] == "fact one"
        assert facts[1]["index"] == 1
        assert facts[1]["text"] == "fact two"
        # Date stamps preserved
        import re

        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", facts[0]["date"])

    def test_list_facts_skips_non_bullet_lines(self, notes_dir):
        (notes_dir / "fulloch_facts.md").write_text(
            "# Long-term facts\n\nsome stray prose\n- [2026-05-20] real fact\n"
        )
        facts = notes.list_facts()
        assert len(facts) == 1
        assert facts[0]["text"] == "real fact"

    def test_update_fact_replaces_text_keeps_date(self, notes_dir):
        notes.remember_fact("original text")
        facts = notes.list_facts()
        original_date = facts[0]["date"]
        assert notes.update_fact(0, "corrected text") is True
        facts = notes.list_facts()
        assert facts[0]["text"] == "corrected text"
        assert facts[0]["date"] == original_date

    def test_update_fact_rejects_empty(self, notes_dir):
        notes.remember_fact("a fact")
        assert notes.update_fact(0, "   ") is False
        assert notes.list_facts()[0]["text"] == "a fact"

    def test_update_fact_returns_false_on_bad_index(self, notes_dir):
        notes.remember_fact("only fact")
        assert notes.update_fact(5, "anything") is False

    def test_update_fact_returns_false_when_no_file(self, notes_dir):
        assert notes.update_fact(0, "anything") is False

    def test_delete_fact_removes_line(self, notes_dir):
        notes.remember_fact("keep me")
        notes.remember_fact("delete me")
        notes.remember_fact("also keep")
        assert notes.delete_fact(1) is True
        remaining = [f["text"] for f in notes.list_facts()]
        assert remaining == ["keep me", "also keep"]

    def test_delete_fact_bad_index(self, notes_dir):
        notes.remember_fact("only fact")
        assert notes.delete_fact(7) is False
        assert len(notes.list_facts()) == 1

    def test_delete_fact_preserves_header(self, notes_dir):
        notes.remember_fact("fact one")
        notes.delete_fact(0)
        body = (notes_dir / "fulloch_facts.md").read_text()
        # Header line still present after a delete
        assert body.startswith("# Long-term facts")

    def test_atomic_write_leaves_no_tmp_files(self, notes_dir):
        notes.remember_fact("a")
        notes.remember_fact("b")
        notes.update_fact(0, "a-edited")
        notes.delete_fact(1)
        tmps = list(notes_dir.glob(".facts-*.tmp"))
        assert tmps == []


class TestWarmIndex:
    def test_calls_scan(self, notes_dir, monkeypatch):
        class FakeIndex:
            def __init__(self):
                self.scanned = False

            def scan(self):
                self.scanned = True

        fake = FakeIndex()
        monkeypatch.setattr(notes, "_get_index", lambda: fake)
        assert notes.warm_index() is True
        assert fake.scanned is True

    def test_swallows_scan_errors(self, notes_dir, monkeypatch):
        class BrokenIndex:
            def scan(self):
                raise RuntimeError("boom")

        monkeypatch.setattr(notes, "_get_index", lambda: BrokenIndex())
        # Should log and return False, not propagate.
        assert notes.warm_index() is False


class TestSpokenStripping:
    def test_strips_headers_bullets_emphasis(self):
        md = "# Title\n\n- item one\n- *important* thing\n\n`code`"
        out = notes._to_spoken(md)
        assert "#" not in out
        assert "*" not in out
        assert "`" not in out
        assert "Title" in out
        assert "item one" in out
        assert "important thing" in out


class TestNoteFilesCrud:
    def test_list_note_files_returns_name_and_title(self, notes_dir):
        notes.write_note("Boiler", "x")
        notes.write_note("Shopping List", "y")
        files = notes.list_note_files()
        names = {f["name"] for f in files}
        titles = {f["title"] for f in files}
        assert names == {"boiler", "shopping-list"}
        assert titles == {"boiler", "shopping list"}

    def test_list_note_files_excludes_facts(self, notes_dir):
        notes.write_note("Boiler", "x")
        notes.remember_fact("a secret fact")
        names = {f["name"] for f in notes.list_note_files()}
        assert "facts" not in names
        assert names == {"boiler"}

    def test_read_note_file_returns_raw_markdown(self, notes_dir):
        notes.write_note("Boiler", "Vaillant ecoTEC")
        raw = notes.read_note_file("boiler")
        assert raw.startswith("# Boiler")
        assert "Vaillant ecoTEC" in raw

    def test_read_note_file_missing_returns_none(self, notes_dir):
        assert notes.read_note_file("ghost") is None

    def test_read_note_file_refuses_facts(self, notes_dir):
        notes.remember_fact("a secret fact")
        assert notes.read_note_file("facts") is None

    def test_save_note_file_overwrites_existing(self, notes_dir):
        notes.write_note("Boiler", "old")
        assert notes.save_note_file("boiler", "# Boiler\n\nbrand new body\n") is True
        raw = (notes_dir / "boiler.md").read_text()
        assert "brand new body" in raw
        assert "old" not in raw

    def test_save_note_file_appends_trailing_newline(self, notes_dir):
        notes.write_note("Boiler", "x")
        notes.save_note_file("boiler", "no trailing newline")
        assert (notes_dir / "boiler.md").read_text().endswith("\n")

    def test_save_note_file_refuses_missing(self, notes_dir):
        assert notes.save_note_file("ghost", "anything") is False
        assert not (notes_dir / "ghost.md").exists()

    def test_save_note_file_refuses_facts(self, notes_dir):
        notes.remember_fact("a secret fact")
        assert notes.save_note_file("facts", "wiped") is False
        assert "secret fact" in (notes_dir / "fulloch_facts.md").read_text()

    def test_save_note_file_rejects_path_traversal(self, notes_dir, tmp_path):
        outside = tmp_path / "outside.md"
        outside.write_text("# Outside\n")
        assert notes.save_note_file("../outside", "hacked") is False
        assert outside.read_text() == "# Outside\n"

    def test_save_note_file_leaves_no_tmp_files(self, notes_dir):
        notes.write_note("Boiler", "x")
        notes.save_note_file("boiler", "edited")
        assert list(notes_dir.glob(".note-*.tmp")) == []

    def test_round_trips_a_daily_note(self, notes_dir):
        notes.append_to_today("logged something")
        files = notes.list_note_files()
        daily = next(f for f in files if f["name"].startswith("daily/"))
        raw = notes.read_note_file(daily["name"])
        assert "logged something" in raw
        assert notes.save_note_file(daily["name"], raw + "- another line\n") is True
        assert "another line" in notes.read_note_file(daily["name"])


def test_dynamic_root_picks_up_override(tmp_path, monkeypatch):
    """notes_root.set_notes_root() flips the active notes folder at runtime;
    subsequent tools.notes operations land in the new root."""
    base_a = tmp_path / "vault-a"
    base_a.mkdir()
    base_b = tmp_path / "vault-b"
    base_b.mkdir()
    monkeypatch.setattr(notes_root, "_override", None)
    monkeypatch.setattr(notes_root, "_migrated", False)
    monkeypatch.setattr(notes, "_after_write", lambda _path: None)
    monkeypatch.setattr(notes, "_get_index", lambda: _StubIndex())

    notes_root.set_notes_root(base_a, persist=False)
    notes.write_note("in a", "alpha content")
    assert (base_a / "in-a.md").exists()
    assert not (base_b / "in-a.md").exists()

    notes_root.set_notes_root(base_b, persist=False)
    notes.write_note("in b", "beta content")
    assert (base_b / "in-b.md").exists()
    assert not (base_a / "in-b.md").exists()

    # list_notes should now reflect only base_b's contents.
    listing = notes.list_notes()
    assert "in b" in listing
    assert "in a" not in listing
