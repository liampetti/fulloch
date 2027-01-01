"""Auto-saved facts (memory smarts): gates, ledger, cap and opt-out.

On by default like the rest of the learning loop; the reviewable card is
the fallback for every claim auto_save() rejects.
"""

import time
from datetime import timedelta

import pytest

from core import fact_suggestions, insight_data
from tools import notes, notes_root
from utils import local_time


@pytest.fixture
def notes_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(notes_root, "_override", None)
    monkeypatch.setattr(notes_root, "_migrated", False)
    base = tmp_path / "notes"
    base.mkdir()
    notes_root.set_notes_root(base, persist=False)
    # Skip the real embedder load on fact writes.
    monkeypatch.setattr(notes, "_after_write", lambda _path: None)
    return base


@pytest.fixture(autouse=True)
def auto_save_on(monkeypatch):
    from tools import _config

    monkeypatch.setattr(_config, "config", {}, raising=False)


def _ledger():
    return insight_data.records("auto_facts")


def test_auto_save_saves_and_ledgers_provenance(notes_dir):
    assert fact_suggestions.auto_save(
        "The boiler is in the loft", source="conversation", ref="abc123",
    ) == "The boiler is in the loft"
    assert [row["text"] for row in notes.list_facts()] == ["The boiler is in the loft"]
    rows = _ledger()
    assert len(rows) == 1
    assert rows[0]["source"] == "conversation" and rows[0]["ref"] == "abc123"
    assert rows[0]["created_at"] > 0


def test_auto_save_never_saves_secrets_or_third_parties(notes_dir):
    for text in (
        "My wifi password is hunter2",
        "My wife prefers window seats",
        "Their car is painted red",
    ):
        assert fact_suggestions.auto_save(text, source="test", ref="") is None
    assert not notes.list_facts()
    assert not _ledger()


def test_auto_save_rejects_a_similar_or_conflicting_fact(notes_dir):
    assert fact_suggestions.auto_save(
        "The user lives in Berlin", source="test", ref="",
    ) is not None
    # The same claim again is a repeat, not a second fact.
    assert fact_suggestions.auto_save("The user lives in Berlin", source="test", ref="") is None
    assert len(notes.list_facts()) == 1


def test_auto_save_daily_cap_leaves_the_store_alone(notes_dir):
    now = time.time()
    for index in range(fact_suggestions.MAX_AUTO_FACTS_PER_DAY):
        insight_data.put("auto_facts", {
            "text": f"Old fact number {index}", "source": "test", "ref": "", "created_at": now,
        })
    assert fact_suggestions.auto_save("The boiler is in the loft", source="test", ref="") is None
    assert not notes.list_facts()


def test_stale_ledger_rows_do_not_count_against_the_cap(notes_dir):
    insight_data.put("auto_facts", {
        "text": "Ancient auto fact", "source": "test", "ref": "",
        "created_at": time.time() - 86401,
    })
    assert fact_suggestions.auto_save("The boiler is in the loft", source="test", ref="") is not None


def test_auto_save_honours_the_opt_out_and_defaults_on(notes_dir, monkeypatch):
    from tools import _config

    monkeypatch.setattr(_config, "config", {"facts": {"auto_save": False}}, raising=False)
    assert fact_suggestions.auto_save("The boiler is in the loft", source="test", ref="") is None
    assert not notes.list_facts()
    # The block absent means on: best out-of-the-box experience.
    monkeypatch.setattr(_config, "config", {}, raising=False)
    assert fact_suggestions.auto_save("The boiler is in the loft", source="test", ref="") is not None


def test_auto_save_carries_expiry_and_rejects_past_dates(notes_dir):
    until = (local_time.today() + timedelta(days=2)).isoformat()
    assert fact_suggestions.auto_save(
        "The postman comes on Tuesdays", source="test", ref="", until=until,
    ) is not None
    assert notes.list_facts()[0]["text"] == f"[until {until}] The postman comes on Tuesdays"
    # An expired until is rejected, not saved.
    assert fact_suggestions.auto_save(
        "The recycling goes out on Fridays", source="test", ref="", until="2000-01-01",
    ) is None
    assert len(notes.list_facts()) == 1


def test_ledger_prunes_beyond_the_limit(notes_dir):
    # Aged rows: full ledger, but nothing counts against the daily cap.
    now = time.time() - 100000
    for index in range(fact_suggestions._AUTO_LEDGER_LIMIT):
        insight_data.put("auto_facts", {
            "text": f"Fact {index}", "source": "test", "ref": "",
            "created_at": now + index,
        }, limit=fact_suggestions._AUTO_LEDGER_LIMIT)
    assert fact_suggestions.auto_save("The boiler is in the loft", source="test", ref="") is not None
    rows = _ledger()
    assert len(rows) == fact_suggestions._AUTO_LEDGER_LIMIT
    assert rows[-1]["text"] == "The boiler is in the loft"  # newest kept, oldest pruned
