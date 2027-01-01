"""Per-turn context recall (core.turn_recall) and its prompt injection."""

import time

import pytest

from core import turn_recall
from tools import notes


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    """Isolate the HA read cache and telemetry between tests."""
    with turn_recall._cache_lock:
        turn_recall._ha_cache.clear()
    monkeypatch.setattr(turn_recall, "telemetry_event", lambda kind, **fields: None)
    # Default: recall on, no HA configured, no note hits.
    monkeypatch.setattr(turn_recall, "_proactive_config", lambda: {})
    monkeypatch.setattr(turn_recall, "_ha_configured", lambda: False)
    monkeypatch.setattr(notes, "_keyword_search", lambda _q: [])
    monkeypatch.setattr(notes, "_semantic_search", lambda _q: [])
    yield


@pytest.mark.parametrize("setting", [False, "false"])
def test_disabled_config_returns_none(monkeypatch, setting):
    monkeypatch.setattr(turn_recall, "_proactive_config", lambda: {"turn_context": setting})
    assert not turn_recall.turn_context_enabled()
    assert turn_recall.build_turn_context("what can I make for dinner?") is None


def test_short_prompt_skips_recall():
    assert turn_recall.build_turn_context("yes") is None
    assert turn_recall.build_turn_context("") is None


def test_digest_fuses_notes_todos_and_events(monkeypatch):
    monkeypatch.setattr(
        notes, "_semantic_search",
        lambda _q: [(0.78, "Errands", "Check the shopping list before leaving.", None)],
    )
    monkeypatch.setattr(turn_recall, "_ha_configured", lambda: True)
    monkeypatch.setattr(turn_recall, "_pending_todos", lambda: ["milk", "bread"])
    monkeypatch.setattr(turn_recall, "_upcoming_events", lambda: ["Dentist (tomorrow)"])

    digest = turn_recall.build_turn_context("Check my calendar and shopping list")

    assert digest is not None
    assert "Calendar: Dentist (tomorrow)" in digest
    assert "Todo/shopping list: milk" in digest and "bread" in digest
    assert "Notes:" in digest
    assert "Errands: Check the shopping list" in digest
    monkeypatch.setattr(notes, "_semantic_search", lambda _q: [])
    assert turn_recall.build_turn_context("Is milk on my shopping list?") == "Todo/shopping list: milk"
    assert turn_recall.build_turn_context("Check my calendar for dinner") is None


def test_max_chars_cap_is_enforced(monkeypatch):
    monkeypatch.setattr(
        turn_recall, "_proactive_config", lambda: {"turn_context_max_chars": 250}
    )
    monkeypatch.setattr(
        notes, "_semantic_search",
        lambda _q: [(0.9, "Long note", "x" * 500, None), (0.7, "Next", "y" * 200, None)],
    )
    digest = turn_recall.build_turn_context("tell me about the long note please")
    assert digest is not None
    assert len(digest) <= 250 and "Next" not in digest


def test_ha_failure_keeps_notes(monkeypatch):
    monkeypatch.setattr(
        notes, "_keyword_search",
        lambda _q: [("Diet notes", "gluten-free dinner", None)],
    )
    monkeypatch.setattr(turn_recall, "_ha_configured", lambda: True)

    def boom():
        raise OSError("HA unreachable")

    monkeypatch.setattr(turn_recall, "_pending_todos", boom)
    monkeypatch.setattr(turn_recall, "_upcoming_events", boom)

    digest = turn_recall.build_turn_context("what can I make for dinner?")
    assert digest is not None
    assert "Diet notes" in digest
    assert "Calendar" not in digest


def test_ha_unconfigured_returns_notes_only(monkeypatch):
    calls = []
    monkeypatch.setattr(
        notes, "_keyword_search",
        lambda _q: [("Diet notes", "gluten-free dinner", None)],
    )
    monkeypatch.setattr(turn_recall, "_pending_todos", lambda: calls.append(1))
    digest = turn_recall.build_turn_context("what can I make for dinner?")
    assert digest is not None
    assert "Diet notes" in digest
    assert not calls  # HA readers never run without the home_assistant config


def test_no_hits_returns_none():
    assert turn_recall.build_turn_context("what can I make for dinner?") is None


def test_ha_reads_are_cached_within_ttl(monkeypatch):
    calls = {"todos": 0}

    def counting_todos():
        calls["todos"] += 1
        return ["milk"]

    monkeypatch.setattr(turn_recall, "_ha_configured", lambda: True)
    monkeypatch.setattr(turn_recall, "_pending_todos", counting_todos)
    monkeypatch.setattr(turn_recall, "_upcoming_events", lambda: [])

    first = turn_recall.build_turn_context("Do we have milk?")
    second = turn_recall.build_turn_context("what should I bake tonight?")

    assert first is not None and second is None
    assert calls["todos"] == 1


def test_notes_timeout_degrades_without_blocking(monkeypatch):
    monkeypatch.setattr(turn_recall, "RECALL_TIMEOUT_S", 0.05)
    monkeypatch.setattr(turn_recall, "_ha_configured", lambda: True)
    monkeypatch.setattr(turn_recall, "_pending_todos", lambda: ["milk"])
    monkeypatch.setattr(turn_recall, "_upcoming_events", lambda: [])

    def slow_notes(_prompt):
        time.sleep(0.5)
        return [("Diet notes", "gluten-free", None)]

    monkeypatch.setattr(turn_recall, "_note_hits", slow_notes)

    started = time.monotonic()
    digest = turn_recall.build_turn_context("Do we have milk?")
    elapsed = time.monotonic() - started

    assert digest is not None
    assert "milk" in digest
    assert "Diet notes" not in digest  # the timed-out read contributed nothing
    assert elapsed < 0.4


def test_telemetry_event_is_emitted(monkeypatch):
    events = []
    monkeypatch.setattr(turn_recall, "telemetry_event", lambda kind, **f: events.append((kind, f)))
    monkeypatch.setattr(
        notes, "_keyword_search",
        lambda _q: [("Diet notes", "gluten-free dinner", None)],
    )
    turn_recall.build_turn_context("what can I make for dinner?")
    assert events and events[0][0] == "turn_context"
    assert events[0][1]["notes"] == 1


def test_unrelated_context_is_absent_even_with_a_full_vault_and_calendar(monkeypatch):
    monkeypatch.setattr(notes, "_semantic_search", lambda q: [
        (0.54, "Secrets", "Private", None), (float("nan"), "Bad", "Bad data", None),
    ])
    monkeypatch.setattr(notes, "_keyword_search", lambda q: [("Filler", "What is this?", None)])
    monkeypatch.setattr(turn_recall, "_ha_items", lambda: (["paint"], ["Dentist (tomorrow)"]))
    assert turn_recall.build_turn_context("What is the weather tomorrow?") is None


def test_best_hits_first_strict_cap_and_shared_agent_search_floor(monkeypatch):
    monkeypatch.setattr("tools._config.config", {"proactive": {"min_relevance": 0.7}})
    monkeypatch.setattr(notes, "_semantic_search", lambda q: [
        (score, "Topic", text, None)
        for score, text in [(0.69, "noise"), (0.7, "boundary"), (0.86, "good"),
                            (0.88, "better"), (0.95, "best"), (0.92, "best"), (0.72, "fair")]
    ])
    digest = turn_recall.build_turn_context("what should we cook?")
    assert digest.splitlines() == [f"Notes: Topic: {word}" for word in ("best", "better", "good", "fair")]
    result = notes.search_notes("what should we cook?")
    assert "noise" not in result and "boundary" in result


def test_facts_do_not_bypass_relevance_or_expiry(monkeypatch):
    from utils import prompts

    monkeypatch.setattr(notes, "recall_facts", lambda: "irrelevant private detail")
    monkeypatch.setattr(notes, "_semantic_search", lambda q: [
        (0.8, notes.FACTS_NOTE, "Prefers black coffee", None),
        (0.9, notes.FACTS_NOTE, "[until 2001-01-01] Visiting Milan", None),
        (0.2, notes.FACTS_NOTE, "Owns a boat", None),
    ])
    query = "What coffee would I like?"
    digest = turn_recall.build_turn_context(query)
    assert digest == "Saved fact: Prefers black coffee"
    system = prompts.get_agent_system_prompt(user_prompt=query, turn_context=digest)
    assert digest in system and "irrelevant private detail" not in system
    assert "irrelevant private detail" not in prompts.get_agent_system_prompt(user_prompt="Tell me a joke")


def test_agent_loop_memoises_turn_context(monkeypatch):
    from core.agent_loop import AgentLoop

    calls = {"n": 0}

    def fake_build(prompt):
        calls["n"] += 1
        return f"digest:{prompt}"

    monkeypatch.setattr(turn_recall, "build_turn_context", fake_build)
    loop = AgentLoop(host=object())
    assert loop._memoised_turn_context("hello there") == "digest:hello there"
    assert loop._memoised_turn_context("hello there") == "digest:hello there"
    assert calls["n"] == 1


def test_agent_loop_swallows_recall_failure(monkeypatch):
    from core.agent_loop import AgentLoop

    def boom(_prompt):
        raise RuntimeError("index exploded")

    monkeypatch.setattr(turn_recall, "build_turn_context", boom)
    loop = AgentLoop(host=object())
    assert loop._memoised_turn_context("hello there") is None


def test_prompt_renders_recall_block():
    from utils import prompts

    base = prompts.get_agent_system_prompt(profile="conversation", conversation_mode=True)
    with_digest = prompts.get_agent_system_prompt(
        profile="conversation",
        conversation_mode=True,
        turn_context="Calendar: Dentist (tomorrow)",
    )
    assert "Relevant context recalled" not in base
    assert "Relevant context recalled" in with_digest
    assert "Calendar: Dentist (tomorrow)" in with_digest
    # The wrapper plus a 700-char digest must stay a small, bounded addition.
    assert len(with_digest) - len(base) <= 700 + 400


def test_prompt_rejects_empty_digest():
    from utils import prompts

    prompt = prompts.get_agent_system_prompt(
        profile="conversation", conversation_mode=True, turn_context="   "
    )
    assert "Relevant context recalled" not in prompt


def test_ha_cache_is_scoped_per_identity(monkeypatch):
    """Household mode: two people with different entity overrides must not
    share a cached HA read — that would leak one's private digest to the
    other within the TTL window."""
    from core.satellite_context import UserIdentity, current_user_identity

    monkeypatch.setattr(turn_recall, "_ha_configured", lambda: True)
    calls = []

    def fake_todos():
        calls.append("todos")
        return ["alice-milk"]

    monkeypatch.setattr(turn_recall, "_pending_todos", fake_todos)
    monkeypatch.setattr(turn_recall, "_upcoming_events", lambda: ["Dentist"])

    alice = UserIdentity(user_id="alice", source="pin", todo_entity="todo.alice")
    bob = UserIdentity(user_id="bob", source="pin", todo_entity="todo.bob")

    token = current_user_identity.set(alice)
    try:
        turn_recall._ha_items()
        turn_recall._ha_items()  # Same person, second turn: cached.
    finally:
        current_user_identity.reset(token)

    token = current_user_identity.set(bob)
    try:
        turn_recall._ha_items()  # Different person: a fresh read.
    finally:
        current_user_identity.reset(token)

    # Alice's two turns share one read; Bob's does not reuse it.
    assert calls == ["todos", "todos"]
