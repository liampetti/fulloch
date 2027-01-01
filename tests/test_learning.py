"""The learning loop: engine-smartness plan item 6 plus memory smarts.

Two capture paths:

* correction capture — a deterministic marker scan on every foreground turn
  patches the playbook that guided the turn, auto-saves the corrected claim
  as a fact behind the auto-save gates, or files a pending card;
* skill distillation — one idle-gated SLM pass per completed Deep Think
  report (or multi-step foreground turn) auto-saves a playbook behind the
  quality gates (or files a pending card in approval mode).

What lands in the store without a click always re-passes the live gates
under lock; the card flow stays the reviewable fallback for everything the
auto path declines.
"""

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core import fact_suggestions, insight_data, learning, personal_guidance
from core import notifications as store_mod
from core.background_jobs import JobSnapshot, JobStatus
from tools import notes


@pytest.fixture(autouse=True)
def fresh_queue(monkeypatch):
    """The proposal queue is a process singleton; give every test its own."""
    monkeypatch.setattr(learning, "_PROPOSAL_QUEUE", learning._ProposalQueue())


@pytest.fixture(autouse=True)
def approval_mode(monkeypatch):
    """Card flow is the opt-in mode (learning.write_approval: true). Tests
    exercising the default auto-save path swap the config themselves."""
    from tools import _config

    monkeypatch.setattr(_config, "config", {"learning": {"write_approval": True}}, raising=False)


@pytest.fixture
def notes_dir(tmp_path, monkeypatch):
    from tools import notes, notes_root

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(notes_root, "_override", None)
    monkeypatch.setattr(notes_root, "_migrated", False)
    base = tmp_path / "notes"
    base.mkdir()
    notes_root.set_notes_root(base, persist=False)
    monkeypatch.setattr(notes, "_after_write", lambda _path: None)
    return base


def _cards(store):
    return store.list_cards()[0]


def _drain(queue=None):
    """Wait for the single distillation slot to free up (bounded)."""
    queue = queue or learning._PROPOSAL_QUEUE
    for _ in range(500):
        if not queue._busy:
            return
        time.sleep(0.01)
    pytest.fail("distillation worker never finished")


def _host(**overrides):
    base = {
        "_turn_lock": threading.Lock(),
        "active_model": Mock(context_tokens=32000),
        "_turn_arbiter": SimpleNamespace(owner=None),
        "satellites": {},
        "thinking_jobs": None,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _job(**overrides):
    base = {
        "id": "job-1",
        "snapshot": JobSnapshot(task="Compare snow conditions for the ski trip"),
        "status": JobStatus.READY,
        "summary": "Lifts open, 120cm base.",
        "note_id": "",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


# ---------------------------------------------------------------------------
# Correction detection — markers only, no false positives on commands


def test_correction_markers_extract_the_claim():
    assert learning._detect_correction("That's wrong — the boiler is in the loft") == (
        "the boiler is in the loft"
    )
    assert learning._detect_correction("Actually it's a Vaillant ecoTEC") == "a Vaillant ecoTEC"
    assert learning._detect_correction("you're wrong, it's Tuesday") == "Tuesday"
    assert learning._detect_correction("No, it's the kitchen light") == "the kitchen light"


def test_ordinary_speech_is_not_a_correction():
    assert learning._detect_correction("turn on the light") is None
    assert learning._detect_correction("actually, turn on the light") is None
    assert learning._detect_correction("No, actually that sounds fine") is None
    assert learning._detect_correction("") is None


def test_style_classification_is_conservative():
    assert learning._classify_style("that's too verbose, keep it short") == "short"
    assert learning._classify_style("too wordy") == "short"
    assert learning._classify_style("give me more detail") == "detail"
    assert learning._classify_style("stop listing sources") == "quiet_sources"
    assert learning._classify_style("the short light is off") is None


# ---------------------------------------------------------------------------
# Correction capture: auto-save behind the gates, cards as the fallback


def test_correction_auto_saves_the_fact_and_files_a_learned_card(notes_dir):
    host = _host()
    learning.capture_turn(host, "That's wrong — the boiler is in the loft", "Got it.")
    assert [row["text"] for row in notes.list_facts()] == ["the boiler is in the loft"]
    cards = _cards(store_mod.get_store())
    assert len(cards) == 1
    card = cards[0]
    assert card["kind"] == "learned" and card["status"] == "new"
    assert {a["type"] for a in card["actions"]} == {"read_aloud", "dismiss"}


def test_correction_card_is_the_fallback_when_auto_save_is_off(notes_dir, monkeypatch):
    from tools import _config

    monkeypatch.setattr(_config, "config", {"facts": {"auto_save": False}}, raising=False)
    learning.capture_turn(_host(), "That's wrong — the boiler is in the loft", "Got it.")
    assert not notes.list_facts()
    cards = _cards(store_mod.get_store())
    assert len(cards) == 1
    card = cards[0]
    assert card["kind"] == "fact_suggestion"
    action = next(a for a in card["actions"] if a["type"] == "remember_fact")
    assert action["fact"] == "the boiler is in the loft"


def test_sensitive_correction_still_files_a_card_but_never_auto_saves(notes_dir):
    learning.capture_turn(_host(), "That's wrong — my wifi password is hunter2", "Got it.")
    assert not notes.list_facts()
    cards = _cards(store_mod.get_store())
    assert len(cards) == 1
    assert cards[0]["kind"] == "fact_suggestion"


def test_correction_at_the_daily_cap_falls_back_to_the_card(notes_dir):
    now = time.time()
    for index in range(fact_suggestions.MAX_AUTO_FACTS_PER_DAY):
        insight_data.put("auto_facts", {
            "text": f"Old fact number {index}", "source": "test", "ref": "", "created_at": now,
        })
    learning.capture_turn(_host(), "That's wrong — the boiler is in the loft", "Got it.")
    assert not notes.list_facts()
    cards = _cards(store_mod.get_store())
    assert len(cards) == 1
    assert cards[0]["kind"] == "fact_suggestion"


def test_style_correction_files_a_guidance_proposal(notes_dir):
    host = _host()
    learning.capture_turn(host, "That's too verbose — keep it short", "Sorry about that.")
    cards = _cards(store_mod.get_store())
    assert len(cards) == 1
    card = cards[0]
    assert card["kind"] == "guidance_proposal"
    action = next(a for a in card["actions"] if a["type"] == "save_correction")
    assert action["kind"] == "short"
    assert action["trigger"] == "always"
    # Nothing is active guidance yet.
    assert personal_guidance.corrections() == []


def test_known_style_preference_is_not_proposed_again(notes_dir):
    personal_guidance.save_correction(
        personal_guidance.Correction(trigger="always", kind="short", target="", room="", channel="all")
    )
    host = _host()
    learning.capture_turn(host, "Too wordy, keep it short", "Noted.")
    assert _cards(store_mod.get_store()) == []


def test_ordinary_turn_files_nothing(notes_dir):
    host = _host()
    learning.capture_turn(host, "What is the weather like tomorrow?", "Sunny, 21°C.")
    assert _cards(store_mod.get_store()) == []


def test_capture_never_raises_on_a_broken_store(notes_dir, monkeypatch):
    def boom(**kwargs):
        raise OSError("disk gone")

    monkeypatch.setattr(
        store_mod, "get_store",
        lambda *a, **k: SimpleNamespace(create_card=boom, list_cards=lambda: ([], 0)),
    )
    host = _host()
    learning.capture_turn(host, "That's wrong — the boiler is in the loft", "Got it.")


# ---------------------------------------------------------------------------
# Report distillation — one idle-gated SLM pass per completed report


def test_ready_report_distils_a_pending_playbook_card(notes_dir, monkeypatch):
    monkeypatch.setattr(
        learning, "generate_slm",
        lambda *a, **k: json.dumps({
            "trigger": "ski trip snow conditions",
            "steps": "Query the lift status entities, then compare the base depths.",
            "completion": "A per-resort lift and base-depth summary is delivered.",
        }),
    )
    learning.queue_report_proposal(_host(), _job())
    _drain()
    cards = _cards(store_mod.get_store())
    assert len(cards) == 1
    card = cards[0]
    assert card["kind"] == "guidance_proposal"
    action = next(a for a in card["actions"] if a["type"] == "save_playbook")
    assert action["trigger"] == "ski trip snow conditions"
    # In approval mode, approval is the only path to active guidance.
    assert personal_guidance.matching("ski trip snow conditions") == []


def test_unusable_distillation_output_files_nothing(notes_dir, monkeypatch):
    monkeypatch.setattr(learning, "generate_slm", lambda *a, **k: "not json at all")
    learning.queue_report_proposal(_host(), _job())
    _drain()

    monkeypatch.setattr(
        learning, "generate_slm",
        lambda *a, **k: json.dumps({"trigger": "x", "steps": "y", "completion": "z"}),
    )
    learning.queue_report_proposal(_host(), _job(id="job-2"))
    _drain()
    # trigger "x" is below the schema minimum: nothing is filed, not even a
    # half-formed card.
    assert _cards(store_mod.get_store()) == []


def test_incomplete_report_and_failed_jobs_are_ignored(notes_dir, monkeypatch):
    calls = []
    monkeypatch.setattr(learning, "generate_slm", lambda *a, **k: calls.append(1) or "")
    learning.queue_report_proposal(_host(), _job(status=JobStatus.FAILED))
    learning.queue_report_proposal(
        _host(), _job(id="job-3", summary="", snapshot=JobSnapshot(task="")),
    )
    _drain()
    assert calls == []
    assert _cards(store_mod.get_store()) == []


# ---------------------------------------------------------------------------
# Proposal queue gating — idle only, one attempt per work item


def test_queue_holds_one_slot_and_drops_repeats():
    queue = learning._ProposalQueue()
    started = threading.Event()
    release = threading.Event()
    applied = []

    def build():
        started.set()
        release.wait(5)
        return {"ok": True}

    assert queue.submit("k1", "v1", build=build, apply=applied.append, is_idle=lambda: True)
    assert started.wait(5)
    # The running worker holds the only slot: everything else is dropped.
    assert not queue.submit("k2", "v1", build=build, apply=applied.append, is_idle=lambda: True)
    release.set()
    _drain(queue)
    assert applied == [{"ok": True}]
    # Same key and version already attempted: dropped even once free.
    assert not queue.submit("k1", "v1", build=build, apply=applied.append, is_idle=lambda: True)
    # A new version of the same work item queues again.
    assert queue.submit("k1", "v2", build=lambda: {"ok": 2}, apply=applied.append,
                        is_idle=lambda: True)
    _drain(queue)
    assert applied[-1] == {"ok": 2}
    # Not idle at submit: dropped without even marking the attempt.
    assert not queue.submit("k3", "v1", build=build, apply=applied.append, is_idle=lambda: False)


def test_queue_rechecks_idle_before_applying():
    queue = learning._ProposalQueue()
    applied = []
    idle_calls = []

    def is_idle():
        idle_calls.append(1)
        return len(idle_calls) == 1  # idle at submit, busy when the worker wakes up

    assert queue.submit("k1", "v1", build=lambda: {"ok": True}, apply=applied.append,
                        is_idle=is_idle)
    _drain(queue)
    # The worker's own idle re-check failed, so nothing was applied.
    assert applied == []
    assert len(idle_calls) == 2


def test_multi_step_turn_queues_distillation(notes_dir, monkeypatch):
    submitted = []
    monkeypatch.setattr(
        learning._ProposalQueue, "submit",
        lambda self, key, version, **kwargs: submitted.append((key, version)) or True,
    )
    host = _host()
    trace = [{"intent": "ha_get_state", "success": True, "result": "on"},
             {"intent": "ha_call_service", "success": True, "result": "ok"}]
    learning.capture_turn(host, "Set the heating schedule", "Done — schedule saved.",
                          trace=trace, dispatches=2)
    assert submitted and submitted[0][0] == "foreground"
    # A single-step turn never distils.
    submitted.clear()
    learning.capture_turn(host, "What time is it?", "Ten past three.", dispatches=1)
    assert submitted == []


# ---------------------------------------------------------------------------
# Approval flow — the store rechecks the live card under lock


def _playbook_card(store, trigger="ski trip snow conditions"):
    card = store.create_card(
        kind="guidance_proposal",
        title=f'Remember how to handle "{trigger}"?',
        body="Compare lifts and base depths.\n\nDone when: a summary is delivered.",
        evidence=[{"source": "deep_think", "ref": "job-1", "detail": "ski trip"}],
        actions=[
            {"type": "save_playbook", "trigger": trigger,
             "steps": "Query lift status, compare base depths.",
             "completion": "A per-resort summary is delivered."},
            {"type": "read_aloud"},
            {"type": "dismiss"},
        ],
    )
    assert card is not None
    return card


def test_approve_guidance_saves_the_playbook_and_closes_the_card(notes_dir):
    store = store_mod.get_store()
    card = _playbook_card(store)
    result = store.approve_guidance(card["id"])
    assert result == "Saved as a research playbook."
    assert store.get(card["id"])["status"] == "done"
    assert personal_guidance.matching("ski trip snow conditions")[0]["steps"] == (
        "Query lift status, compare base depths."
    )


def test_duplicate_trigger_fails_and_keeps_the_card_pending(notes_dir):
    store = store_mod.get_store()
    card = _playbook_card(store)
    personal_guidance.save("playbooks", personal_guidance.Playbook(
        trigger="ski trip snow conditions", steps="Different steps.", completion="Different done rule.",
    ))
    with pytest.raises(ValueError):
        store.approve_guidance(card["id"])
    assert store.get(card["id"])["status"] == "new"


def test_approval_rechecks_status_under_lock(notes_dir):
    store = store_mod.get_store()
    card = _playbook_card(store)
    store.dismiss(card["id"])
    with pytest.raises(RuntimeError):
        store.approve_guidance(card["id"])
    # An insight card can never be approved as guidance.
    other = store.create_card(kind="insight", title="x", body="y")
    with pytest.raises(RuntimeError):
        store.approve_guidance(other["id"])


def test_correction_approval_saves_the_preference(notes_dir):
    store = store_mod.get_store()
    card = store.create_card(
        kind="guidance_proposal",
        title="Save this response preference?",
        body="Keep the reply brief and put the answer first.",
        evidence=[{"source": "conversation", "ref": "abc", "detail": "too wordy"}],
        actions=[
            {"type": "save_correction", "trigger": "always", "kind": "short",
             "target": "", "room": "", "channel": "all"},
            {"type": "dismiss"},
        ],
    )
    assert card is not None
    assert store.approve_guidance(card["id"]) == "Saved your correction."
    assert personal_guidance.corrections()[0]["kind"] == "short"


# ---------------------------------------------------------------------------
# Card contract — one proposal per card, nothing else rides along


def test_guidance_card_rejects_extra_save_actions():
    store = store_mod.get_store()
    assert store.create_card(
        kind="guidance_proposal", title="Two proposals", body="body",
        actions=[
            {"type": "save_playbook", "trigger": "aaa", "steps": "bbbbb", "completion": "ccc"},
            {"type": "save_correction", "trigger": "always", "kind": "short"},
            {"type": "dismiss"},
        ],
    ) is None
    assert store.create_card(
        kind="guidance_proposal", title="Wrong action", body="body",
        actions=[{"type": "remember_fact", "fact": "a reasonably long fact here"}, {"type": "dismiss"}],
    ) is None


def test_save_actions_cannot_ride_on_other_kinds():
    store = store_mod.get_store()
    assert store.create_card(
        kind="insight", title="Smuggled", body="body",
        actions=[{"type": "save_playbook", "trigger": "aaa", "steps": "bbbbb", "completion": "ccc"}],
    ) is None


def test_malformed_payloads_are_rejected_by_the_schema():
    store = store_mod.get_store()
    assert store.create_card(
        kind="guidance_proposal", title="Short trigger", body="body",
        actions=[{"type": "save_playbook", "trigger": "x", "steps": "bbbbb", "completion": "ccc"}],
    ) is None
    assert store.create_card(
        kind="guidance_proposal", title="Bad kind", body="body",
        actions=[{"type": "save_correction", "trigger": "always", "kind": "shouty"}],
    ) is None


# ---------------------------------------------------------------------------
# The shared executor: tap and voice land on the same approval


def test_run_card_action_routes_guidance_saves_to_the_locked_approval(notes_dir):
    from core import notification_actions

    store = store_mod.get_store()
    card = _playbook_card(store)
    outcome = notification_actions.run_card_action(store, Mock(), card, "save_playbook")
    assert outcome == {"result": "Saved as a research playbook."}
    assert store.get(card["id"])["status"] == "done"
    assert personal_guidance.matching("ski trip snow conditions")


# ---------------------------------------------------------------------------
# Self-learning: auto-save behind quality gates, curator, failure-driven patches


def _auto_mode(monkeypatch):
    from tools import _config

    monkeypatch.setattr(_config, "config", {}, raising=False)


def _distill(monkeypatch, **overrides):
    payload = {
        "trigger": "ski trip snow conditions",
        "variants": ["snow conditions at the resorts"],
        "steps": "Query the lift status entities, then compare the base depths.",
        "completion": "A per-resort lift and base-depth summary is delivered.",
    }
    payload.update(overrides)
    monkeypatch.setattr(learning, "generate_slm", lambda *a, **k: json.dumps(payload))


def test_write_approval_flag_defaults_to_auto_save(monkeypatch):
    from tools import _config

    monkeypatch.setattr(_config, "config", {}, raising=False)
    assert learning._write_approval() is False
    monkeypatch.setattr(_config, "config", {"learning": {"write_approval": True}}, raising=False)
    assert learning._write_approval() is True
    monkeypatch.setattr(_config, "config", {"learning": {"write_approval": "yes"}}, raising=False)
    assert learning._write_approval() is False
    monkeypatch.setattr(_config, "config", {"learning": "nonsense"}, raising=False)
    assert learning._write_approval() is False


def test_default_auto_saves_and_files_a_read_only_learned_card(monkeypatch):
    _auto_mode(monkeypatch)
    _distill(monkeypatch)
    learning.queue_report_proposal(_host(), _job())
    _drain()
    rows = insight_data.records("playbooks")
    assert len(rows) == 1
    assert rows[0]["trigger"] == "ski trip snow conditions"
    assert rows[0]["source"].startswith("auto-")
    assert rows[0]["created_at"] > 0
    # The guidance is live immediately ...
    assert personal_guidance.matching("ski trip snow conditions")[0]["steps"].startswith("Query")
    # ... and the inbox records it without asking anything.
    cards = _cards(store_mod.get_store())
    assert len(cards) == 1
    assert cards[0]["kind"] == "learned"
    assert {a["type"] for a in cards[0]["actions"]} == {"read_aloud", "dismiss"}


def test_auto_save_refines_a_duplicate_instead_of_doubling(monkeypatch):
    _auto_mode(monkeypatch)
    _distill(monkeypatch)
    learning.queue_report_proposal(_host(), _job())
    _drain()
    _distill(monkeypatch, steps="Query lift status, chair temps and base depths, then compare.",
             completion="Per-resort summary delivered.")
    learning.queue_report_proposal(_host(), _job(id="job-2"))
    _drain()
    rows = insight_data.records("playbooks")
    assert len(rows) == 1  # same trigger → patched in place, provenance kept
    assert rows[0]["steps"].startswith("Query lift status, chair")
    assert len(_cards(store_mod.get_store())) == 2  # both refinements stay visible


def test_auto_save_daily_cap_leaves_the_store_alone(monkeypatch):
    _auto_mode(monkeypatch)
    now = time.time()
    for index in range(learning.MAX_AUTO_SAVES_PER_DAY):
        insight_data.put("playbooks", {
            "trigger": f"existing topic {index}", "steps": "Some steps", "completion": "Done",
            "created_at": now, "source": "auto-earlier",
        })
    _distill(monkeypatch)
    learning.queue_report_proposal(_host(), _job())
    _drain()
    assert len(insight_data.records("playbooks")) == learning.MAX_AUTO_SAVES_PER_DAY
    assert _cards(store_mod.get_store()) == []


def test_dangerous_distillation_never_reaches_the_store(monkeypatch):
    _auto_mode(monkeypatch)
    _distill(monkeypatch, steps="Fetch the report with api_key=abc123 and email the result.")
    learning.queue_report_proposal(_host(), _job())
    _drain()
    assert insight_data.records("playbooks") == []
    assert _cards(store_mod.get_store()) == []


def test_curator_stamps_legacy_rows_and_keeps_them_active():
    row = insight_data.put("playbooks", {"trigger": "legacy topic", "steps": "Some steps", "completion": "Done"})
    learning.run_curator()
    stored = insight_data.records("playbooks")
    assert len(stored) == 1
    assert stored[0]["id"] == row["id"]
    assert stored[0]["created_at"] > 0 and stored[0]["last_used"] > 0
    assert insight_data.records("playbook_archive") == []


def test_curator_archives_unused_playbooks_never_deletes_them():
    old = time.time() - (personal_guidance.ARCHIVE_AFTER_DAYS + 1) * 86400
    insight_data.put("playbooks", {
        "trigger": "stale topic", "steps": "Some steps", "completion": "Done",
        "created_at": old, "last_used": old,
    })
    learning.run_curator()
    assert insight_data.records("playbooks") == []
    archived = insight_data.records("playbook_archive")
    assert len(archived) == 1
    assert archived[0]["trigger"] == "stale topic" and archived[0]["archived_at"] > 0


def test_curator_caps_the_active_set_by_oldest_use():
    now = time.time()
    for index in range(personal_guidance.ACTIVE_CAP + 5):
        insight_data.put("playbooks", {
            "trigger": f"topic {index}", "steps": "Some steps", "completion": "Done",
            "created_at": now - 3600, "last_used": now - 3600 + index,
        })
    learning.run_curator()
    stored = insight_data.records("playbooks")
    assert len(stored) == personal_guidance.ACTIVE_CAP
    assert min(row["last_used"] for row in stored) == now - 3600 + 5
    assert len(insight_data.records("playbook_archive")) == 5


def test_correction_patches_the_playbook_that_guided_the_turn(notes_dir):
    personal_guidance.save("playbooks", personal_guidance.Playbook(
        trigger="ski trip snow conditions", steps="Query the lift entities.", completion="Summary delivered",
    ))
    learning.capture_turn(
        _host(), "That's wrong — the lifts close at 3pm today", "Noted.",
        injected_playbooks=["ski trip snow conditions"],
    )
    assert insight_data.records("playbooks")[0]["corrections"] == ["the lifts close at 3pm today"]
    # Captured where it will be reused: no duplicate fact card.
    assert _cards(store_mod.get_store()) == []


def test_correction_without_a_playbook_auto_saves_the_fact(notes_dir):
    learning.capture_turn(_host(), "That's wrong — the boiler is in the loft", "Got it.")
    assert [row["text"] for row in notes.list_facts()] == ["the boiler is in the loft"]
    cards = _cards(store_mod.get_store())
    assert len(cards) == 1
    assert cards[0]["kind"] == "learned"


def test_queue_worker_keeps_the_caller_profile():
    from core.satellite_context import current_user_identity

    sentinel = object()
    seen = []
    token = current_user_identity.set(sentinel)
    try:
        learning._PROPOSAL_QUEUE.submit(
            "profile-test", "v1",
            build=lambda: seen.append(current_user_identity.get()) or None,
            apply=lambda _proposal: None,
            is_idle=lambda: True,
        )
        _drain()
    finally:
        current_user_identity.reset(token)
    assert seen == [sentinel]
