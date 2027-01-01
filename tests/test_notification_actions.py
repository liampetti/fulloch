"""The shared card-action executor — one decision path for tap and voice.

The dashboard route and the spoken agent tools both resolve, execute and
record through ``core.notification_actions``, so these tests pin the
executor's own contract: allow-list enforcement, per-action effects,
state transitions, and the opt-in automation spike with its draft fallback.
"""

from unittest.mock import MagicMock

import pytest

from core import notification_actions
from core import notifications as store_mod


@pytest.fixture
def store(tmp_path):
    return store_mod.NotificationStore(tmp_path / "notifications.json")


@pytest.fixture
def assistant():
    fake = MagicMock()
    fake.run_thinking_task.return_value = {"id": "job-12345678"}
    return fake


def _insight(store):
    card = store.create_card(
        kind="insight",
        title="AC runtime up 40%",
        body="The guest AC ran longer than its baseline this week.",
        actions=[
            {"type": "read_aloud"},
            {"type": "run_deep_think", "task": "Why did the guest AC run longer?"},
            {"type": "dismiss"},
        ],
    )
    assert card is not None
    return card


# ---------------------------------------------------------------------------
# Resolution (the allow-list)
# ---------------------------------------------------------------------------

def test_resolve_rejects_types_outside_the_allowlist(store):
    card = _insight(store)
    with pytest.raises(ValueError):
        notification_actions.resolve_action(card, "reboot_house")


def test_resolve_rejects_actions_the_card_does_not_offer(store):
    card = _insight(store)
    with pytest.raises(ValueError, match="does not offer"):
        notification_actions.resolve_action(card, "add_todo")


def test_resolve_open_report_requires_a_report_link(store):
    card = store.create_card(
        kind="insight", title="No link here", body="Body.",
        actions=[{"type": "open_report"}],
    )
    assert card is None  # the store itself rejects open_report without a URL


def test_resolve_applies_task_and_text_overrides(store):
    card = _insight(store)
    action = notification_actions.resolve_action(
        card, "run_deep_think", task="  A deeper   look  "
    )
    assert action["task"] == "A deeper look"
    read = notification_actions.resolve_action(card, "read_aloud", text="Custom words")
    assert read["text"] == "Custom words"


# ---------------------------------------------------------------------------
# Execution and recording
# ---------------------------------------------------------------------------

def test_read_aloud_speaks_and_marks_done(store, assistant):
    card = _insight(store)
    outcome = notification_actions.run_card_action(store, assistant, card, "read_aloud")
    assert outcome["result"] == "Read it aloud."
    assistant.speak_proactive.assert_called_once()
    spoken = assistant.speak_proactive.call_args.args[0]
    assert "AC runtime up 40%" in spoken
    assert store.get(card["id"])["status"] == "done"


def test_read_aloud_uses_the_override_text(store, assistant):
    card = _insight(store)
    notification_actions.run_card_action(store, assistant, card, "read_aloud", text="Only this")
    assert assistant.speak_proactive.call_args.args[0] == "Only this"


def test_read_aloud_targets_the_named_satellite(store, assistant):
    # The dashboard names the playback speaker it connected, exactly like
    # the chat's /replay — a card tap must not fan out to every satellite.
    card = _insight(store)
    notification_actions.run_card_action(
        store, assistant, card, "read_aloud", satellite_id="browser-1"
    )
    assert assistant.speak_proactive.call_args.kwargs["satellite_id"] == "browser-1"


def test_read_aloud_voice_request_uses_the_requesting_satellite(store, assistant):
    # The spoken path has no request payload: the turn's satellite context
    # names the device that asked, so the reply is heard where it was asked.
    from core.satellite_context import current_satellite_id

    card = _insight(store)
    token = current_satellite_id.set("sat-voice")
    try:
        notification_actions.run_card_action(store, assistant, card, "read_aloud")
    finally:
        current_satellite_id.reset(token)
    assert assistant.speak_proactive.call_args.kwargs["satellite_id"] == "sat-voice"


def test_deep_think_action_queues_the_card_task(store, assistant):
    card = _insight(store)
    outcome = notification_actions.run_card_action(store, assistant, card, "run_deep_think")
    assistant.run_thinking_task.assert_called_once_with("Why did the guest AC run longer?")
    assert "job-12345678"[:8] in outcome["result"]
    assert store.get(card["id"])["status"] == "done"


def test_manual_proactive_report_stays_on_the_original_card(store, assistant):
    task = "Why did guest AC runtime increase?"
    card = store.create_card(
        kind="insight", title="AC runtime", body="Runtime increased.",
        evidence=[{"source": "get_energy_overview", "detail": "Guest AC runtime"}],
        actions=[{"type": "run_deep_think", "task": task}],
    )
    notification_actions.run_card_action(store, assistant, card, "run_deep_think", task="Different question")
    assistant.run_thinking_task.assert_called_once_with(task, origin_source="proactive")
    assert store.find_by_evidence("deep_think_queued", "job-12345678")["id"] == card["id"]


def test_dismiss_is_a_record_change_only(store, assistant):
    card = _insight(store)
    outcome = notification_actions.run_card_action(store, assistant, card, "dismiss")
    assert outcome == {"result": "Dismissed."}
    assert store.get(card["id"])["status"] == "dismissed"
    assistant.speak_proactive.assert_not_called()
    assistant.run_thinking_task.assert_not_called()


def test_open_report_marks_seen_and_returns_the_link(store, assistant):
    card = store.create_card(
        kind="insight",
        title="Report ready",
        body="The deep dive finished.",
        actions=[{"type": "open_report"}],
        report_url="/reports/fulloch-reports/20261201T150431123456Z-x-1a2b3c4d",
    )
    assert card is not None
    outcome = notification_actions.run_card_action(store, assistant, card, "open_report")
    assert outcome["report_url"] == card["report_url"]
    assert store.get(card["id"])["status"] == "seen"
    assistant.speak_proactive.assert_not_called()


def test_expired_cards_cannot_act(store, assistant):
    card = store.create_card(
        kind="insight", title="Old news", body="Gone stale.",
        actions=[{"type": "read_aloud"}], expires="2020-01-01T00:00:00Z",
    )
    assert card is not None
    # Any store read expires stale cards before they can act — routes and
    # tools always re-fetch, so the executor sees the expired status.
    stale = store.get(card["id"])
    assert stale["status"] == "expired"
    with pytest.raises(RuntimeError, match="expired"):
        notification_actions.run_card_action(store, assistant, stale, "read_aloud")
    assistant.speak_proactive.assert_not_called()


# ---------------------------------------------------------------------------
# The automation spike: opt-in creation, verified, with a draft fallback
# ---------------------------------------------------------------------------

AUTOMATION_YAML = "alias: Guest lights off\ntrigger:\n  - platform: time\n    at: '23:30'\naction:\n  - service: light.turn_off\n"


def _automation_card(store):
    card = store.create_card(
        kind="automation_suggestion",
        title="Guest lights off at 23:30",
        body="Three nights past midnight.",
        actions=[{"type": "create_automation", "automation_yaml": AUTOMATION_YAML}],
    )
    assert card is not None
    return card


def test_create_automations_reads_the_opt_in_flag(monkeypatch):
    monkeypatch.setattr("tools._config.config", {"proactive": {"create_automations": True}})
    assert notification_actions.create_automations_enabled() is True
    monkeypatch.setattr("tools._config.config", {"proactive": {"create_automations": False}})
    assert notification_actions.create_automations_enabled() is False
    # Missing block or missing key: disabled, never an error.
    monkeypatch.setattr("tools._config.config", {})
    assert notification_actions.create_automations_enabled() is False
    monkeypatch.setattr("tools._config.config", {"proactive": {}})
    assert notification_actions.create_automations_enabled() is False


def test_default_is_draft_only_and_never_touches_home_assistant(store, assistant, tmp_path, monkeypatch):
    from tools import notes_root

    vault = tmp_path / "vault"
    vault.mkdir()
    monkeypatch.setattr(notes_root, "get_notes_root", lambda: vault)
    spy = MagicMock()
    monkeypatch.setattr("tools.ha_automation.create_automation_from_yaml", spy)
    monkeypatch.setattr("tools._config.config", {})  # opt-in off

    card = _automation_card(store)
    outcome = notification_actions.run_card_action(store, assistant, card, "create_automation")
    assert "Nothing was created in Home Assistant" in outcome["result"]
    drafts = list((vault / "fulloch-automations").glob("*.yaml"))
    assert len(drafts) == 1
    assert drafts[0].read_text() == AUTOMATION_YAML
    spy.assert_not_called()
    assert store.get(card["id"])["status"] == "done"


def test_opt_in_success_reports_the_verified_creation(store, assistant, monkeypatch):
    monkeypatch.setattr("tools._config.config", {"proactive": {"create_automations": True}})
    created = MagicMock(return_value=(True, "Created the automation 'Guest lights off' in Home Assistant."))
    monkeypatch.setattr("tools.ha_automation.create_automation_from_yaml", created)
    card = _automation_card(store)
    outcome = notification_actions.run_card_action(store, assistant, card, "create_automation")
    assert outcome["result"].startswith("Created the automation")
    created.assert_called_once()
    assert created.call_args.args[1] == AUTOMATION_YAML
    assert store.get(card["id"])["status"] == "done"


def test_opt_in_failure_falls_back_to_a_reviewed_draft(store, assistant, tmp_path, monkeypatch):
    from tools import notes_root

    vault = tmp_path / "vault"
    vault.mkdir()
    monkeypatch.setattr(notes_root, "get_notes_root", lambda: vault)
    monkeypatch.setattr("tools._config.config", {"proactive": {"create_automations": True}})
    monkeypatch.setattr(
        "tools.ha_automation.create_automation_from_yaml",
        MagicMock(return_value=(False, "Home Assistant refused the automation (HTTP 400)")),
    )
    card = _automation_card(store)
    outcome = notification_actions.run_card_action(store, assistant, card, "create_automation")
    assert "Nothing was created in Home Assistant" in outcome["result"]
    assert len(list((vault / "fulloch-automations").glob("*.yaml"))) == 1
    assert store.get(card["id"])["status"] == "done"


def test_uncertain_write_cannot_be_repeated_after_restart(store, assistant, tmp_path, monkeypatch):
    card = _automation_card(store)
    monkeypatch.setattr("tools._config.config", {"proactive": {"create_automations": True}})
    write = MagicMock(return_value=(None, "read-back unavailable"))
    monkeypatch.setattr("tools.ha_automation.create_automation_from_yaml", write)
    outcome = notification_actions.run_card_action(store, assistant, card, "create_automation")
    assert "uncertain" in outcome["result"]
    for instance in (store, store_mod.NotificationStore(tmp_path / "notifications.json")):
        assert instance.get(card["id"])["write_result"] == outcome["result"]
        with pytest.raises(RuntimeError, match="pending"):
            notification_actions.run_card_action(instance, assistant, card, "create_automation")
    write.assert_called_once()


def test_concurrent_approval_and_persistence_failure(store, assistant, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    card = _automation_card(store)
    write = MagicMock(return_value="Saved")
    monkeypatch.setattr(notification_actions, "execute_card_action", write)

    def approve(_):
        try:
            return notification_actions.run_card_action(store, assistant, card, "create_automation")["result"]
        except RuntimeError:
            return "rejected"

    with monkeypatch.context() as patch:
        patch.setattr(store, "_persist", MagicMock(side_effect=OSError("disk full")))
        with pytest.raises(OSError):
            approve(0)
    write.assert_not_called()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(approve, range(8)))
    assert results.count("Saved") == 1
    write.assert_called_once()


def test_string_false_does_not_opt_in(monkeypatch):
    from core.proactive import ProactiveEngine, web_allowed

    monkeypatch.setattr("tools._config.config", {"proactive": {
        "enabled": "false", "allow_web": "false", "create_automations": "false"}})
    assert not web_allowed()
    assert not notification_actions.create_automations_enabled()
    assert not ProactiveEngine._settings()["enabled"]


def test_voice_write_requires_specific_review(tools, monkeypatch):
    card = _automation_card(store_mod.get_store())
    write = MagicMock(return_value="Draft saved")
    monkeypatch.setattr(notification_actions, "execute_card_action", write)
    tools.act_on_notification(card["id"], "create_automation")
    write.assert_not_called()
    assert "23:30" in tools.read_notification(card["id"])
    tools.act_on_notification(card["id"], "create_automation")
    write.assert_called_once()


def test_draft_writer_is_sandboxed_to_the_vault(store, assistant, tmp_path, monkeypatch):
    from tools import notes_root

    vault = tmp_path / "vault"
    vault.mkdir()
    monkeypatch.setattr(notes_root, "get_notes_root", lambda: vault)
    message = notification_actions.save_automation_draft({"title": "Guest Lights!"}, AUTOMATION_YAML)
    assert "fulloch-automations" in message
    drafts = list((vault / "fulloch-automations").glob("*.yaml"))
    assert len(drafts) == 1
    assert "guest-lights" in drafts[0].name


# ---------------------------------------------------------------------------
# The spoken tool surface (tools/notifications.py)
# ---------------------------------------------------------------------------

@pytest.fixture
def tools(monkeypatch, assistant):
    """The agent tools with the live assistant wired in."""
    from core import satellite_context
    from tools import notifications as notif_tools

    monkeypatch.setattr(satellite_context, "_current_assistant", assistant)
    return notif_tools


def test_list_notifications_shows_ids_and_offered_actions(tools):
    store_mod.get_store().create_card(
        kind="insight",
        title="AC runtime up 40%",
        body="The guest AC ran longer than its baseline.",
        actions=[{"type": "read_aloud"}, {"type": "dismiss"}],
    )
    listing = tools.list_notifications()
    assert "1 notification cards, 1 unread" in listing
    assert "n-" in listing
    assert "AC runtime up 40%" in listing
    assert "read_aloud, dismiss" in listing


def test_empty_inbox_is_reported_plainly(tools):
    assert tools.list_notifications() == "There are no notification cards yet."


def test_read_notification_returns_content_and_closes_the_card(tools):
    store = store_mod.get_store()
    card = _insight(store)
    result = tools.read_notification(card["id"])
    assert "AC runtime up 40%" in result
    assert "Read this to the user now." in result
    assert store.get(card["id"])["status"] == "done"


def test_voice_fact_approval_is_bound_to_recently_read_card(tools, monkeypatch, tmp_path):
    from tools import notes

    monkeypatch.setattr("tools.notes_root.get_notes_root", lambda: tmp_path)
    monkeypatch.setattr(notes, "_after_write", lambda path: None)
    store = store_mod.get_store()
    first, second = [
        store.create_card(kind="fact_suggestion", title="Remember?", body=fact,
                          actions=[{"type": "remember_fact", "fact": fact}])["id"]
        for fact in ("I prefer black coffee.", "I take the train to work.")
    ]
    tools.act_on_notification(first, "remember_fact")
    assert "coffee" in tools.read_notification(first)
    assert store.get(first)["status"] == "seen"
    tools.act_on_notification(second, "remember_fact")
    assert not notes.list_facts()
    assert "Saved" in tools.act_on_notification(first, "remember_fact")
    assert store.get(first)["status"] == "done"
    tools.act_on_notification(first, "remember_fact")
    assert [f["text"] for f in notes.list_facts()] == ["I prefer black coffee."]


def test_unknown_and_dead_cards_get_helpful_errors(tools):
    store = store_mod.get_store()
    card = _insight(store)
    missing = tools.read_notification("n-nosuchcard")
    assert "No notification card" in missing
    assert "list_notifications" in missing
    store.dismiss(card["id"])
    dead = tools.read_notification(card["id"])
    assert "dismissed" in dead


def test_act_on_notification_delegates_to_the_shared_executor(tools, assistant):
    store = store_mod.get_store()
    card = _insight(store)
    result = tools.act_on_notification(card["id"], "read_aloud")
    assert result == "Read it aloud."
    assistant.speak_proactive.assert_called_once()
    assert store.get(card["id"])["status"] == "done"


def test_act_on_notification_reports_failures_as_speech(tools):
    store = store_mod.get_store()
    card = _insight(store)
    result = tools.act_on_notification(card["id"], "add_todo")
    assert "could not be completed" in result
    assert store.get(card["id"])["status"] == "new"


def test_tools_without_a_live_assistant_say_so(monkeypatch):
    from core import satellite_context
    from tools import notifications as notif_tools

    monkeypatch.setattr(satellite_context, "_current_assistant", None)
    assert "not running" in notif_tools.read_notification("n-anything")
    assert "not running" in notif_tools.act_on_notification("n-anything", "read_aloud")
