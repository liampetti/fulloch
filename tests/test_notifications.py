"""Notification card store, dashboard routes, and the Deep Think hook."""

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from core import notifications as store_mod
from core import thinking_reports as reports
from core.background_jobs import BackgroundJob, JobSnapshot, JobStatus
from server.dashboard import create_app
from server.lifecycle import READY, AppContext, Lifecycle

REPORT_NOTE = "fulloch-reports/20261201T150431123456Z-compare-solar-costs-12acf010"


@pytest.fixture
def store(tmp_path):
    return store_mod.NotificationStore(tmp_path / "notifications.json")


# ---------------------------------------------------------------------------
# Card validation
# ---------------------------------------------------------------------------

def test_valid_card_is_normalised(store):
    card = store.create_card(
        kind="insight",
        title="  AC runtime is   up 40% this week  ",
        body="Two sentences.",
        evidence=[{"source": "entity_history", "ref": "climate.guest", "detail": "40%"}],
        actions=[{"type": "read_aloud"}, {"type": "dismiss"}],
    )
    assert card is not None
    assert card["title"] == "AC runtime is up 40% this week"
    assert card["status"] == "new"
    assert card["id"].startswith("n-")
    assert [a["type"] for a in card["actions"]] == ["read_aloud", "dismiss"]
    assert card["evidence"][0]["ref"] == "climate.guest"


@pytest.mark.parametrize("overrides", [
    {"kind": "rumour"},                      # unknown kind
    {"title": ""},                            # no title
    {"actions": [{"type": "reboot_house"}]},  # action outside the allow-list
    {"actions": [{"type": "add_calendar_event", "summary": "x", "date": "next friday"}]},
    {"actions": [{"type": "add_todo"}]},      # missing item
    {"actions": [{"type": "create_automation", "automation_yaml": "   "}]},
    {"report_url": "/reports/secret/file"},   # off-vault report link
    {"actions": [{"type": "open_report"}]},   # open_report without a report URL
    {"expires": "tomorrow"},
])
def test_invalid_cards_are_rejected(store, overrides):
    payload = {"kind": "insight", "title": "Valid title", "body": "Valid body.", **overrides}
    assert store_mod.validate_card(payload) is None
    assert store.create_card(**payload) is None


def test_report_card_may_have_empty_body_but_links_a_report(store):
    card = store.create_card(
        kind="report",
        title="Solar costs report",
        body="",
        report_url=f"/reports/{REPORT_NOTE}",
        actions=[{"type": "open_report"}],
    )
    assert card is not None
    assert card["report_url"] == f"/reports/{REPORT_NOTE}"


def test_oversized_fields_are_truncated_not_rejected(store):
    card = store.create_card(
        kind="insight", title="T" * 500, body="B" * 5000,
        actions=[{"type": "create_automation", "automation_yaml": "y" * 5000}],
    )
    assert card is None  # oversized automation YAML rejects the card
    card = store.create_card(kind="insight", title="T" * 500, body="B" * 5000)
    assert card is not None
    assert len(card["title"]) == store_mod.MAX_TITLE_CHARS
    assert len(card["body"]) == store_mod.MAX_BODY_CHARS


def test_card_carries_a_validated_chart_artifact(store):
    chart = {
        "type": "temperature_history",
        "title": "Guest AC",
        "unit": "°C",
        "current": 22.5, "min": 19.0, "max": 24.0, "target": 23.0,
        "points": [{"time": "2027-01-01T10:00:00+00:00", "value": 22.5}],
    }
    card = store.create_card(kind="insight", title="AC held overnight", body="x", artifact=chart)
    assert card is not None
    assert card["artifact"] == chart
    # The artifact survives a store round-trip (rehydration revalidates it).
    reloaded = store_mod.NotificationStore(store._path)
    assert reloaded.list_cards()[0][0]["artifact"] == chart


def test_malformed_chart_is_dropped_but_the_card_stands(store):
    base = {"kind": "insight", "title": "AC held overnight", "body": "x"}
    for chart in [
        {"type": "unknown_chart", "title": "x", "points": []},
        {"type": "temperature_history", "title": "", "points": [{"time": "t", "value": 1.0}]},
        {"type": "temperature_history", "title": "AC", "current": 1.0, "min": 0.0, "max": 2.0,
         "points": [{"time": "t", "value": "not a number"}]},
        {"type": "light_history", "title": "Lamp", "points": [{"time": "t", "on": "yes"}]},
        {"type": "temperature_history", "title": "AC", "current": True, "min": 0.0, "max": 2.0,
         "points": [{"time": "t", "value": 1.0}]},
    ]:
        payload = {**base, "artifact": chart}
        card = store_mod.validate_card(payload)
        assert card is not None  # the card itself is still valid
        assert card["artifact"] is None
    assert store.create_card(**base, artifact={"type": "nonsense"})["artifact"] is None


def test_cards_without_charts_carry_none(store):
    card = store.create_card(kind="insight", title="No chart", body="x")
    assert card["artifact"] is None


# ---------------------------------------------------------------------------
# Store behaviour: dedup, expiry, trimming, persistence, listeners
# ---------------------------------------------------------------------------

def test_fingerprint_dedup_within_window(store, monkeypatch):
    first = store.create_card(kind="insight", title="AC up", body="x", fingerprint="fp-1")
    second = store.create_card(kind="insight", title="AC up", body="x", fingerprint="fp-1")
    assert first["id"] == second["id"]
    assert len(store.list_cards()[0]) == 1

    monkeypatch.setattr(store_mod, "DEDUPE_WINDOW_S", -3600)  # window already passed
    third = store.create_card(kind="insight", title="AC up", body="x", fingerprint="fp-1")
    assert third["id"] != first["id"]


def test_expired_cards_leave_the_inbox(store):
    store.create_card(kind="event", title="Market day", body="Saturday", expires="2000-01-01")
    cards, unread = store.list_cards()
    assert cards == []
    assert unread == 0


def test_store_trims_to_configured_max_cards(store, monkeypatch):
    monkeypatch.setattr(store_mod, "_proactive_config", lambda: {"max_cards": 5})
    for i in range(9):
        store.create_card(kind="insight", title=f"card {i}", body="body")
    cards, _ = store.list_cards(include_dismissed=True)
    assert len(cards) == 5
    assert cards[0]["title"] == "card 8"  # newest first


def test_cards_expire_after_retain_days_even_when_unread(store):
    # Insight cards must leave the inbox once they age out, whether or not
    # the user ever opened them — otherwise the view piles up with stale
    # cards between deep think runs.
    from datetime import timedelta

    fresh = store.create_card(kind="insight", title="Fresh", body="body")
    aged = store.create_card(kind="insight", title="Aged", body="body")
    store.mark_seen(fresh["id"])  # seen, not new: still subject to retention
    for card in store._cards:
        if card["id"] == aged["id"]:
            card["created"] = (store_mod._now() - timedelta(days=15)).isoformat()
    store._persist()

    cards, unread = store.list_cards(include_dismissed=True)
    assert [c["title"] for c in cards] == ["Fresh"]
    assert unread == 0
    assert store.get(aged["id"]) is None


def test_store_persists_survives_corruption_and_reloads(store, tmp_path):
    card = store.create_card(kind="insight", title="Kept", body="body")
    path = tmp_path / "notifications.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["version"] == 1
    payload["cards"].append({"id": "n-bad", "kind": "nope", "status": "new"})
    path.write_text(json.dumps(payload), encoding="utf-8")

    reloaded = store_mod.NotificationStore(path)
    cards, _ = reloaded.list_cards()
    assert [c["id"] for c in cards] == [card["id"]]

    path.write_text("{not json", encoding="utf-8")
    assert store_mod.NotificationStore(path).list_cards()[0] == []


def test_listener_fires_on_create_and_status_changes(store):
    seen = []
    store.set_listener(seen.append)
    card = store.create_card(kind="insight", title="Hello", body="body")
    store.mark_seen(card["id"])
    store.dismiss(card["id"])
    assert [c["title"] for c in seen] == ["Hello", "Hello", "Hello"]
    assert [c["status"] for c in seen] == ["new", "seen", "dismissed"]


def test_listener_failure_never_breaks_the_store(store):
    def boom(_card):
        raise RuntimeError("broadcast down")

    store.set_listener(boom)
    assert store.create_card(kind="insight", title="Hello", body="body") is not None


def test_integration_listener_fires_alongside_the_dashboard_listener(store):
    dashboard, mirrored = [], []
    store.set_listener(dashboard.append)
    store.set_integration_listener(mirrored.append)
    card = store.create_card(kind="insight", title="Hello", body="body")
    store.mark_seen(card["id"])
    assert [c["title"] for c in dashboard] == ["Hello", "Hello"]
    assert [c["title"] for c in mirrored] == ["Hello"]


def test_one_listener_failing_never_breaks_the_other(store):
    seen = []

    def boom(_card):
        raise RuntimeError("integration down")

    store.set_integration_listener(boom)
    store.set_listener(seen.append)
    assert store.create_card(kind="insight", title="Hello", body="body") is not None
    assert [c["title"] for c in seen] == ["Hello"]


def test_actions_on_missing_or_expired_cards(store):
    assert store.mark_seen("n-nope") is False
    card = store.create_card(kind="insight", title="Old", body="body", expires="2000-01-01")
    assert store.get(card["id"])["status"] == "expired"
    assert store.dismiss(card["id"]) is False


# ---------------------------------------------------------------------------
# Deep Think completion hook
# ---------------------------------------------------------------------------

@pytest.fixture
def report_env(tmp_path, monkeypatch):
    monkeypatch.setattr(reports.notes_root, "get_notes_root", lambda: tmp_path)
    monkeypatch.setattr(reports.notes, "_after_write", lambda _path: None)

    class ImmediateThread:
        def __init__(self, *, target, daemon, name):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(reports.threading, "Thread", ImmediateThread)
    return tmp_path


def _ready_job(report_env):
    job = BackgroundJob(
        "12acf010", JobSnapshot("Compare solar costs", origin_source="integration"),
        status=JobStatus.READY, summary="# Solar\n\nCosts fell 20%.\n",
    )
    job.note_id = reports.save_report(job)
    return job


def test_completed_report_files_a_notification_card(report_env, monkeypatch):
    monkeypatch.setenv("FULLOCH_NOTIFICATIONS", str(report_env / "notifications.json"))
    job = _ready_job(report_env)
    reports.publish_status(
        job, completed_reports={}, record_history=MagicMock(), dispatch_event=MagicMock(),
        emit_turn_event=MagicMock(), speak_proactive=MagicMock(),
    )
    cards, unread = store_mod.get_store().list_cards()
    assert len(cards) == 1
    card = cards[0]
    assert card["kind"] == "report"
    assert card["title"] == job.display_title()
    assert card["report_url"] == f"/reports/{job.note_id}"
    assert [a["type"] for a in card["actions"]] == ["open_report", "read_aloud"]
    assert unread == 1

    # Republishing the same job must not duplicate the card.
    reports.publish_status(
        job, completed_reports={}, record_history=MagicMock(), dispatch_event=MagicMock(),
        emit_turn_event=MagicMock(), speak_proactive=MagicMock(),
    )
    assert store_mod.get_store().list_cards()[0] == cards


def test_failed_report_files_no_card(report_env, monkeypatch):
    monkeypatch.setenv("FULLOCH_NOTIFICATIONS", str(report_env / "notifications.json"))
    job = _ready_job(report_env)
    job.status = JobStatus.FAILED
    reports.publish_status(
        job, completed_reports={}, record_history=MagicMock(), dispatch_event=MagicMock(),
        emit_turn_event=MagicMock(), speak_proactive=MagicMock(),
    )
    assert store_mod.get_store().list_cards()[0] == []


# ---------------------------------------------------------------------------
# Dashboard routes
# ---------------------------------------------------------------------------

def _build_app(tmp_path, assistant=None):
    config = tmp_path / "config.yml"
    config.write_text("general: {}\n", encoding="utf-8")
    assistant = assistant or SimpleNamespace(
        register_turn_listener=lambda _cb: None, _history=[],
        _turn_lock=threading.Lock(), _turn_arbiter=SimpleNamespace(owner=None),
        speak_proactive=MagicMock(), run_thinking_task=MagicMock(return_value={"id": "job12345678"}),
    )
    context = AppContext(lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(config))
    return create_app(context=context), assistant


def _app(tmp_path, assistant=None):
    app, assistant = _build_app(tmp_path, assistant)
    return TestClient(app), assistant


def test_notifications_start_empty(tmp_path):
    client, _ = _app(tmp_path)
    body = client.get("/notifications").json()
    assert body == {"cards": [], "unread": 0}


def test_concurrent_approvals_persist_one_fact(store, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from tools import notes

    monkeypatch.setattr("tools.notes_root.get_notes_root", lambda: tmp_path)
    monkeypatch.setattr(notes, "_after_write", lambda path: None)
    fact = "I prefer black coffee."
    card = store.create_card(kind="fact_suggestion", title="Remember?", body=fact,
                             actions=[{"type": "remember_fact", "fact": fact}])
    barrier = threading.Barrier(2)

    def approve():
        barrier.wait(timeout=5)
        try:
            return store.approve_fact(card["id"])
        except RuntimeError:
            return "closed"

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(approve) for _ in range(2)]
        assert sorted(f.result() for f in futures) == ["Saved to Facts.", "closed"]
    assert [f["text"] for f in notes.list_facts()] == [fact]
    assert store_mod.NotificationStore(tmp_path / "notifications.json").get(card["id"])["status"] == "done"


def test_fact_review_edit_save_and_expiry(tmp_path, monkeypatch):
    from datetime import date

    from tools import notes

    monkeypatch.setattr("tools.notes_root.get_notes_root", lambda: tmp_path)
    monkeypatch.setattr(notes, "_after_write", lambda path: None)
    monkeypatch.setattr(notes, "_semantic_search", lambda q: [])
    client, assistant = _app(tmp_path)
    store = store_mod.get_store()
    fact = "I am staying in Melbourne."
    card = store.create_card(
        kind="fact_suggestion", title="Remember?", body=fact,
        actions=[{"type": "read_aloud"}, {"type": "remember_fact", "fact": fact, "until": "2099-01-31"}],
    )
    endpoint = f"/notifications/{card['id']}/action"
    assert client.post(endpoint, json={"type": "read_aloud"}).status_code == 200
    assistant.speak_proactive.assert_called_once()
    assert store.get(card["id"])["status"] == "seen" and not notes.list_facts()
    assert client.post(endpoint, json={"type": "remember_fact", "text": "Bad\nsecond line"}).status_code == 422
    payload = {"type": "remember_fact", "text": "I am staying in Sydney."}
    with monkeypatch.context() as patch:
        patch.setattr("tools.notes_storage.write_atomic", MagicMock(side_effect=OSError("disk full")))
        assert client.post(endpoint, json=payload).status_code == 500
    assert store.get(card["id"])["status"] == "seen" and not notes.list_facts()
    assert client.post(endpoint, json=payload).status_code == 200
    assert client.post(endpoint, json=payload).status_code == 409
    assert store.get(card["id"])["status"] == "done"
    assert [f["text"] for f in notes.list_facts()] == ["[until 2099-01-31] I am staying in Sydney."]
    assert "Sydney" in notes.search_notes("Sydney")
    monkeypatch.setattr("utils.local_time.today", lambda: date(2099, 2, 1))
    assert not notes.recall_facts() and "staying" not in notes.search_notes("Sydney")


def test_fact_review_rechecks_existing_facts_before_approval(tmp_path, monkeypatch):
    from tools import notes

    monkeypatch.setattr("tools.notes_root.get_notes_root", lambda: tmp_path)
    monkeypatch.setattr(notes, "_after_write", lambda path: None)
    client, _ = _app(tmp_path)
    card = client.post("/notifications/test", json={"kind": "fact_suggestion"}).json()["card"]
    notes.remember_fact("I avoid black coffee.")
    endpoint = f"/notifications/{card['id']}/action"
    assert client.post(endpoint, json={"type": "remember_fact"}).status_code == 422
    assert len(notes.list_facts()) == 1
    store_mod.get_store().dismiss(card["id"])
    assert client.post(endpoint, json={"type": "remember_fact"}).status_code == 409


def test_test_endpoint_injects_a_sample_card(tmp_path):
    client, _ = _app(tmp_path)
    created = client.post("/notifications/test", json={"kind": "insight"}).json()
    assert created["card"]["kind"] == "insight"
    listing = client.get("/notifications").json()
    assert len(listing["cards"]) == 1
    assert listing["unread"] == 1
    assert client.get("/notifications?summary=1").json() == {"unread": 1}


def test_read_and_dismiss_flows(tmp_path):
    client, _ = _app(tmp_path)
    card_id = client.post("/notifications/test", json={}).json()["card"]["id"]
    assert client.post(f"/notifications/{card_id}/read").status_code == 200
    listing = client.get("/notifications").json()
    assert listing["cards"][0]["status"] == "seen"
    assert listing["unread"] == 0

    assert client.post(f"/notifications/{card_id}/dismiss").status_code == 200
    assert client.get("/notifications").json()["cards"] == []
    assert client.post(f"/notifications/{card_id}/dismiss").status_code == 409
    assert client.post("/notifications/n-missing/read").status_code == 404


def test_action_endpoint_validates_allowlist_and_card(tmp_path):
    client, _ = _app(tmp_path)
    card_id = client.post("/notifications/test", json={}).json()["card"]["id"]
    # Type outside the allow-list.
    assert client.post(f"/notifications/{card_id}/action", json={"type": "reboot_house"}).status_code == 422
    # Valid type the card does not offer.
    assert client.post(f"/notifications/{card_id}/action", json={"type": "add_todo", "item": "x"}).status_code == 422


def test_read_aloud_action_speaks_and_closes_the_card(tmp_path):
    client, assistant = _app(tmp_path)
    card_id = client.post("/notifications/test", json={}).json()["card"]["id"]
    response = client.post(f"/notifications/{card_id}/action", json={"type": "read_aloud"})
    assert response.status_code == 200
    assert response.json()["ok"] is True
    assistant.speak_proactive.assert_called_once()
    spoken = assistant.speak_proactive.call_args.args[0]
    assert "Sample insight" in spoken
    assert client.get("/notifications").json()["cards"][0]["status"] == "done"


def test_deep_think_action_queues_a_job(tmp_path):
    client, assistant = _app(tmp_path)
    store = store_mod.get_store()
    card = store.create_card(
        kind="insight", title="Compare solar installers", body="Worth a deeper look.",
        actions=[{"type": "run_deep_think", "task": "Compare solar installers in detail"}],
    )
    response = client.post(f"/notifications/{card['id']}/action", json={"type": "run_deep_think"})
    assert response.status_code == 200
    assistant.run_thinking_task.assert_called_once_with("Compare solar installers in detail")
    assert "job" in response.json()["result"]
    assert client.get("/notifications").json()["cards"][0]["status"] == "done"


def test_create_automation_action_saves_a_draft_and_guides(tmp_path, monkeypatch):
    from tools import notes_root

    vault = tmp_path / "vault"
    vault.mkdir()
    monkeypatch.setattr(notes_root, "get_notes_root", lambda: vault)
    client, _ = _app(tmp_path)
    # _app() bound the singleton store to tmp_path/notifications.json (the
    # route's config-relative path); reuse the same instance.
    store = store_mod.get_store()
    card = store.create_card(
        kind="automation_suggestion",
        title="Guest lights off at 23:30",
        body="Three nights past midnight.",
        actions=[{"type": "create_automation", "automation_yaml": "alias: Guest lights\ntrigger: []\n"}],
    )
    response = client.post(f"/notifications/{card['id']}/action", json={"type": "create_automation"})
    assert response.status_code == 200
    result = response.json()["result"]
    assert "fulloch-automations" in result
    drafts = list((vault / "fulloch-automations").glob("*.yaml"))
    assert len(drafts) == 1
    assert "Guest lights" in drafts[0].read_text(encoding="utf-8")
    assert client.get("/notifications").json()["cards"][0]["status"] == "done"


def test_open_report_action_returns_validated_link(tmp_path):
    client, _ = _app(tmp_path)
    store = store_mod.get_store()
    card = store.create_card(
        kind="report", title="Solar report", body="",
        report_url=f"/reports/{REPORT_NOTE}", actions=[{"type": "open_report"}],
    )
    response = client.post(f"/notifications/{card['id']}/action", json={"type": "open_report"})
    assert response.status_code == 200
    assert response.json()["report_url"] == f"/reports/{REPORT_NOTE}"


def test_expired_card_action_is_refused(tmp_path):
    client, _ = _app(tmp_path)
    store = store_mod.get_store()
    card = store.create_card(
        kind="event", title="Market day", body="Saturday",
        expires="2000-01-01", actions=[{"type": "read_aloud"}],
    )
    response = client.post(f"/notifications/{card['id']}/action", json={"type": "read_aloud"})
    assert response.status_code == 409


def test_unauthenticated_requests_are_rejected(tmp_path):
    config = tmp_path / "config2.yml"
    config.write_text("general: {}\n", encoding="utf-8")
    ctx = AppContext(lifecycle=Lifecycle(phase=READY), assistant=SimpleNamespace(
        register_turn_listener=lambda _cb: None, _history=[],
        _turn_lock=threading.Lock(), _turn_arbiter=SimpleNamespace(owner=None),
    ), config_path=str(config))
    ctx.dashboard_password_hash = "pbkdf2:fake"
    locked = TestClient(create_app(context=ctx))
    assert locked.get("/notifications").status_code == 401
    assert locked.post("/notifications/test", json={}).status_code == 401


def test_new_cards_reach_the_live_stream(tmp_path):
    app, _ = _build_app(tmp_path)

    async def exercise():
        class ConnectedRequest:
            async def is_disconnected(self):
                return False

        stream = await next(
            route.endpoint for route in app.routes if route.path == "/stream"
        )(ConnectedRequest())
        try:
            assert await asyncio.wait_for(anext(stream.body_iterator), timeout=1) == ": connected\n\n"
            store_mod.get_store().create_card(
                kind="insight", title="Live card", body="broadcast me",
            )
            frame = await asyncio.wait_for(anext(stream.body_iterator), timeout=1)
            event = json.loads(frame.removeprefix("data: "))
            assert event["role"] == "notification"
            assert event["card"]["title"] == "Live card"
            assert event["unread"] == 1
        finally:
            await stream.body_iterator.aclose()

    asyncio.run(exercise())
