"""Focused tests for the restricted Home Assistant integration API."""

import json
import threading
from threading import Event
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from core import notifications as store_mod
from core.satellite import SatelliteSession
from server.integration_api import create_integration_app
from server.lifecycle import READY, AppContext, Lifecycle


def _context() -> AppContext:
    assistant = MagicMock()
    assistant.get_state.return_value = "idle"
    assistant.active_thinking_task.return_value = None
    assistant.conversation_owner_id = None
    assistant.satellites = {}
    assistant.audio_capture.mic_globally_enabled = True
    return AppContext(lifecycle=Lifecycle(phase=READY), assistant=assistant)


def _client(monkeypatch):
    monkeypatch.setattr("server.integration_api.get_credential", lambda key: ["integration-token"])
    return TestClient(create_integration_app(_context()))


def test_private_jobs_inaccessible_after_disabling_household_mode(monkeypatch):
    monkeypatch.setattr("server.integration_api.get_credential", lambda key: ["integration-token"])
    monkeypatch.setattr("server.integration_api.household_enabled", lambda: False)
    context = _context()
    assistant = context.assistant
    assistant.thinking_jobs.owner_of.return_value = "alice"
    with TestClient(create_integration_app(context), headers={"Authorization": "Bearer integration-token"}) as client:
        assert client.get("/status").json()["thinking_job"] is None
        assistant.active_thinking_task.assert_called_once_with(skip_private=True)
        assert client.get("/thinking/private").status_code == 404
        assert client.post("/thinking/private/cancel").status_code == 404
    assistant.thinking_task_status.assert_not_called()
    assistant.cancel_thinking_task.assert_not_called()


def test_integration_api_exposes_only_hacs_routes(monkeypatch):
    client = _client(monkeypatch)
    paths = {route.path for route in client.app.routes}
    assert paths == {
        "/status",
        "/speak",
        "/chat",
        "/mic",
        "/notifications",
        "/satellite/{action}",
        "/thinking/run",
        "/thinking/{job_id}",
        "/thinking/{job_id}/cancel",
        "/stream",
    }
    assert client.get("/static/index.js").status_code == 401


def test_integration_api_requires_its_own_bearer_token(monkeypatch):
    client = _client(monkeypatch)
    assert client.get("/status").status_code == 401
    assert client.get("/status", headers={"Authorization": "Bearer satellite-token"}).status_code == 401

    response = client.get("/status", headers={"Authorization": "Bearer integration-token"})
    assert response.status_code == 200
    assert response.json()["state"] == "idle"


def test_integration_api_controls_mic_and_rejects_empty_speech(monkeypatch):
    client = _client(monkeypatch)
    headers = {"Authorization": "Bearer integration-token"}

    assert client.post("/mic", headers=headers, json={"enabled": False}).json() == {
        "ok": True,
        "mic_enabled": False,
    }
    assert client.post("/speak", headers=headers, json={"text": "  "}).status_code == 400


@pytest.fixture
def satellite_client(monkeypatch):
    monkeypatch.setattr("server.integration_api.get_credential", lambda key: ["integration-token"])
    context = _context()
    context.assistant.satellites = {
        "session-a": SatelliteSession(id="session-a", device_id="kitchen"),
        "session-b": SatelliteSession(id="session-b", device_id="office"),
    }
    context.assistant.activate_satellite_listening.return_value = (True, "")
    context.assistant.set_satellite_conversation_mode.return_value = (True, "")
    context.assistant.set_satellite_user_muted.return_value = (True, "")
    return TestClient(create_integration_app(context)), context.assistant


def test_satellite_actions_resolve_stable_ids_and_all(satellite_client):
    client, assistant = satellite_client
    headers = {"Authorization": "Bearer integration-token"}
    assert client.post("/satellite/activate_wakeword", headers=headers, json={"satellite_id": "kitchen"}).status_code == 200
    assistant.activate_satellite_listening.assert_called_once_with("session-a")
    assert client.post("/satellite/interrupt", headers=headers, json={}).status_code == 200
    assert {call.args[0] for call in assistant.interrupt_satellite.call_args_list} == {"session-a", "session-b"}
    assert client.post("/satellite/mute", headers=headers, json={"satellite_id": "office"}).status_code == 200
    assistant.set_satellite_user_muted.assert_called_once_with("session-b", True)


def test_conversation_requires_one_connected_satellite(satellite_client):
    client, assistant = satellite_client
    headers = {"Authorization": "Bearer integration-token"}
    assert client.post("/satellite/activate_conversation", headers=headers, json={}).status_code == 400
    assert client.post("/satellite/activate_conversation", headers=headers, json={"satellite_id": "missing"}).status_code == 404
    assert client.post("/satellite/activate_conversation", headers=headers, json={"satellite_id": "kitchen"}).status_code == 200
    assistant.set_satellite_conversation_mode.assert_called_once_with("session-a", True)
    assistant.send_satellite_control.assert_called_once()


def test_manual_listen_all_rejects_muted_satellite_before_acting(satellite_client):
    client, assistant = satellite_client
    assistant.satellites["session-b"].user_muted = True
    headers = {"Authorization": "Bearer integration-token"}
    assert client.post("/satellite/activate_wakeword", headers=headers, json={}).status_code == 409
    assistant.activate_satellite_listening.assert_not_called()


def test_replay_requires_previous_response(satellite_client):
    client, _ = satellite_client
    headers = {"Authorization": "Bearer integration-token"}
    assert client.post("/satellite/replay", headers=headers, json={}).status_code == 409


def test_targeted_speech_and_replay_use_stable_target(satellite_client):
    client, assistant = satellite_client
    headers = {"Authorization": "Bearer integration-token"}
    completed = Event()
    assistant.speak_proactive.side_effect = lambda *args, **kwargs: completed.set()
    assert client.post("/speak", headers=headers, json={"text": "Hello", "satellite_id": "kitchen"}).status_code == 200
    assert completed.wait(2)
    assistant.speak_proactive.assert_called_with("Hello", satellite_id="session-a", emit_event=True)
    completed.clear()
    on_turn = assistant.register_turn_listener.call_args.args[0]
    on_turn({"role": "assistant", "content": "Last reply"})
    assert client.post("/satellite/replay", headers=headers, json={"satellite_id": "office"}).status_code == 200
    assert completed.wait(2)
    assistant.speak_proactive.assert_called_with("Last reply", satellite_id="session-b", emit_event=False)


def test_status_lists_satellites_for_action_targeting(satellite_client):
    client, _ = satellite_client
    result = client.get("/status", headers={"Authorization": "Bearer integration-token"}).json()
    assert {sat["device_id"] for sat in result["satellites"]} == {"kitchen", "office"}


def test_notifications_endpoint_is_read_only_and_token_gated(monkeypatch):
    client = _client(monkeypatch)
    store = store_mod.get_store()
    card = store.create_card(
        kind="insight",
        title="AC runtime up 40%",
        body="The guest AC ran longer than its baseline this week.",
        actions=[{"type": "read_aloud"}],
    )
    assert card is not None

    # No token -> rejected by the shared middleware.
    assert client.get("/notifications").status_code == 401

    headers = {"Authorization": "Bearer integration-token"}
    payload = client.get("/notifications", headers=headers).json()
    assert payload["unread"] == 1
    assert [c["id"] for c in payload["cards"]] == [card["id"]]
    store.create_card(
        kind="fact_suggestion", title="Remember this fact?", body="I like black coffee.",
        evidence=[{"source": "search_notes", "ref": "private.md", "detail": "coffee"}],
        actions=[{"type": "remember_fact", "fact": "I like black coffee."}],
    )
    payload = client.get("/notifications", headers=headers).json()
    assert payload["unread"] == 2
    assert "coffee" not in str(payload) and "private.md" not in str(payload)
    # The integration API exposes no way to act on a card.
    assert client.post(f"/notifications/{card['id']}/action", headers=headers, json={"type": "read_aloud"}).status_code == 404


@pytest.fixture
def live_server(monkeypatch):
    """A real loopback uvicorn server: TestClient buffers whole responses, so
    the SSE stream can only be observed over an actual socket connection."""
    import time

    import httpx
    import uvicorn

    monkeypatch.setattr("server.integration_api.get_credential", lambda key: ["integration-token"])
    server = uvicorn.Server(
        uvicorn.Config(create_integration_app(_context()), host="127.0.0.1", port=0, log_level="critical"),
    )
    thread = threading.Thread(target=server.run, daemon=True, name="integration-test-server")
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started, "test server did not start"
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10.0)
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def test_stream_mirrors_notification_created(live_server):
    store = store_mod.get_store()
    headers = {"Authorization": "Bearer integration-token"}
    received = []

    def consume():
        with live_server.stream("GET", "/stream", headers=headers) as response:
            assert response.status_code == 200
            for line in response.iter_lines():
                if line.startswith("data: "):
                    received.append(json.loads(line[len("data: "):]))
                    return

    worker = threading.Thread(target=consume, daemon=True)
    worker.start()
    # Give the SSE generator a moment to subscribe before the card is filed.
    Event().wait(0.5)
    card = store.create_card(
        kind="event",
        title="Front gate left open",
        body="The gate has been open for 20 minutes.",
        actions=[{"type": "dismiss"}],
    )
    assert card is not None
    worker.join(timeout=10)
    assert received, "no SSE event reached the subscriber"
    event = received[0]
    assert event["type"] == "notification_created"
    assert event["card"]["id"] == card["id"]
    assert event["unread"] >= 1
