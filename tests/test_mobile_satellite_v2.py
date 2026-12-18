"""Mobile satellite authorization is distinct from app pairing and hardware tokens."""

import queue
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from server.dashboard import create_app
from server.mobile_app_credentials import MobileAppCredentials
from server.mobile_dashboard_gate import MobileDashboardGate


@pytest.mark.parametrize("label,platform", [("Android: Pixel 9", "android"), ("iOS: iPhone", "ios"), ("Tablet", "mobile")])
def test_https_mobile_grant_and_satellite_require_separate_tokens(tmp_path, monkeypatch, label, platform):
    monkeypatch.setattr("server.config_store.read_config", lambda *args, **kwargs: {})
    credentials = MobileAppCredentials(tmp_path)
    device_id, app_token = credentials.issue(label)
    assistant = MagicMock()
    assistant.satellites = {}

    def connect(satellite_id, **_kwargs):
        assistant.satellites[satellite_id] = SimpleNamespace(conversation_mode=False, control_sink=None)
        return queue.Queue()

    assistant.connect_satellite.side_effect = connect
    dashboard = create_app(assistant)
    dashboard.state.mobile_management = (None, credentials)
    client = TestClient(dashboard, base_url="https://example.test")
    headers = {
        "cookie": f"fulloch_mobile={app_token}",
        "origin": "https://example.test",
        "authorization": f"Bearer {app_token}",
        "x-fulloch-satellite": "confirm",
    }
    response = client.post("/mobile/satellite/authorization", headers=headers)
    assert response.status_code == 200
    grant = response.json()["token"]
    hello = {
        "type": "satellite.hello", "token": grant,
        "protocol": {"name": "satellite-v2", "major": 2, "minor": 4},
        "device": {"id": device_id, "name": "living_room"}, "capabilities": {"manual_control": True},
    }
    with client.websocket_connect("wss://example.test/ws/satellite-v2", headers=headers) as ws:
        ws.send_json(hello)
        welcome = ws.receive_json()
        assert welcome["type"] == "satellite.welcome"
        info = assistant.satellites[welcome["session_id"]].device_info
        assert info["platform"] == platform
        assert info["secure"] and info["manual_control"]
        assert label not in info.values()
        assert credentials.revoke_satellite(device_id)
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    assert credentials.authenticate(app_token) == device_id


def test_mobile_satellite_requires_separate_grant_and_revokes_live(tmp_path, monkeypatch):
    monkeypatch.setattr("server.config_store.read_config", lambda *args, **kwargs: {})
    credentials = MobileAppCredentials(tmp_path)
    device_id, app_token = credentials.issue("Phone")
    assistant = MagicMock()
    assistant.connect_satellite.return_value = queue.Queue()
    assistant.satellites = {}
    def connect(satellite_id, **_kwargs):
        assistant.satellites[satellite_id] = SimpleNamespace(conversation_mode=False, control_sink=None)
        return queue.Queue()
    assistant.connect_satellite.side_effect = connect
    assistant.activate_satellite_listening.return_value = (True, "")
    dashboard = create_app(assistant)
    gated = MobileDashboardGate(dashboard, credentials, port=8766)
    finished = threading.Event()

    async def tracked(scope, receive, send):
        try:
            await gated(scope, receive, send)
        finally:
            finished.set()

    client = TestClient(
        tracked,
        base_url="http://192.168.1.20:8766", client=("192.168.1.10", 12345),
    )
    headers = {"Cookie": f"fulloch_mobile={app_token}", "Origin": "http://192.168.1.20:8766"}
    url = "ws://192.168.1.20:8766/ws/satellite-v2"

    def hello(token, device=device_id):
        return {
            "type": "satellite.hello", "token": token,
            "protocol": {"name": "satellite-v2", "major": 2, "minor": 4},
            "device": {"id": device, "name": "living_room"}, "capabilities": {"manual_control": True},
        }

    # The legacy hardware policy allows tokenless devices, but mobile pairing
    # must never silently inherit that policy.
    with client.websocket_connect(url, headers=headers) as ws:
        ws.send_json(hello(app_token))
        assert ws.receive_json()["code"] == "auth"
        assert finished.wait(3)
    response = client.post("/mobile/satellite/authorization", headers={
        **headers, "Authorization": f"Bearer {app_token}", "X-Fulloch-Satellite": "confirm",
    })
    assert response.status_code == 200
    assert response.json()["device_id"] == device_id
    grant = response.json()["token"]
    finished.clear()
    with client.websocket_connect(url, headers=headers) as ws:
        ws.send_json(hello(grant, "other-device"))
        assert ws.receive_json()["code"] == "auth"
        assert finished.wait(3)
    finished.clear()
    with client.websocket_connect(url, headers=headers) as ws:
        message = hello(grant)
        message["capabilities"] = {}
        ws.send_json(message)
        assert ws.receive_json()["type"] == "satellite.welcome"
        ws.send_json({"type": "satellite.manual_listen"})
        assert ws.receive_json()["code"] == "protocol"
        assert finished.wait(3)
    assistant.connect_satellite.reset_mock()
    finished.clear()
    with client.websocket_connect(url, headers=headers) as ws:
        ws.send_json(hello(grant))
        welcome = ws.receive_json()
        assert welcome["type"] == "satellite.welcome"
        assert welcome["manual_control"] is True
        assert assistant.connect_satellite.call_args.kwargs["device_id"] == device_id
        assert assistant.connect_satellite.call_args.kwargs["ha_area"] == "living_room"
        satellite_id = assistant.connect_satellite.call_args.args[0]
        ws.send_json({"type": "satellite.manual_listen"})
        assert ws.receive_json() == {"type": "satellite.manual_listen.result", "enabled": True, "message": ""}
        assistant.activate_satellite_listening.assert_called_once_with(satellite_id)
        assistant.satellites[satellite_id].control_sink.put_nowait({"type": "satellite.manual_speech_started"})
        assert ws.receive_json() == {"type": "satellite.manual_speech_started"}
        ws.send_json({"type": "satellite.interrupt"})
        # Wait until the server processes the interruption before revoking.
        ws.send_json({"type": "satellite.manual_listen"})
        assert ws.receive_json()["type"] == "satellite.manual_listen.result"
        assistant.interrupt_satellite.assert_called_once_with(satellite_id)
        assert credentials.revoke_satellite(device_id)
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
        assert finished.wait(3)
    assert credentials.authenticate(app_token) == device_id
