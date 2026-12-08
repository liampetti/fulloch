"""Test the isolated app-only gate, not a running listener."""

import pytest
from fastapi import FastAPI, Request, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from server.mobile_app_credentials import MobileAppCredentials
from server.mobile_dashboard_gate import MobileDashboardGate, mobile_host_origin


@pytest.fixture
def app(tmp_path):
    credentials = MobileAppCredentials(tmp_path)
    device_id, token = credentials.issue("Phone")
    dashboard = FastAPI()

    @dashboard.get("/")
    async def get(request: Request):
        return {"device": request.state.mobile_device_id}

    @dashboard.post("/")
    async def post():
        return {"ok": True}

    @dashboard.websocket("/ws")
    async def websocket(ws: WebSocket):
        await ws.accept()
        await ws.send_text(ws.state.mobile_device_id)
        await ws.receive_text()

    gated = MobileDashboardGate(dashboard, credentials, port=8766)
    return TestClient(
        gated, base_url="http://192.168.1.20:8766", client=("192.168.1.10", 12345),
    ), credentials, device_id, token


def test_requires_valid_credential_and_rechecks_revocation(app):
    client, store, device, token = app
    assert client.get("/").status_code == 401
    assert client.get("/", headers={"Cookie": "fulloch_mobile=wrong"}).status_code == 401
    headers = {"Cookie": f"fulloch_mobile={token}"}
    assert client.get("/", headers=headers).json() == {"device": device}
    assert store.revoke(device)
    assert client.get("/", headers=headers).status_code == 401


def test_rejects_cross_origin_and_ambiguous_cookie(app):
    client, _store, _device, token = app
    cookie = f"fulloch_mobile={token}"
    assert client.post("/", headers={"Cookie": cookie}).status_code == 401
    assert client.post("/", headers={"Cookie": cookie, "Origin": "http://evil.example"}).status_code == 401
    assert client.post("/", headers={
        "Cookie": cookie, "Origin": "http://192.168.1.20:8766",
    }).status_code == 200
    assert client.get("/", headers={"Cookie": f"{cookie}; fulloch_mobile={token}"}).status_code == 401
    assert client.get("/", headers={"Cookie": cookie, "Host": "evil.example"}).status_code == 401
    assert client.get("/", headers={
        "Cookie": cookie, "Host": "evil.example:8766",
        "X-Forwarded-Host": "192.168.1.20:8766",
    }).status_code == 401
    assert client.get("/", headers={"Cookie": cookie, "Origin": "null"}).status_code == 401
    assert client.get("/", headers={"Cookie": cookie, "Host": "192.168.1.20:9999"}).status_code == 401
    assert client.post("/", headers={
        "Cookie": cookie, "Origin": "http://192.168.1.21:8766",
    }).status_code == 401
    assert client.get("/", headers={"Cookie": cookie, "Host": "10.0.0.2:8766"}).status_code == 200


def test_websocket_auth_origin_and_revocation_on_new_connections(app):
    client, store, device, token = app
    headers = {"Cookie": f"fulloch_mobile={token}", "Origin": "http://192.168.1.20:8766"}
    url = "ws://192.168.1.20:8766/ws"
    with client.websocket_connect(url, headers=headers) as ws:
        assert ws.receive_text() == device
        assert store.revoke(device)
        with pytest.raises(WebSocketDisconnect):
            ws.receive_text()
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(url, headers={"Cookie": f"fulloch_mobile={token}"}):
            pass
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(url, headers={**headers, "Origin": "http://evil.example"}):
            pass
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(url, headers=headers):
            pass


@pytest.mark.parametrize("host", [
    b"example.com:8766", b"8.8.8.8:8766", b"127.0.0.1:8766",
    b"192.168.001.20:8766", b"192.168.1.20", b"192.168.1.20:08766",
    b"192.168.1.20:8766:8766", b"192.168.1.20:8766/path",
    b"user@192.168.1.20:8766", b"[::1]:8766", b"\xff",
])
def test_host_rejects_non_private_or_ambiguous_authorities(host):
    assert mobile_host_origin([host], 8766) is None


def test_host_supports_private_addresses_and_default_port():
    assert mobile_host_origin([b"192.168.1.20:8766"], 8766) == b"http://192.168.1.20:8766"
    assert mobile_host_origin([b"10.0.0.2"], 80) == b"http://10.0.0.2"
    assert mobile_host_origin([b"10.0.0.2:80"], 80) == b"http://10.0.0.2"
    assert mobile_host_origin([b"10.0.0.2:80", b"10.0.0.2:80"], 80) is None
