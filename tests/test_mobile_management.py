"""Mobile pairing secrets and revocation are restricted to HTTPS operators."""

import time
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from server.mobile_app_credentials import MobileAppCredentials
from server.mobile_dashboard_gate import MobileDashboardGate
from server.mobile_pairing_transactions import MobilePairingTransactions
from server.routes_mobile_management import register_mobile_management_routes


def test_management_requires_https_password_session_and_provisioning_header(tmp_path):
    tmp_path.chmod(0o700)
    credentials = MobileAppCredentials(tmp_path)
    transactions = MobilePairingTransactions(tmp_path)
    device_id, token = credentials.issue("Test phone")
    offer = transactions.start("192.168.1.4", "Test phone")
    context = SimpleNamespace(
        dashboard_password_hash="hash", sessions={"session": time.time()},
        config_path=str(tmp_path.parent / "config.yml"),
    )
    app = FastAPI()
    app.state.mobile_management = (transactions, credentials)
    register_mobile_management_routes(app, context)
    headers = {"x-fulloch-provisioning": "1"}
    cookies = {"fulloch_session": "session"}
    try:
        http = TestClient(app, base_url="http://testserver")
        https = TestClient(app, base_url="https://testserver")
        assert http.get("/mobile/manage", headers=headers, cookies=cookies).status_code == 403
        assert https.get("/mobile/manage", headers=headers).status_code == 401
        assert https.get("/mobile/manage", cookies=cookies).status_code == 403
        assert https.get("/mobile/manage", cookies=cookies, headers={
            **headers, "origin": "https://evil.example",
        }).status_code == 403
        response = https.get("/mobile/manage", headers=headers, cookies=cookies)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        data = response.json()
        assert data["devices"] == [{"id": device_id, "label": "Test phone", "satellite_authorized": False}]
        assert data["pending"][0]["id"] == offer[0]
        assert len(data["pending"][0]["code"]) == 6
        assert token not in response.text
        context.dashboard_password_hash = None
        assert https.get("/mobile/manage", headers=headers, cookies=cookies).status_code == 403
        context.dashboard_password_hash = "hash"
        assert http.delete(f"/mobile/manage/{device_id}", headers=headers, cookies=cookies).status_code == 403
        assert https.delete(f"/mobile/manage/{device_id}", headers=headers, cookies=cookies).status_code == 200
        assert credentials.authenticate(token) is None
        transactions.cancel(offer[0])
        assert https.get("/mobile/manage", headers=headers, cookies=cookies).json()["pending"] == []
    finally:
        transactions.close()


def test_devices_can_be_revoked_with_listener_disabled(tmp_path):
    directory = tmp_path / "mobile-pairing"
    directory.mkdir(mode=0o700)
    credentials = MobileAppCredentials(directory)
    device_id, token = credentials.issue("Previously paired")
    context = SimpleNamespace(
        dashboard_password_hash="hash", sessions={"session": time.time()},
        config_path=str(tmp_path / "config.yml"),
    )
    app = FastAPI()
    register_mobile_management_routes(app, context)
    client = TestClient(app, base_url="https://testserver")
    headers = {"x-fulloch-provisioning": "1"}
    cookies = {"fulloch_session": "session"}
    response = client.get("/mobile/manage", headers=headers, cookies=cookies)
    assert response.json()["devices"] == [{
        "id": device_id, "label": "Previously paired", "satellite_authorized": False,
    }]
    assert response.json()["enabled"] is False
    assert client.delete(f"/mobile/manage/{device_id}", headers=headers, cookies=cookies).status_code == 200
    assert credentials.authenticate(token) is None


def test_mobile_listener_identity_is_not_an_operator_session(tmp_path):
    context = SimpleNamespace(
        dashboard_password_hash="hash", sessions={"session": time.time()},
        config_path=str(tmp_path / "config.yml"),
    )
    app = FastAPI()

    @app.middleware("http")
    async def mark_mobile(request, call_next):
        request.state.mobile_device_id = "paired-device"
        return await call_next(request)

    register_mobile_management_routes(app, context)
    client = TestClient(app, base_url="https://testserver")
    assert client.get(
        "/mobile/manage",
        headers={"x-fulloch-provisioning": "1"},
        cookies={"fulloch_session": "session"},
    ).status_code == 403


def test_native_grant_requires_paired_identity_secret_origin_and_confirmation(tmp_path):
    credentials = MobileAppCredentials(tmp_path)
    device, token = credentials.issue("Phone")
    _, other_token = credentials.issue("Other phone")
    app = FastAPI()
    register_mobile_management_routes(app, SimpleNamespace())
    gated = MobileDashboardGate(app, credentials, port=8770)
    client = TestClient(gated, base_url="http://192.168.1.20:8770", client=("192.168.1.10", 1234))
    url = "/mobile/satellite/authorization"
    headers = {
        "cookie": f"fulloch_mobile={token}", "origin": "http://192.168.1.20:8770",
        "authorization": f"Bearer {token}", "x-fulloch-satellite": "confirm",
    }
    direct = TestClient(app, base_url="https://testserver")
    assert direct.post(url, headers=headers).status_code == 403
    assert client.post(url, headers={k: v for k, v in headers.items() if k != "authorization"}).status_code == 403
    assert client.post(url, headers={**headers, "authorization": f"Bearer {other_token}"}).status_code == 403
    assert client.post(url, headers={**headers, "origin": "http://evil.example"}).status_code == 401
    assert client.post(url, headers={k: v for k, v in headers.items() if k != "origin"}).status_code == 401
    assert client.post(url, headers={k: v for k, v in headers.items() if k != "x-fulloch-satellite"}).status_code == 400
    repeated = list(headers.items()) + [("authorization", f"Bearer {token}")]
    assert client.post(url, headers=repeated).status_code == 403
    response = client.post(url, headers=headers)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    grant = response.json()["token"]
    assert response.json()["device_id"] == device
    assert credentials.authenticate_satellite(device, grant)
    assert {row[0]: row[2] for row in credentials.list_device_details()}[device] is True
    assert client.delete(url, headers=headers).status_code == 200
    assert not credentials.authenticate_satellite(device, grant)
    assert credentials.authenticate(token) == device


def test_operator_revokes_satellite_without_unpairing(tmp_path):
    credentials = MobileAppCredentials(tmp_path)
    device_id, token = credentials.issue("Phone")
    grant = credentials.issue_satellite(device_id)
    context = SimpleNamespace(dashboard_password_hash="hash", sessions={"session": time.time()})
    app = FastAPI()
    app.state.mobile_management = (None, credentials)
    register_mobile_management_routes(app, context)
    client = TestClient(app, base_url="https://testserver")
    headers = {"x-fulloch-provisioning": "1"}
    cookies = {"fulloch_session": "session"}
    url = f"/mobile/manage/{device_id}/satellite"
    devices = client.get("/mobile/manage", headers=headers, cookies=cookies).json()["devices"]
    assert devices == [{"id": device_id, "label": "Phone", "satellite_authorized": True}]
    assert grant not in str(devices)
    assert client.delete(url, cookies=cookies).status_code == 403
    assert client.delete(url, headers=headers, cookies=cookies).status_code == 200
    assert not credentials.authenticate_satellite(device_id, grant)
    assert credentials.authenticate(token) == device_id
