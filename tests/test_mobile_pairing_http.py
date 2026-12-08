"""Exercise pairing and the isolated dispatcher without a live listener."""

import base64
import json
from unittest.mock import MagicMock

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from fastapi import FastAPI
from fastapi.testclient import TestClient
from srptools import SRPClientSession

from server.dashboard import create_app
from server.mobile_app_credentials import MobileAppCredentials
from server.mobile_dashboard_gate import MobileDashboardGate
from server.mobile_pairing_delivery import MobilePairingDelivery
from server.mobile_pairing_http import MobileHttpDispatcher, create_mobile_pairing_app
from server.mobile_pairing_srp import _context
from server.mobile_pairing_transactions import MobilePairingTransactions


def b64(value):
    return base64.b64encode(value).decode("ascii")


def test_code_file_to_authorized_dashboard(tmp_path):
    transactions = MobilePairingTransactions(tmp_path)
    store = MobileAppCredentials(tmp_path)
    delivery = MobilePairingDelivery(transactions, store)
    dashboard = FastAPI()

    @dashboard.get("/")
    def home():
        return {"dashboard": True}

    authority = "192.168.1.20:8770"
    gate = MobileDashboardGate(dashboard, store, port=8770)
    pairing = create_mobile_pairing_app(transactions, delivery)
    app = MobileHttpDispatcher(pairing, gate)
    client = TestClient(app, base_url=f"http://{authority}", client=("192.168.1.10", 12345))
    assert client.get("/").status_code == 401
    start = client.post("/mobile/pair/start", json={"label": "Phone"})
    assert start.status_code == 200
    offer = start.json()
    code = (tmp_path / offer["filename"]).read_text().strip()
    phone = SRPClientSession(_context(code))
    phone.process(base64.b64decode(offer["server_public"]), base64.b64decode(offer["salt"]))
    response = client.post("/mobile/pair/complete", json={
        "request_id": offer["request_id"], "client_public": b64(phone.public_bin),
        "proof": b64(phone.key_proof_bin),
    })
    assert response.status_code == 200
    data = response.json()
    proof = base64.b64decode(data["server_proof"])
    assert phone.verify_proof(proof)
    context = b"fulloch.mobile.pairing.credential.v1\x00" + offer["request_id"].encode()
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=context).derive(phone.key_bin)
    plain = AESGCM(key).decrypt(base64.b64decode(data["nonce"]), base64.b64decode(data["ciphertext"]), context + proof)
    credential = json.loads(plain)
    headers = {"Cookie": f"fulloch_mobile={credential['token']}"}
    assert client.get("/", headers=headers).json() == {"dashboard": True}
    assert store.revoke(credential["device_id"])
    assert client.get("/", headers=headers).status_code == 401
    transactions.close()


def test_pairing_rejects_host_origin_and_malformed_requests(tmp_path):
    transactions = MobilePairingTransactions(tmp_path)
    store = MobileAppCredentials(tmp_path)
    delivery = MobilePairingDelivery(transactions, store)
    dashboard = FastAPI()
    authority = "192.168.1.20:8770"
    app = MobileHttpDispatcher(
        create_mobile_pairing_app(transactions, delivery),
        MobileDashboardGate(dashboard, store, port=8770),
    )
    client = TestClient(app, base_url=f"http://{authority}", client=("192.168.1.10", 1))
    assert client.post("/mobile/pair/start", json={"label": "Phone"}, headers={"Origin": "http://evil"}).status_code == 401
    assert client.post("/mobile/pair/start", json={"label": "Phone"}, headers={"Host": "evil"}).status_code == 401
    assert client.post("/mobile/pair/start", json={"label": "Phone"}, headers={"Host": "192.168.1.20:8769"}).status_code == 401
    assert client.post("/mobile/pair/start", content="x" * 5000, headers={"Content-Type": "application/json"}).status_code == 400
    assert client.post("/mobile/pair/complete", json={"request_id": "bad", "client_public": "", "proof": ""}).status_code == 400
    transactions.close()


def test_wrong_code_cannot_issue_credentials_and_request_cannot_be_replayed(tmp_path):
    transactions = MobilePairingTransactions(tmp_path)
    store = MobileAppCredentials(tmp_path)
    authority = "192.168.1.20:8770"
    app = MobileHttpDispatcher(
        create_mobile_pairing_app(transactions, MobilePairingDelivery(transactions, store)),
        MobileDashboardGate(FastAPI(), store, port=8770),
    )
    client = TestClient(app, base_url=f"http://{authority}", client=("192.168.1.10", 1))
    offer = client.post("/mobile/pair/start", json={"label": "Phone"}).json()
    actual = (tmp_path / offer["filename"]).read_text().strip()
    wrong = "000000" if actual != "000000" else "000001"
    phone = SRPClientSession(_context(wrong))
    phone.process(base64.b64decode(offer["server_public"]), base64.b64decode(offer["salt"]))
    request = {
        "request_id": offer["request_id"], "client_public": b64(phone.public_bin),
        "proof": b64(phone.key_proof_bin),
    }
    assert client.post("/mobile/pair/complete", json=request).status_code == 403
    assert client.post("/mobile/pair/complete", json=request).status_code == 403
    assert store.list_devices() == []
    assert not (tmp_path / offer["filename"]).exists()
    transactions.close()


def test_cancel_removes_code_and_cannot_be_cross_peer_cancelled(tmp_path):
    transactions = MobilePairingTransactions(tmp_path)
    store = MobileAppCredentials(tmp_path)
    authority = "192.168.1.20:8770"
    app = MobileHttpDispatcher(
        create_mobile_pairing_app(transactions, MobilePairingDelivery(transactions, store)),
        MobileDashboardGate(FastAPI(), store, port=8770),
    )
    client = TestClient(app, base_url=f"http://{authority}", client=("192.168.1.10", 1))
    other = TestClient(app, base_url=f"http://{authority}", client=("192.168.1.11", 1))
    offer = client.post("/mobile/pair/start", json={"label": "Phone"}).json()
    code_file = tmp_path / offer["filename"]
    assert other.post("/mobile/pair/cancel", json={"request_id": offer["request_id"]}).status_code == 200
    assert code_file.exists()
    assert client.post("/mobile/pair/cancel", json={"request_id": offer["request_id"]}).status_code == 200
    assert not code_file.exists()
    transactions.close()


def test_real_dashboard_and_assets_remain_behind_app_gate(tmp_path, monkeypatch):
    monkeypatch.delenv("DASHBOARD_PASSWORD", raising=False)
    store = MobileAppCredentials(tmp_path)
    _device, token = store.issue("Phone")
    dashboard = create_app(assistant=MagicMock())
    gate = MobileDashboardGate(dashboard, store, port=8770)
    client = TestClient(gate, base_url="http://192.168.1.20:8770", client=("192.168.1.10", 1))
    assert client.get("/").status_code == 401
    headers = {"Cookie": f"fulloch_mobile={token}"}
    assert client.get("/", headers=headers).status_code == 200
    assert client.get("/static/js/browser-satellite.js", headers=headers).status_code == 200
