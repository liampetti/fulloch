"""HTTPS mobile pairing and identity must remain authenticated and origin-bound."""

import base64
import json
import time
from types import SimpleNamespace

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from fastapi import FastAPI
from fastapi.testclient import TestClient
from srptools import SRPClientSession

from server.mobile_app_credentials import MobileAppCredentials
from server.mobile_https import HttpsPairing, https_mobile_identity
from server.mobile_pairing_srp import _context
from server.mobile_pairing_transactions import MobilePairingTransactions
from server.routes_mobile_management import register_mobile_management_routes


def test_https_pairing_requires_session_and_disallows_browser_origin(tmp_path):
    tmp_path.chmod(0o700)
    credentials = MobileAppCredentials(tmp_path)
    transactions = MobilePairingTransactions(tmp_path, allow_loopback=True)
    app = FastAPI()
    app.state.mobile_management = (transactions, credentials)
    context = SimpleNamespace(dashboard_password_hash="hash", sessions={"ok": time.time(), "other": time.time()})
    app.mount("/mobile/pair", HttpsPairing(app, context))
    register_mobile_management_routes(app, context)
    client = TestClient(app, base_url="https://example.test", client=("127.0.0.1", 1234))
    headers = {"x-fulloch-provisioning": "1"}
    try:
        assert client.post("/mobile/pair/start", json={"label": "Test"}, headers=headers).status_code == 401
        client.cookies.set("fulloch_session", "ok")
        assert client.post(
            "/mobile/pair/start", json={"label": "Test"},
            headers={**headers, "origin": "https://example.test"},
        ).status_code == 403
        assert client.post("/mobile/pair/start", json={"label": "Test"}).status_code == 403
        response = client.post("/mobile/pair/start", json={"label": "Test"}, headers=headers)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        offer = response.json()
        code = (tmp_path / offer["filename"]).read_text().strip()
        assert client.get("/mobile/manage", headers=headers).json()["pending"] == []
        # A separately signed-in dashboard still receives the code, even behind the same IP.
        with TestClient(app, base_url="https://example.test", client=("127.0.0.1", 5678)) as dashboard:
            dashboard.cookies.set("fulloch_session", "other")
            pending = dashboard.get("/mobile/manage", headers=headers).json()["pending"]
            assert pending == [{"id": offer["request_id"], "label": "Test", "code": code}]
        phone = SRPClientSession(_context(code))
        phone.process(base64.b64decode(offer["server_public"]), base64.b64decode(offer["salt"]))
        response = client.post("/mobile/pair/complete", headers=headers, json={
            "request_id": offer["request_id"],
            "client_public": base64.b64encode(phone.public_bin).decode(),
            "proof": base64.b64encode(phone.key_proof_bin).decode(),
        })
        assert response.status_code == 200
        result = response.json()
        proof = base64.b64decode(result["server_proof"])
        assert phone.verify_proof(proof)
        context_bytes = b"fulloch.mobile.pairing.credential.v1\x00" + offer["request_id"].encode()
        key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=context_bytes).derive(phone.key_bin)
        data = AESGCM(key).decrypt(
            base64.b64decode(result["nonce"]), base64.b64decode(result["ciphertext"]), context_bytes + proof,
        )
        paired = json.loads(data)
        assert credentials.authenticate(paired["token"]) == paired["device_id"]
    finally:
        transactions.close()


def test_https_identity_requires_valid_cookie_and_exact_origin(tmp_path):
    credentials = MobileAppCredentials(tmp_path)
    device_id, token = credentials.issue("Test")
    scope = {
        "scheme": "wss",
        "headers": [
            (b"host", b"192.168.4.41:8765"),
            (b"origin", b"https://192.168.4.41:8765"),
            (b"cookie", f"fulloch_mobile={token}".encode()),
        ],
    }
    assert https_mobile_identity(scope, credentials) == device_id
    assert https_mobile_identity({**scope, "scheme": "ws"}, credentials) is None
    assert https_mobile_identity(
        {**scope, "headers": scope["headers"] + [(b"origin", b"https://evil.test")]}, credentials,
    ) is None
    assert https_mobile_identity(
        {**scope, "headers": [scope["headers"][0], (b"origin", b"https://evil.test"), scope["headers"][2]]},
        credentials,
    ) is None
    credentials.revoke(device_id)
    assert https_mobile_identity(scope, credentials) is None
