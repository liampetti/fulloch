"""Test encrypted credential delivery without exposing a pairing route."""

import json

import pytest
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from srptools import SRPClientSession

from server.mobile_app_credentials import MobileAppCredentials
from server.mobile_pairing_delivery import MobilePairingDelivery
from server.mobile_pairing_srp import _context
from server.mobile_pairing_transactions import MobilePairingTransactions

PEER = "192.168.1.10"
CONTEXT = b"fulloch.mobile.pairing.credential.v1\x00"


def test_success_delivers_authentic_credential_and_rejects_tampering(tmp_path):
    transactions = MobilePairingTransactions(tmp_path)
    credentials = MobileAppCredentials(tmp_path)
    service = MobilePairingDelivery(transactions, credentials)
    request, filename, salt, public = transactions.start(PEER, "Phone")
    code = (tmp_path / filename).read_text().strip()
    phone = SRPClientSession(_context(code))
    phone.process(public, salt)
    delivery = service.complete(PEER, request, phone.public_bin, phone.key_proof_bin)
    assert phone.verify_proof(delivery.server_proof)
    context = CONTEXT + request.encode("ascii")
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=context).derive(phone.key_bin)
    plaintext = AESGCM(key).decrypt(
        delivery.nonce, delivery.ciphertext, context + delivery.server_proof,
    )
    payload = json.loads(plaintext)
    assert credentials.authenticate(payload["token"]) == payload["device_id"]
    assert payload["token"].encode() not in delivery.ciphertext
    with pytest.raises(InvalidTag):
        AESGCM(key).decrypt(delivery.nonce, delivery.ciphertext, context + bytes(32))
    with pytest.raises(InvalidTag):
        AESGCM(bytes(32)).decrypt(
            delivery.nonce, delivery.ciphertext, context + delivery.server_proof,
        )
    assert service.complete(PEER, request, phone.public_bin, phone.key_proof_bin) is None
    transactions.close()


def test_wrong_proof_issues_no_credential(tmp_path):
    transactions = MobilePairingTransactions(tmp_path)
    credentials = MobileAppCredentials(tmp_path)
    service = MobilePairingDelivery(transactions, credentials)
    request, _filename, _salt, _public = transactions.start(PEER, "Phone")
    assert service.complete(PEER, request, bytes(256), bytes(32)) is None
    assert credentials.list_devices() == []
    transactions.close()


def test_encryption_failure_revokes_issued_credential(tmp_path, monkeypatch):
    transactions = MobilePairingTransactions(tmp_path)
    credentials = MobileAppCredentials(tmp_path)
    service = MobilePairingDelivery(transactions, credentials)
    request, filename, salt, public = transactions.start(PEER, "Phone")
    phone = SRPClientSession(_context((tmp_path / filename).read_text().strip()))
    phone.process(public, salt)

    def fail(*_args):
        raise RuntimeError("synthetic encryption failure")

    monkeypatch.setattr(AESGCM, "encrypt", fail)
    with pytest.raises(RuntimeError, match="synthetic encryption failure"):
        service.complete(PEER, request, phone.public_bin, phone.key_proof_bin)
    assert credentials.list_devices() == []
    transactions.close()
