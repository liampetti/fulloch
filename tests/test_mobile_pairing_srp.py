"""Single-use SRP primitive tests; no pairing route or credential delivery."""

from concurrent.futures import ThreadPoolExecutor

import pytest
from srptools import SRPClientSession

from server.mobile_pairing_srp import MobilePairingSrp, _context


def client(code="123456"):
    return SRPClientSession(_context(code))


def test_correct_code_confirms_both_parties():
    server = MobilePairingSrp(b"123456")
    phone = client()
    salt, public = server.offer()
    phone.process(public, salt)
    server_proof, key = server.verify(phone.public_bin, phone.key_proof_bin)
    assert phone.verify_proof(server_proof)
    assert key == phone.key_bin
    assert server.verify(phone.public_bin, phone.key_proof_bin) is None
    assert server.offer() is None


def test_wrong_code_fails_and_consumes_exchange():
    server = MobilePairingSrp(b"123456")
    phone = client("654321")
    salt, public = server.offer()
    phone.process(public, salt)
    assert server.verify(phone.public_bin, phone.key_proof_bin) is None
    assert server.verify(phone.public_bin, bytes(32)) is None


def test_bad_client_public_consumes_exchange():
    for value in (b"", bytes(256), b"\xff" * 256, bytes(257), None):
        server = MobilePairingSrp(b"123456")
        server.offer()
        assert server.verify(value, bytes(32)) is None
        assert server.verify(client().public_bin, bytes(32)) is None


def test_invalid_or_duplicate_proof_cannot_retry():
    server = MobilePairingSrp(b"123456")
    phone = client()
    salt, public = server.offer()
    phone.process(public, salt)
    assert server.verify(phone.public_bin, b"invalid") is None
    assert server.verify(phone.public_bin, phone.key_proof_bin) is None


def test_concurrent_proof_succeeds_only_once():
    server = MobilePairingSrp(b"123456")
    phone = client()
    salt, public = server.offer()
    phone.process(public, salt)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: server.verify(phone.public_bin, phone.key_proof_bin), range(16)))
    assert sum(result is not None for result in results) == 1


def test_close_cancels():
    server = MobilePairingSrp(b"123456")
    server.close()
    assert server.offer() is None


@pytest.mark.parametrize("code", [b"12345", b"1234567", b"12a456", "123456", None])
def test_invalid_code(code):
    with pytest.raises(ValueError):
        MobilePairingSrp(code)
