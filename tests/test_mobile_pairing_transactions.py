"""Transaction lifecycle tests; these do not test network pairing."""

from concurrent.futures import ThreadPoolExecutor

from srptools import SRPClientSession

from server.mobile_pairing_srp import _context
from server.mobile_pairing_transactions import MobilePairingTransactions

PEER = "192.168.1.10"


class FakeTimer:
    def __init__(self, _delay, function, args=()):
        self.function = function
        self.args = args
        self.daemon = False

    def start(self):
        pass

    def cancel(self):
        pass


def begin(store, directory, label="Phone"):
    request_id, filename, salt, public = store.start(PEER, label)
    code = (directory / filename).read_text().strip()
    phone = SRPClientSession(_context(code))
    phone.process(public, salt)
    return request_id, filename, phone


def test_complete_cleans_file_and_is_single_use(tmp_path):
    store = MobilePairingTransactions(tmp_path)
    request_id, filename, phone = begin(store, tmp_path)
    label, server_proof, key = store.verify(PEER, request_id, phone.public_bin, phone.key_proof_bin)
    assert label == "Phone"
    assert phone.verify_proof(server_proof)
    assert key == phone.key_bin
    assert not (tmp_path / filename).exists()
    assert store.verify(PEER, request_id, phone.public_bin, phone.key_proof_bin) is None
    store.close()


def test_wrong_code_consumes_and_deletes_file(tmp_path):
    store = MobilePairingTransactions(tmp_path)
    request_id, filename, salt, public = store.start(PEER, "Phone")
    actual = (tmp_path / filename).read_text().strip()
    wrong = "000000" if actual != "000000" else "000001"
    phone = SRPClientSession(_context(wrong))
    phone.process(public, salt)
    assert store.verify(PEER, request_id, phone.public_bin, phone.key_proof_bin) is None
    assert not (tmp_path / filename).exists()
    store.close()


def test_expiry_cancel_and_close(tmp_path):
    now = [100.0]
    store = MobilePairingTransactions(tmp_path, lifetime=10, clock=lambda: now[0], timer_factory=FakeTimer)
    request_id, filename, phone = begin(store, tmp_path)
    now[0] = 110.0
    assert store.verify(PEER, request_id, phone.public_bin, phone.key_proof_bin) is None
    assert not (tmp_path / filename).exists()
    request_id, filename, _phone = begin(store, tmp_path)
    assert store.cancel(request_id)
    assert not store.cancel(request_id)
    assert not (tmp_path / filename).exists()
    _request_id, filename, _phone = begin(store, tmp_path)
    store.close()
    assert not (tmp_path / filename).exists()
    assert store.start(PEER, "New") is None


def test_capacity_and_peer_admission(tmp_path):
    store = MobilePairingTransactions(tmp_path, capacity=1)
    assert store.start("8.8.8.8", "External") is None
    request_id, filename, phone = begin(store, tmp_path)
    assert store.start(PEER, "Another") is None
    assert store.verify("192.168.1.11", request_id, phone.public_bin, phone.key_proof_bin) is None
    assert (tmp_path / filename).exists()
    assert store.verify(PEER, request_id, phone.public_bin, phone.key_proof_bin)
    store.close()


def test_concurrent_verify_consumes_once(tmp_path):
    store = MobilePairingTransactions(tmp_path)
    request_id, _filename, phone = begin(store, tmp_path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(
            lambda _: store.verify(PEER, request_id, phone.public_bin, phone.key_proof_bin), range(8),
        ))
    assert sum(result is not None for result in results) == 1
    store.close()
