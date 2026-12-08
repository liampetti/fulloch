"""Admission boundary tests; these do not test PAKE or device trust."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from server.mobile_pairing_admission import MobilePairingAdmission


@pytest.mark.parametrize("peer", [
    "", "not-an-ip", "127.0.0.1", "8.8.8.8", "100.64.0.1", "169.254.1.1",
    "192.168.0.1:1234", "::1", "::ffff:192.168.1.1", None,
])
def test_denies_non_rfc1918_or_invalid_peer(peer):
    assert not MobilePairingAdmission().admit(peer)


@pytest.mark.parametrize("peer", ["192.168.1.3", "10.0.0.4", "172.16.0.1", "172.31.255.254"])
def test_allows_rfc1918_peer(peer):
    assert MobilePairingAdmission().admit(peer)


def test_loopback_is_explicitly_opt_in_and_rate_limited():
    admission = MobilePairingAdmission(allow_loopback=True, per_peer=1)
    assert admission.admit("127.0.0.1")
    assert not admission.admit("127.0.0.1")
    assert not admission.admit("127.0.0.2")
    assert not admission.admit("::1")


def test_rolling_limits_and_peer_capacity():
    now = [10.0]
    admission = MobilePairingAdmission(window=20, per_peer=2, total=3, max_peers=2, clock=lambda: now[0])
    assert admission.admit("192.168.1.1")
    assert admission.admit("192.168.1.1")
    assert not admission.admit("192.168.1.1")
    assert admission.admit("192.168.1.2")
    assert not admission.admit("192.168.1.3")
    now[0] = 30.0
    assert admission.admit("192.168.1.3")


def test_peer_capacity_fails_closed():
    admission = MobilePairingAdmission(max_peers=1)
    assert admission.admit("192.168.1.1")
    assert not admission.admit("192.168.1.2")


def test_parallel_requests_cannot_exceed_limit():
    admission = MobilePairingAdmission(per_peer=3)
    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(admission.admit, ["192.168.1.2"] * 50))
    assert sum(results) == 3


@pytest.mark.parametrize("kwargs", [
    {"window": 0}, {"per_peer": True}, {"total": -1}, {"max_peers": 3601}, {"allow_loopback": 1},
])
def test_invalid_limits_are_rejected(kwargs):
    with pytest.raises(ValueError):
        MobilePairingAdmission(**kwargs)
