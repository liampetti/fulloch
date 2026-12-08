"""Single-process, private-IPv4 admission for future mobile pairing requests.

This is not connected to an endpoint. It does not authenticate a device or
limit attempts across processes or restarts. Never use forwarding headers as
the peer: callers must supply the actual socket peer address.
"""

import ipaddress
import threading
import time
from collections import deque
from typing import Callable

_PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(value)
    for value in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)


class MobilePairingAdmission:
    """Fail-closed bounded global and per-peer rolling-window admission."""

    def __init__(
        self,
        *,
        window: int = 60,
        per_peer: int = 5,
        total: int = 30,
        max_peers: int = 128,
        allow_loopback: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ):
        for value in (window, per_peer, total, max_peers):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 3600:
                raise ValueError("invalid pairing admission limit")
        self._window = window
        self._per_peer = per_peer
        self._total = total
        self._max_peers = max_peers
        if not isinstance(allow_loopback, bool):
            raise ValueError("invalid loopback admission")
        self._allow_loopback = allow_loopback
        self._clock = clock
        self._all: deque[float] = deque()
        self._peers: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def admit(self, socket_peer: str) -> bool:
        """Admit only a limited number of requests from direct RFC1918 IPv4 peers."""
        try:
            if not isinstance(socket_peer, str):
                return False
            address = ipaddress.ip_address(socket_peer)
        except ValueError:
            return False
        if not isinstance(address, ipaddress.IPv4Address) or not (
            any(address in network for network in _PRIVATE_NETWORKS)
            or (self._allow_loopback and address == ipaddress.IPv4Address("127.0.0.1"))
        ):
            return False
        peer = str(address)
        with self._lock:
            now = self._clock()
            cutoff = now - self._window
            while self._all and self._all[0] <= cutoff:
                self._all.popleft()
            for existing in list(self._peers):
                entries = self._peers[existing]
                while entries and entries[0] <= cutoff:
                    entries.popleft()
                if not entries:
                    del self._peers[existing]
            if len(self._all) >= self._total:
                return False
            if peer not in self._peers:
                if len(self._peers) >= self._max_peers:
                    return False
                self._peers[peer] = deque()
            entries = self._peers[peer]
            if len(entries) >= self._per_peer:
                return False
            entries.append(now)
            self._all.append(now)
            return True
