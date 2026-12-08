"""File-backed operator approval and SRP transaction lifecycle, without routes.

Successful confirmation yields an SRP key, not a device credential. Callers
must protect credential delivery and enforce a suitable single-worker policy.
"""

import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .mobile_pairing_admission import MobilePairingAdmission
from .mobile_pairing_code_file import TemporaryPairingCode
from .mobile_pairing_srp import MobilePairingSrp


@dataclass
class _Transaction:
    peer: str
    label: str
    dashboard_session: str | None
    expires_at: float
    code: TemporaryPairingCode
    srp: MobilePairingSrp
    timer: threading.Timer


class MobilePairingTransactions:
    """Bounded single-process transactions. Source addresses are not identity."""

    def __init__(
        self, directory: Path, *, capacity: int = 8, lifetime: int = 120,
        clock: Callable[[], float] = time.monotonic, timer_factory=threading.Timer,
        allow_loopback: bool = False,
    ):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or not 1 <= capacity <= 100:
            raise ValueError("invalid capacity")
        if isinstance(lifetime, bool) or not isinstance(lifetime, int) or not 1 <= lifetime <= 600:
            raise ValueError("invalid lifetime")
        self._directory = directory
        self._capacity = capacity
        self._lifetime = lifetime
        self._clock = clock
        self._timer_factory = timer_factory
        self._admission = MobilePairingAdmission(clock=clock, allow_loopback=allow_loopback)
        self._lock = threading.Lock()
        self._pending: dict[str, _Transaction] = {}
        self._closed = False

    def start(
        self, peer: str, label: str, *, dashboard_session: str | None = None,
    ) -> tuple[str, str, bytes, bytes] | None:
        """Return request ID, file basename, salt and public value for an admitted request."""
        if (
            not isinstance(label, str) or not label.strip()
            or len(label.encode("utf-8")) > 64
            or any(ord(char) < 32 or ord(char) == 127 for char in label)
        ):
            raise ValueError("invalid device label")
        if not self._admission.admit(peer):
            return None
        with self._lock:
            self._expire_locked()
            if self._closed or len(self._pending) >= self._capacity:
                return None
            expires_at = self._clock() + self._lifetime
            code = TemporaryPairingCode(
                self._directory, lifetime=self._lifetime, clock=self._clock,
                timer_factory=self._timer_factory,
            )
            try:
                secret = code.code()
                if secret is None:
                    return None
                srp = MobilePairingSrp(secret)
                salt, public = srp.offer()
                if self._clock() >= expires_at or code.code() is None:
                    srp.close()
                    code.close()
                    return None
                request_id = secrets.token_urlsafe(32)
                while request_id in self._pending:
                    request_id = secrets.token_urlsafe(32)
                timer = self._timer_factory(self._lifetime, self.cancel, args=(request_id,))
                timer.daemon = True
                transaction = _Transaction(peer, label.strip(), dashboard_session, expires_at, code, srp, timer)
                self._pending[request_id] = transaction
                try:
                    timer.start()
                except BaseException:
                    self._pending.pop(request_id)
                    raise
                return request_id, code.filename, salt, public
            except BaseException:
                code.close()
                raise
            finally:
                # A file can expire during setup even before it is registered.
                if code.code() is None:
                    code.close()

    def verify(
        self, peer: str, request_id: str, client_public: bytes, proof: bytes,
    ) -> tuple[str, bytes, bytes] | None:
        """Consume a transaction and return label, server proof and SRP key on success."""
        if not isinstance(request_id, str) or not self._admission.admit(peer):
            return None
        with self._lock:
            self._expire_locked()
            transaction = self._pending.get(request_id)
            if transaction is None or transaction.peer != peer:
                return None
            del self._pending[request_id]
            try:
                if transaction.code.code() is None:
                    return None
                result = transaction.srp.verify(client_public, proof)
                return (transaction.label, *result) if result is not None else None
            finally:
                self._dispose(transaction)

    def pending_for_operator(self, dashboard_session: str) -> list[dict]:
        """Return live codes for requests started outside this dashboard session."""
        with self._lock:
            self._expire_locked()
            result = []
            for request_id, transaction in self._pending.items():
                if transaction.dashboard_session == dashboard_session:
                    continue
                code = transaction.code.code()
                if code is not None:
                    result.append({
                        "id": request_id, "label": transaction.label,
                        "code": code.decode("ascii"),
                    })
            return result

    def cancel(self, request_id: str) -> bool:
        """Cancel by opaque request ID; callers must authorize remote cancellation."""
        with self._lock:
            transaction = self._pending.pop(request_id, None)
            if transaction is None:
                return False
            self._dispose(transaction)
            return True

    def cancel_from_peer(self, peer: str, request_id: str) -> bool:
        """Rate-limited cancellation, restricted to the request's direct peer."""
        if not isinstance(request_id, str) or not self._admission.admit(peer):
            return False
        with self._lock:
            self._expire_locked()
            transaction = self._pending.get(request_id)
            if transaction is None or transaction.peer != peer:
                return False
            del self._pending[request_id]
            self._dispose(transaction)
            return True

    def _expire_locked(self) -> None:
        for request_id, transaction in list(self._pending.items()):
            if transaction.expires_at <= self._clock():
                del self._pending[request_id]
                self._dispose(transaction)

    @staticmethod
    def _dispose(transaction: _Transaction) -> None:
        transaction.timer.cancel()
        transaction.srp.close()
        transaction.code.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for transaction in self._pending.values():
                self._dispose(transaction)
            self._pending.clear()
