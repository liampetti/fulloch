"""Single-use SRP exchange building block; not a pairing endpoint.

The caller must enforce expiry and global rate limits, bind the exchange to the
operator's code file, and protect credential delivery. No route uses this class.
"""

import hashlib
import secrets
import threading

from srptools import SRPContext, SRPServerSession
from srptools.constants import PRIME_2048, PRIME_2048_GEN
from srptools.exceptions import SRPException

_IDENTITY = "fulloch-app"
_PUBLIC_BYTES = 256
_PROOF_BYTES = 32
_MODULUS = int(PRIME_2048, 16)


def _context(password: str | None = None) -> SRPContext:
    return SRPContext(
        _IDENTITY, password, prime=PRIME_2048, generator=PRIME_2048_GEN,
        hash_func=hashlib.sha256, bits_random=256,
    )


class MobilePairingSrp:
    """One code, one client public value and one proof; never reusable."""

    def __init__(self, code: bytes):
        if not isinstance(code, bytes) or len(code) != 6 or not all(48 <= b <= 57 for b in code):
            raise ValueError("pairing code must be six ASCII digits")
        self._lock = threading.Lock()
        self._salt = secrets.token_bytes(16)
        context = _context(code.decode("ascii"))
        verifier = context.get_common_password_verifier(context.get_common_password_hash(self._salt))
        self._session = SRPServerSession(_context(), password_verifier=verifier)
        self._state = "new"

    def offer(self) -> tuple[bytes, bytes] | None:
        """Return salt and server public value once."""
        with self._lock:
            if self._state != "new":
                return None
            self._state = "awaiting_proof"
            return self._salt, self._session.public_bin

    def verify(self, client_public: bytes, client_proof: bytes) -> tuple[bytes, bytes] | None:
        """Return server proof and key after successful client proof; one attempt only."""
        with self._lock:
            if self._state != "awaiting_proof":
                return None
            self._state = "closed"
            session = self._session
            self._session = None
            if (
                not isinstance(client_public, bytes) or len(client_public) != _PUBLIC_BYTES
                or not 0 < int.from_bytes(client_public, "big") < _MODULUS
                or not isinstance(client_proof, bytes) or len(client_proof) != _PROOF_BYTES
            ):
                return None
            try:
                session.process(client_public, self._salt)
            except (SRPException, ValueError):
                return None
            if not session.verify_proof(client_proof):
                return None
            return session.key_proof_hash_bin, session.key_bin

    def close(self) -> None:
        with self._lock:
            self._state = "closed"
            self._session = None
