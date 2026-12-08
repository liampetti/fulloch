"""Private file-based code delivery primitive, not a pairing protocol.

No route calls this module. A code must only be used by a reviewed, rate-limited
PAKE exchange, never sent or compared as a plaintext network credential.
"""

import os
import secrets
import stat
import threading
import time
from pathlib import Path
from typing import Callable


class TemporaryPairingCode:
    """Deliver a code through an operator-only directory until expiry or close.

    The caller must own lifecycle and crash/restart cleanup; files can survive
    abrupt process termination. The directory must be owned by this process
    user and inaccessible to group and others. This primitive is not suitable
    for multi-worker coordination by itself.
    """

    def __init__(
        self,
        directory: Path,
        *,
        lifetime: int = 120,
        clock: Callable[[], float] = time.monotonic,
        timer_factory=threading.Timer,
    ):
        if isinstance(lifetime, bool) or not isinstance(lifetime, int) or not 1 <= lifetime <= 600:
            raise ValueError("lifetime must be an integer between 1 and 600 seconds")
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        directory_fd = os.open(directory, flags)
        self._lock = threading.Lock()
        self._directory_fd = directory_fd
        self._timer = None
        self._filename = None
        self._file_identity = None
        self._code = None
        self._clock = clock
        self._expires_at = clock() + lifetime
        try:
            info = os.fstat(directory_fd)
            if info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise PermissionError("pairing directory must be owned by the user and private")
            name = f"pairing-{secrets.token_hex(16)}.txt"
            fd = os.open(
                name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600,
                dir_fd=directory_fd,
            )
            self._filename = name
            try:
                info = os.fstat(fd)
                self._file_identity = (info.st_dev, info.st_ino)
                self._code = f"{secrets.randbelow(1_000_000):06d}".encode("ascii")
                with os.fdopen(fd, "wb") as output:
                    fd = -1
                    output.write(self._code + b"\n")
            finally:
                if fd != -1:
                    os.close(fd)
            self._timer = timer_factory(lifetime, self.close)
            self._timer.daemon = True
            self._timer.start()
        except BaseException:
            self.close()
            raise

    @property
    def filename(self) -> str | None:
        """Return the basename only; no secret is included in the path."""
        with self._lock:
            return self._filename

    def code(self) -> bytes | None:
        """Return code bytes while live; the caller must never log or expose them."""
        with self._lock:
            expired = self._clock() >= self._expires_at
            result = self._code if not expired else None
        if expired:
            self.close()
        return result

    def close(self) -> None:
        """Forget the code and remove only the file this instance created."""
        with self._lock:
            self._code = None
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if self._directory_fd is None:
                return
            try:
                if self._filename is not None and self._file_identity is not None:
                    try:
                        info = os.stat(
                            self._filename, dir_fd=self._directory_fd, follow_symlinks=False,
                        )
                        if stat.S_ISREG(info.st_mode) and (
                            info.st_dev, info.st_ino
                        ) == self._file_identity:
                            os.unlink(self._filename, dir_fd=self._directory_fd)
                    except FileNotFoundError:
                        pass
            finally:
                os.close(self._directory_fd)
                self._directory_fd = None
                self._filename = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
