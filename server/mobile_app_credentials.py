"""Protected mobile app credentials and separate satellite grants."""

import hashlib
import os
import re
import secrets
import sqlite3
import stat
from contextlib import contextmanager
from pathlib import Path

_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}\Z")
_ID = re.compile(r"[0-9a-f]{32}\Z")


class MobileAppCredentials:
    """Store token hashes in a private SQLite database, shared across workers."""

    def __init__(self, directory: Path, *, capacity: int = 100):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or not 1 <= capacity <= 1000:
            raise ValueError("invalid mobile credential capacity")
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        directory_fd = os.open(directory, flags)
        try:
            info = os.fstat(directory_fd)
            if info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise PermissionError("credential directory must be owned by the user and private")
            fd = os.open(
                "mobile-apps.sqlite3", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600,
                dir_fd=directory_fd,
            )
            try:
                info = os.fstat(fd)
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_uid != os.geteuid()
                    or info.st_mode & 0o077
                    or info.st_nlink != 1
                ):
                    raise PermissionError("credential database must be a private regular file")
            finally:
                os.close(fd)
        finally:
            os.close(directory_fd)
        self._path = str(Path(directory) / "mobile-apps.sqlite3")
        self._capacity = capacity
        with self._connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS mobile_apps ("
                "id TEXT PRIMARY KEY, label TEXT NOT NULL, token_hash BLOB NOT NULL UNIQUE)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS mobile_satellites ("
                "device_id TEXT PRIMARY KEY REFERENCES mobile_apps(id) ON DELETE CASCADE, "
                "token_hash BLOB NOT NULL UNIQUE)"
            )

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self._path, timeout=10)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        finally:
            connection.close()

    def issue(self, label: str) -> tuple[str, str]:
        """Create a credential and return its ID and secret once."""
        if (
            not isinstance(label, str) or not label.strip()
            or len(label.encode("utf-8")) > 64
            or any(ord(char) < 32 or ord(char) == 127 for char in label)
        ):
            raise ValueError("invalid device label")
        device_id = secrets.token_hex(16)
        token = secrets.token_urlsafe(32)
        digest = hashlib.sha256(token.encode("ascii")).digest()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            count = connection.execute("SELECT COUNT(*) FROM mobile_apps").fetchone()[0]
            if count >= self._capacity:
                raise OverflowError("too many paired apps")
            connection.execute(
                "INSERT INTO mobile_apps (id, label, token_hash) VALUES (?, ?, ?)",
                (device_id, label.strip(), digest),
            )
        return device_id, token

    def authenticate(self, token: str) -> str | None:
        """Return the current device ID, or None for invalid/revoked credentials."""
        if not isinstance(token, str) or not _TOKEN.fullmatch(token):
            return None
        digest = hashlib.sha256(token.encode("ascii")).digest()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id FROM mobile_apps WHERE token_hash = ?", (digest,),
            ).fetchone()
        return row[0] if row else None

    def list_devices(self) -> list[tuple[str, str]]:
        """List device IDs and untrusted labels, never hashes or secrets."""
        with self._connect() as connection:
            return connection.execute(
                "SELECT id, label FROM mobile_apps ORDER BY id",
            ).fetchall()

    def list_device_details(self) -> list[tuple[str, str, bool]]:
        """List paired apps and whether each has a separate satellite grant."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT a.id, a.label, s.device_id IS NOT NULL FROM mobile_apps a "
                "LEFT JOIN mobile_satellites s ON s.device_id = a.id ORDER BY a.id",
            ).fetchall()
        return [(device_id, label, bool(authorized)) for device_id, label, authorized in rows]

    def issue_satellite(self, device_id: str) -> str | None:
        """Explicitly issue or rotate a separate satellite secret for a paired app."""
        if not isinstance(device_id, str) or not _ID.fullmatch(device_id):
            return None
        token = secrets.token_urlsafe(32)
        digest = hashlib.sha256(token.encode("ascii")).digest()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            exists = connection.execute(
                "SELECT 1 FROM mobile_apps WHERE id = ?", (device_id,),
            ).fetchone()
            if not exists:
                return None
            connection.execute(
                "INSERT INTO mobile_satellites (device_id, token_hash) VALUES (?, ?) "
                "ON CONFLICT(device_id) DO UPDATE SET token_hash = excluded.token_hash",
                (device_id, digest),
            )
        return token

    def authenticate_satellite(self, device_id: str, token: str) -> bool:
        """Require an extant app and its independently issued satellite secret."""
        return self.authenticated_satellite_label(device_id, token) is not None

    def authenticated_satellite_label(self, device_id: str, token: str) -> str | None:
        """Return the untrusted pairing label only for a valid satellite grant."""
        if (not isinstance(device_id, str) or not _ID.fullmatch(device_id)
                or not isinstance(token, str) or not _TOKEN.fullmatch(token)):
            return None
        digest = hashlib.sha256(token.encode("ascii")).digest()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT mobile_apps.label FROM mobile_satellites JOIN mobile_apps ON mobile_apps.id = mobile_satellites.device_id "
                "WHERE mobile_satellites.device_id = ? AND mobile_satellites.token_hash = ?",
                (device_id, digest),
            ).fetchone()
        return row[0] if row else None

    def revoke_satellite(self, device_id: str) -> bool:
        """Revoke satellite access without unpairing the app."""
        if not isinstance(device_id, str) or not _ID.fullmatch(device_id):
            return False
        with self._connect() as connection:
            return connection.execute(
                "DELETE FROM mobile_satellites WHERE device_id = ?", (device_id,),
            ).rowcount == 1

    def revoke(self, device_id: str) -> bool:
        """Invalidate future authentication for one device."""
        if not isinstance(device_id, str) or not _ID.fullmatch(device_id):
            return False
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM mobile_apps WHERE id = ?", (device_id,))
            return cursor.rowcount == 1
