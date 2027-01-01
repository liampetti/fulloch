"""Profile session management for short-lived PIN-based authentication.

Unlike the long-lived dashboard password sessions (1 year), profile sessions
expire after 15 minutes of idle time and 8 hours absolute. They grant access
to the user's own profile only — not administration, setup or provisioning.
"""

import json
import logging
import os
import secrets
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# Guards the read-modify-write cycles below (login, touch-on-verify, revoke).
# Without it two concurrent requests can interleave load/save and silently
# drop each other's sessions.
_WRITE_LOCK = threading.RLock()

PROFILE_COOKIE = "fulloch_profile"
PROFILE_IDLE_TIMEOUT = 15 * 60  # 15 minutes
PROFILE_ABSOLUTE_TIMEOUT = 8 * 60 * 60  # 8 hours

PROFILE_SESSIONS_PATH = os.environ.get("FULLOCH_PROFILE_SESSIONS_PATH", "data/profile_sessions.json")


@dataclass
class ProfileSession:
    """Server-side profile session state."""
    session_id: str
    user_id: str
    created_at: float
    last_used_at: float
    profile_revision: int = 0

    def is_idle_expired(self) -> bool:
        """Check if session has been idle too long."""
        return (time.time() - self.last_used_at) > PROFILE_IDLE_TIMEOUT

    def is_absolutely_expired(self) -> bool:
        """Check if session has exceeded absolute age limit."""
        return (time.time() - self.created_at) > PROFILE_ABSOLUTE_TIMEOUT

    def is_expired(self) -> bool:
        """Session is expired if idle or absolutely expired."""
        return self.is_idle_expired() or self.is_absolutely_expired()

    def touch(self) -> None:
        """Update last_used_at to reset idle timer."""
        self.last_used_at = time.time()


def load_sessions(path: str = PROFILE_SESSIONS_PATH) -> dict:
    """Read persisted profile sessions, dropping any expired. Empty if absent."""
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)

        if not isinstance(raw, dict):
            return {}

        sessions = {}
        for session_id, data in raw.items():
            if not isinstance(data, dict):
                continue

            session = ProfileSession(**data)
            if session.is_expired():
                continue

            sessions[session_id] = asdict(session)

        return sessions
    except FileNotFoundError:
        return {}
    except Exception:
        return {}


def save_sessions(sessions: dict, path: str = PROFILE_SESSIONS_PATH) -> None:
    """Persist profile sessions atomically, owner-only.

    A unique temp file per write (never a fixed ``.tmp``) so two concurrent
    writers cannot interleave into one corrupted file, and 0600 permissions
    because the values are bearer session tokens.
    """
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)

    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".profile_sessions-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(sessions, f, indent=2)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def create_session(user_id: str, path: str = PROFILE_SESSIONS_PATH, profile_revision: int = 0) -> str:
    """Create new profile session for user_id. Returns session_id.

    ``profile_revision`` pins the session to the profile state at creation:
    a PIN reset, rename or disable bumps the revision and invalidates the
    session on next use.
    """
    session_id = secrets.token_urlsafe(32)
    now = time.time()

    session = ProfileSession(
        session_id=session_id,
        user_id=user_id,
        created_at=now,
        last_used_at=now,
        profile_revision=profile_revision,
    )

    with _WRITE_LOCK:
        sessions = load_sessions(path)
        sessions[session_id] = asdict(session)
        save_sessions(sessions, path)

    logger.info("Created profile session for user %s", user_id)
    return session_id


def verify_session(session_id: str, path: str = PROFILE_SESSIONS_PATH) -> Optional[ProfileSession]:
    """Return ProfileSession if valid, else None. Touches on success."""
    with _WRITE_LOCK:
        sessions = load_sessions(path)
        data = sessions.get(session_id)

        if data is None:
            return None

        session = ProfileSession(**data)
        if session.is_expired():
            return None

        session.touch()
        sessions[session_id] = asdict(session)
        save_sessions(sessions, path)

    return session


def revoke_session(session_id: str, path: str = PROFILE_SESSIONS_PATH) -> None:
    """Delete session. Called on lock, PIN reset, profile disable."""
    with _WRITE_LOCK:
        sessions = load_sessions(path)
        if session_id in sessions:
            del sessions[session_id]
            save_sessions(sessions, path)
            logger.info("Revoked profile session %s", session_id[:16])


def revoke_all_user_sessions(user_id: str, path: str = PROFILE_SESSIONS_PATH) -> None:
    """Revoke all sessions for a user. Called on PIN reset or profile deletion."""
    with _WRITE_LOCK:
        sessions = load_sessions(path)
        to_delete = [
            sid for sid, data in sessions.items()
            if data["user_id"] == user_id
        ]

        for sid in to_delete:
            del sessions[sid]

        if to_delete:
            save_sessions(sessions, path)
            logger.info("Revoked %d sessions for user %s", len(to_delete), user_id)


def cleanup_expired(path: str = PROFILE_SESSIONS_PATH) -> int:
    """Compact the session file, dropping expired entries for good.

    ``load_sessions`` already filters expired sessions on read, so this
    rewrites the file to discard them; the filtered count is always 0.
    """
    sessions = load_sessions(path)
    save_sessions(sessions, path)
    return 0
