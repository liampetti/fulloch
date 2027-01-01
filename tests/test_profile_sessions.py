"""Tests for profile session management."""

import time

import pytest

from server.profile_sessions import (
    PROFILE_ABSOLUTE_TIMEOUT,
    PROFILE_IDLE_TIMEOUT,
    ProfileSession,
    create_session,
    revoke_all_user_sessions,
    revoke_session,
    verify_session,
)


@pytest.fixture
def temp_path():
    """Provide a temporary sessions.json path."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmpdir:
        yield str(Path(tmpdir) / "sessions.json")


def test_create_session(temp_path):
    """Can create a profile session."""
    session_id = create_session("user-123", path=temp_path)

    assert session_id
    assert len(session_id) > 20  # URL-safe token.


def test_verify_session(temp_path):
    """Can verify a valid session."""
    session_id = create_session("user-123", path=temp_path)

    session = verify_session(session_id, path=temp_path)

    assert session is not None
    assert session.user_id == "user-123"


def test_verify_session_expired(temp_path, monkeypatch):
    """Expired sessions are rejected."""
    session_id = create_session("user-123", path=temp_path)

    # Fast-forward past idle timeout.
    current_time = time.time()
    monkeypatch.setattr(time, "time", lambda: current_time + PROFILE_IDLE_TIMEOUT + 1)

    session = verify_session(session_id, path=temp_path)

    assert session is None


def test_revoke_session(temp_path):
    """Can revoke a session."""
    session_id = create_session("user-123", path=temp_path)

    revoke_session(session_id, path=temp_path)

    session = verify_session(session_id, path=temp_path)

    assert session is None


def test_revoke_all_user_sessions(temp_path):
    """Can revoke all sessions for a user."""
    session_id_1 = create_session("user-123", path=temp_path)
    session_id_2 = create_session("user-123", path=temp_path)
    session_id_3 = create_session("user-456", path=temp_path)

    revoke_all_user_sessions("user-123", path=temp_path)

    assert verify_session(session_id_1, path=temp_path) is None
    assert verify_session(session_id_2, path=temp_path) is None
    assert verify_session(session_id_3, path=temp_path) is not None  # Different user.


def test_session_idle_timeout():
    """Session is idle-expired after PROFILE_IDLE_TIMEOUT."""
    session = ProfileSession(
        session_id="test",
        user_id="user-123",
        created_at=time.time() - PROFILE_IDLE_TIMEOUT - 1,
        last_used_at=time.time() - PROFILE_IDLE_TIMEOUT - 1,
    )

    assert session.is_idle_expired() is True
    assert session.is_expired() is True


def test_session_absolute_timeout():
    """Session is absolutely expired after PROFILE_ABSOLUTE_TIMEOUT."""
    session = ProfileSession(
        session_id="test",
        user_id="user-123",
        created_at=time.time() - PROFILE_ABSOLUTE_TIMEOUT - 1,
        last_used_at=time.time(),  # Recently used.
    )

    assert session.is_absolutely_expired() is True
    assert session.is_expired() is True


def test_session_touch():
    """Touching a session updates last_used_at."""
    now = time.time()
    session = ProfileSession(
        session_id="test",
        user_id="user-123",
        created_at=now,
        last_used_at=now - 100,
    )

    session.touch()

    assert session.last_used_at > now - 100
