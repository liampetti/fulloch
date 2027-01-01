"""Tests for profile store and session management."""

import tempfile
from pathlib import Path

import pytest

from server.profile_store import (
    create_profile,
    delete_profile,
    get_profile,
    list_enabled_profiles,
    list_profiles,
    update_profile,
    verify_pin,
)


@pytest.fixture
def temp_path():
    """Provide a temporary profiles.json path."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield str(Path(tmpdir) / "profiles.json")


def test_create_profile(temp_path):
    """Can create a profile with name and PIN."""
    profile = create_profile("Alice", "123456", path=temp_path)

    assert profile.name == "Alice"
    assert profile.pin_hash  # PBKDF2 hash stored, not plaintext.
    assert profile.enabled is True


def test_create_profile_duplicate_name(temp_path):
    """Cannot create two profiles with the same name (case-insensitive)."""
    create_profile("Alice", "123456", path=temp_path)

    with pytest.raises(ValueError, match="already exists"):
        create_profile("alice", "654321", path=temp_path)


def test_create_profile_invalid_pin(temp_path):
    """PIN must be exactly 6 digits."""
    with pytest.raises(ValueError, match="6 digits"):
        create_profile("Alice", "123", path=temp_path)

    with pytest.raises(ValueError, match="6 digits"):
        create_profile("Alice", "abcdef", path=temp_path)


def test_verify_pin(temp_path):
    """PIN verification works correctly."""
    profile = create_profile("Alice", "123456", path=temp_path)

    assert verify_pin(profile.user_id, "123456", path=temp_path) is True
    assert verify_pin(profile.user_id, "654321", path=temp_path) is False


def test_verify_pin_leading_zero(temp_path):
    """Leading zeros are preserved (PINs are strings, not integers)."""
    profile = create_profile("Alice", "012345", path=temp_path)

    assert verify_pin(profile.user_id, "012345", path=temp_path) is True
    assert verify_pin(profile.user_id, "12345", path=temp_path) is False


def test_update_profile_pin(temp_path):
    """Can update PIN."""
    profile = create_profile("Alice", "123456", path=temp_path)

    updated = update_profile(profile.user_id, pin="654321", path=temp_path)

    assert updated.pin_hash != profile.pin_hash
    assert verify_pin(profile.user_id, "654321", path=temp_path) is True
    assert verify_pin(profile.user_id, "123456", path=temp_path) is False


def test_update_profile_name(temp_path):
    """Can update name."""
    profile = create_profile("Alice", "123456", path=temp_path)

    updated = update_profile(profile.user_id, name="Alicia", path=temp_path)

    assert updated.name == "Alicia"


def test_delete_profile(temp_path):
    """Can delete profile."""
    profile = create_profile("Alice", "123456", path=temp_path)

    delete_profile(profile.user_id, path=temp_path)

    assert get_profile(profile.user_id, path=temp_path) is None


def test_list_profiles(temp_path):
    """Can list all profiles."""
    create_profile("Alice", "123456", path=temp_path)
    create_profile("Bob", "654321", path=temp_path)

    profiles = list_profiles(path=temp_path)

    assert len(profiles) == 2
    assert {p.name for p in profiles} == {"Alice", "Bob"}


def test_list_enabled_profiles(temp_path):
    """Can list only enabled profiles."""
    alice = create_profile("Alice", "123456", path=temp_path)
    create_profile("Bob", "654321", path=temp_path)

    # Disable Alice.
    update_profile(alice.user_id, enabled=False, path=temp_path)

    enabled = list_enabled_profiles(path=temp_path)

    assert len(enabled) == 1
    assert enabled[0].name == "Bob"


def test_profile_permissions(temp_path):
    """Profile file has owner-only permissions (0o600)."""
    create_profile("Alice", "123456", path=temp_path)

    path = Path(temp_path)
    assert path.exists()

    mode = path.stat().st_mode & 0o777
    assert mode == 0o600


def test_entity_overrides_round_trip(temp_path):
    """Calendar/todo entity overrides persist and can be cleared."""
    alice = create_profile("Alice", "123456", path=temp_path)
    assert alice.calendar_entity is None
    assert alice.todo_entity is None

    update_profile(
        alice.user_id,
        calendar_entity="calendar.alice",
        todo_entity="todo.alice",
        path=temp_path,
    )
    reloaded = get_profile(alice.user_id, path=temp_path)
    assert reloaded.calendar_entity == "calendar.alice"
    assert reloaded.todo_entity == "todo.alice"

    # Whitespace around a value is normalised; empty string clears.
    update_profile(alice.user_id, calendar_entity="  calendar.bob_home  ", path=temp_path)
    assert get_profile(alice.user_id, path=temp_path).calendar_entity == "calendar.bob_home"

    update_profile(alice.user_id, calendar_entity=None, todo_entity=None, path=temp_path)
    cleared = get_profile(alice.user_id, path=temp_path)
    assert cleared.calendar_entity is None
    assert cleared.todo_entity is None


def test_entity_overrides_do_not_bump_session_revision(temp_path):
    """Changing routing overrides never signs the person out."""
    alice = create_profile("Alice", "123456", path=temp_path)
    before = get_profile(alice.user_id, path=temp_path).session_revision

    update_profile(alice.user_id, calendar_entity="calendar.alice", path=temp_path)

    after = get_profile(alice.user_id, path=temp_path)
    assert after.session_revision == before


def test_entity_overrides_validate_domain_and_shape(temp_path):
    """Overrides must be entity ids in the matching domain."""
    alice = create_profile("Alice", "123456", path=temp_path)

    # Wrong domain for the field.
    with pytest.raises(ValueError, match="todo"):
        update_profile(alice.user_id, calendar_entity="todo.shopping_list", path=temp_path)
    with pytest.raises(ValueError, match="calendar"):
        update_profile(alice.user_id, todo_entity="calendar.alice", path=temp_path)

    # Not an entity id at all.
    with pytest.raises(ValueError):
        update_profile(alice.user_id, calendar_entity="not an entity", path=temp_path)
    with pytest.raises(ValueError):
        update_profile(alice.user_id, todo_entity="Calendar.Alice", path=temp_path)

    # Nothing was written by the failed attempts.
    unchanged = get_profile(alice.user_id, path=temp_path)
    assert unchanged.calendar_entity is None
    assert unchanged.todo_entity is None


def test_legacy_profile_without_entity_fields_loads(temp_path):
    """profiles.json written before the override fields still loads."""
    import json

    path = Path(temp_path)
    path.write_text(json.dumps({
        "legacy-id": {
            "user_id": "legacy-id",
            "name": "Legacy",
            "pin_hash": "x",
            "vault_path": None,
            "voice_ref": None,
            "enabled": True,
            "allow_shared_mic": False,
            "session_revision": 0,
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
        }
    }))

    profile = get_profile("legacy-id", path=temp_path)
    assert profile.calendar_entity is None
    assert profile.todo_entity is None
