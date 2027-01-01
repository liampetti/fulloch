"""Atomic JSON profile store for multi-user household support.

Profiles persist to data/profiles.json with owner-only permissions. Each
profile has an immutable user_id, display name, PIN hash, vault binding,
optional Voice ID reference, and optional Home Assistant calendar/todo entity
overrides (the person's own lists instead of the shared household ones).
PINs are stored as salted PBKDF2 verifiers using the same helpers as the
dashboard password.
"""

import json
import logging
import os
import re
import secrets
import tempfile
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)
_WRITE_LOCK = threading.RLock()
# Sentinel for "field was supplied as None" — a plain None can't distinguish
# "leave unchanged" from "clear the stored value".
_UNSET = object()


DEFAULT_PATH = "./data/profiles.json"


@dataclass
class Profile:
    """Single user profile in a household setup."""
    user_id: str
    name: str
    pin_hash: str
    vault_path: Optional[str] = None
    # Optional per-person Home Assistant entity overrides for the calendar and
    # todo tools. None means "use the shared household entity" (autodetected
    # calendar / configured todo). Validated as domain-matching entity ids on
    # write; tools never act on a malformed value.
    calendar_entity: Optional[str] = None
    todo_entity: Optional[str] = None
    voice_ref: Optional[str] = None
    enabled: bool = True
    # Explicit per-person consent for Voice ID matching on shared
    # microphones. Off until the person allows it; revoking excludes them
    # from recognition immediately (the registry re-reads the store).
    allow_shared_mic: bool = False
    session_revision: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def _validate_pin(pin: str) -> bool:
    """PIN must be exactly 6 ASCII digits (preserving leading zeros)."""
    if not isinstance(pin, str) or len(pin) != 6:
        return False
    return pin.isdigit()


def _validate_name(name: str) -> bool:
    """Name must be non-empty after trimming."""
    if not isinstance(name, str):
        return False
    return bool(name.strip())


# Home Assistant entity ids look like ``domain.object_id`` (both lowercase).
_ENTITY_ID_RE = re.compile(r"^[a-z_][a-z0-9_]*\.[a-z0-9_]+$")


def validate_entity_override(value: Any, domain: str) -> Optional[str]:
    """Return a normalised entity id, or raise ValueError.

    ``domain`` is the required HA domain prefix (``calendar`` / ``todo``).
    ``None`` passes through unchanged (means "use the shared entity").
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Entity override must be a string")
    eid = value.strip()
    if not eid:
        return None
    if not _ENTITY_ID_RE.match(eid) or not eid.startswith(f"{domain}."):
        raise ValueError(
            f"Entity override must look like '{domain}.something' (got {value!r})"
        )
    return eid


def load(path: str = DEFAULT_PATH) -> dict:
    """Return {user_id: Profile dict} (empty if absent or unreadable)."""
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text())
        if not isinstance(raw, dict):
            logger.warning("profiles.json must contain an object, got %s", type(raw))
            return {}
        return raw
    except Exception as e:
        logger.warning("Could not read %s: %s", path, e)
        return {}


def _write(profiles: dict, p: Path) -> None:
    """Atomic JSON write with owner-only permissions."""
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(profiles, f, indent=2)
            f.write("\n")
        os.replace(tmp, str(p))
        os.chmod(p, 0o600)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def create_profile(
    name: str,
    pin: str,
    vault_path: Optional[str] = None,
    path: str = DEFAULT_PATH,
) -> Profile:
    """Create a new profile with a random user_id and hashed PIN."""
    if not _validate_name(name):
        raise ValueError("Name must be non-empty")
    if not _validate_pin(pin):
        raise ValueError("PIN must be exactly 6 digits")

    from .auth import hash_password

    with _WRITE_LOCK:
        profiles = load(path)

        # Case-insensitive name uniqueness (trimmed).
        name_lower = name.strip().lower()
        for existing in profiles.values():
            if existing["name"].strip().lower() == name_lower:
                raise ValueError(f"A profile named '{name}' already exists")

        user_id = secrets.token_urlsafe(16)
        pin_hash = hash_password(pin)

        profile = Profile(
            user_id=user_id,
            name=name.strip(),
            pin_hash=pin_hash,
            vault_path=vault_path,
        )

        profiles[user_id] = asdict(profile)
        _write(profiles, Path(path))

        logger.info("Created profile '%s' (%s)", profile.name, user_id)
        return profile


def get_profile(user_id: str, path: str = DEFAULT_PATH) -> Optional[Profile]:
    """Return Profile by user_id, or None if not found."""
    profiles = load(path)
    data = profiles.get(user_id)
    if data is None:
        return None
    return Profile(**data)


def verify_pin(user_id: str, pin: str, path: str = DEFAULT_PATH) -> bool:
    """Check PIN against stored hash. Never logs the PIN."""
    from .auth import verify_password

    profiles = load(path)
    data = profiles.get(user_id)
    if data is None:
        return False

    profile = Profile(**data)
    result = verify_password(pin, profile.pin_hash)

    if not result:
        logger.warning("PIN verification failed for user %s", user_id)

    return result


def update_profile(
    user_id: str,
    *,
    name: Optional[str] = None,
    pin: Optional[str] = None,
    vault_path: Any = _UNSET,
    voice_ref: Any = _UNSET,
    calendar_entity: Any = _UNSET,
    todo_entity: Any = _UNSET,
    allow_shared_mic: Optional[bool] = None,
    enabled: Optional[bool] = None,
    path: str = DEFAULT_PATH,
) -> Profile:
    """Update profile fields atomically.

    Pass ``vault_path=None`` or ``voice_ref=None`` to clear a binding; fields
    left at their default stay untouched. Identity-affecting changes bump
    ``session_revision`` (signing out that user's profile sessions); Voice ID
    enrollment, shared-microphone consent and calendar/todo entity overrides do
    not, so none of them ever logs the person out. Entity overrides accept
    ``None`` to fall back to the shared household entities and are validated
    as ``calendar.*`` / ``todo.*`` entity ids.
    """
    from .auth import hash_password

    with _WRITE_LOCK:
        profiles = load(path)
        data = profiles.get(user_id)
        if data is None:
            raise ValueError(f"Profile {user_id} not found")

        profile = Profile(**data)
        bump_revision = False

        if name is not None:
            if not _validate_name(name):
                raise ValueError("Name must be non-empty")
            # Check uniqueness (case-insensitive) against others.
            name_lower = name.strip().lower()
            for other_id, other_data in profiles.items():
                if other_id == user_id:
                    continue
                if other_data["name"].strip().lower() == name_lower:
                    raise ValueError(f"A profile named '{name}' already exists")
            profile.name = name.strip()
            bump_revision = True

        if pin is not None:
            if not _validate_pin(pin):
                raise ValueError("PIN must be exactly 6 digits")
            profile.pin_hash = hash_password(pin)
            bump_revision = True

        if vault_path is not _UNSET:
            # Vault path can be cleared with None or updated with a string.
            profile.vault_path = vault_path
            bump_revision = True

        if calendar_entity is not _UNSET:
            # Routing-only override: applies on the next identity resolution,
            # never signs anybody out.
            profile.calendar_entity = validate_entity_override(calendar_entity, "calendar")

        if todo_entity is not _UNSET:
            profile.todo_entity = validate_entity_override(todo_entity, "todo")

        if voice_ref is not _UNSET:
            # Enrollment state only; signing nobody out.
            profile.voice_ref = voice_ref

        if allow_shared_mic is not None:
            # Consent state only; the recognition registry re-reads the store,
            # so revoking excludes the person from matching without a restart
            # and without signing anybody out.
            profile.allow_shared_mic = bool(allow_shared_mic)

        if enabled is not None:
            profile.enabled = enabled
            bump_revision = True

        if bump_revision:
            profile.updated_at = datetime.now(timezone.utc).isoformat()
            profile.session_revision += 1

        profiles[user_id] = asdict(profile)
        _write(profiles, Path(path))

        logger.info("Updated profile '%s' (%s)", profile.name, user_id)
        return profile


def delete_profile(user_id: str, path: str = DEFAULT_PATH) -> None:
    """Remove profile from store. Does not delete vault or voice files."""
    with _WRITE_LOCK:
        profiles = load(path)
        if user_id not in profiles:
            raise ValueError(f"Profile {user_id} not found")

        data = profiles[user_id]
        profile = Profile(**data)
        del profiles[user_id]

        _write(profiles, Path(path))
        logger.info("Deleted profile '%s' (%s)", profile.name, user_id)


def list_profiles(path: str = DEFAULT_PATH) -> list[Profile]:
    """Return all profiles, sorted by creation time."""
    profiles = load(path)
    result = [Profile(**data) for data in profiles.values()]
    result.sort(key=lambda p: p.created_at)
    return result


def list_enabled_profiles(path: str = DEFAULT_PATH) -> list[Profile]:
    """Return only enabled profiles for voice matching."""
    return [p for p in list_profiles(path) if p.enabled]
