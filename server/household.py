"""Household (multi-user) mode: config flag, vault resolution, identity binding.

Household mode is opt-in via ``household.enabled`` in config.yml. While it is
off, every code path behaves exactly as before: one shared notes root, one
conversation store, no per-turn identity.

When enabled:

* Each profile gets a private vault — its ``vault_path`` when bound, else
  ``data/people/<user_id>/vault`` — and a private conversation database.
* Unidentified context (no PIN session, unmatched voice) still falls back to
  the *general household* store: the configured notes root and the shared
  conversation database beside config.yml, exactly as in single-user mode.
  Enabling profiles only adds private stores on top; it never partitions the
  household's own data away, so no migration step is required when turning
  the mode on for an existing installation.
* A resolved :class:`~core.satellite_context.UserIdentity` is bound to a
  ContextVar by the dashboard middleware (PIN session) or by the turn worker
  (voice match). Notes tools, prompts and conversation lookups resolve their
  store from that identity, so concurrent people never see each other's data.
* Identity is always resolved server-side. A user id supplied by a prompt,
  tool argument or client header is never honoured.
"""

import logging
import os
import re
import threading
from pathlib import Path
from typing import Optional

from core.satellite_context import UserIdentity

logger = logging.getLogger(__name__)

PEOPLE_DIR = Path(os.environ.get("FULLOCH_PEOPLE_DIR", "./data/people"))

_lock = threading.Lock()
_cache: dict = {"enabled": None, "mtime": None, "path": None}


def config_path() -> Path:
    return Path(os.environ.get("FULLOCH_CONFIG_PATH", "./data/config.yml"))


def household_enabled(path: Optional[str] = None) -> bool:
    """True when ``household.enabled`` is explicitly true in config.yml.

    Cached on the config file's mtime so hot paths (every notes lookup, every
    turn) stay cheap while still picking up edits without a restart.
    """
    p = Path(path) if path else config_path()
    try:
        stat = p.stat()
        key = (str(p), stat.st_mtime_ns)
    except OSError:
        key = (str(p), None)
    with _lock:
        if _cache["enabled"] is not None and (_cache["path"], _cache["mtime"]) == (key[0], key[1]):
            return _cache["enabled"]
    enabled = False
    try:
        import yaml

        with open(p, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        household = cfg.get("household") if isinstance(cfg, dict) else None
        enabled = bool(isinstance(household, dict) and household.get("enabled") is True)
    except FileNotFoundError:
        enabled = False
    except Exception:
        logger.warning("Could not read household config from %s; treating as disabled", p)
    with _lock:
        _cache.update({"enabled": enabled, "mtime": key[1], "path": key[0]})
    return enabled


def people_dir() -> Path:
    return PEOPLE_DIR


def default_vault(user_id: str) -> Path:
    """Private vault for a profile without an explicit binding."""
    return PEOPLE_DIR / user_id / "vault"


def user_db_path(user_id: str) -> Path:
    """Private conversation database for a profile."""
    return PEOPLE_DIR / user_id / "conversations.sqlite3"


def resolve_identity(
    user_id: str,
    *,
    source: str = "pin",
    profile_revision: int = 0,
    vault: Optional[Path] = None,
    calendar_entity: Optional[str] = None,
    todo_entity: Optional[str] = None,
) -> UserIdentity:
    """Build a validated identity; the vault root is always resolved here.

    Rejects ids that are not safe path segments so a crafted id can never
    escape the people directory. ``calendar_entity`` / ``todo_entity`` carry
    the person's optional Home Assistant entity overrides (None = shared
    household entity); they are validated on write by the profile store, and
    a malformed hand-edited value is dropped here rather than trusted.
    """
    if not user_id or not all(c.isalnum() or c in "-_" for c in user_id) or len(user_id) > 64:
        raise ValueError("invalid user_id")
    root = (vault if vault is not None else default_vault(user_id)).expanduser()
    return UserIdentity(
        user_id=user_id,
        source=source,
        profile_revision=profile_revision,
        vault_path=root.resolve(),
        calendar_entity=_clean_entity_override(calendar_entity, "calendar"),
        todo_entity=_clean_entity_override(todo_entity, "todo"),
    )


_ENTITY_ID_RE = re.compile(r"^[a-z_][a-z0-9_]*\.[a-z0-9_]+$")


def _clean_entity_override(value: Optional[str], domain: str) -> Optional[str]:
    """Return the override if it is a well-formed entity id, else None."""
    if not isinstance(value, str):
        return None
    eid = value.strip()
    if eid and _ENTITY_ID_RE.match(eid) and eid.startswith(f"{domain}."):
        return eid
    if eid:
        logger.warning("Ignoring malformed %s_entity override %r", domain, value)
    return None


def identity_for_session(session_id: str) -> Optional[UserIdentity]:
    """Resolve a profile-session cookie to an identity, or None.

    The session must be valid, the profile must exist and be enabled, and the
    profile's stored session revision must match (a PIN reset or disable
    invalidates every outstanding session).
    """
    if not session_id:
        return None
    from .profile_sessions import verify_session
    from .profile_store import get_profile

    session = verify_session(session_id)
    if session is None:
        return None
    profile = get_profile(session.user_id)
    if profile is None or not profile.enabled:
        return None
    if session.profile_revision != profile.session_revision:
        # PIN reset, rename or disable after this session was issued.
        return None
    try:
        vault = Path(profile.vault_path) if profile.vault_path else None
        return resolve_identity(
            profile.user_id,
            source="pin",
            profile_revision=profile.session_revision,
            vault=vault,
            calendar_entity=profile.calendar_entity,
            todo_entity=profile.todo_entity,
        )
    except ValueError:
        logger.warning("Profile %s has an unusable user_id; refusing identity", profile.user_id)
        return None


def identity_for_user(user_id: str, *, source: str = "pin") -> Optional[UserIdentity]:
    """Resolve a profile id straight to its identity, ignoring sessions.

    Background jobs and other deferred work carry ownership directly (a
    persisted ``owner_user_id``), and shared-microphone voice matches bind
    through here, not a cookie, so they resolve via ``source="voice"``.
    Returns None when the profile is missing, disabled, or has an unusable
    user_id. Deferred private work must stop in that case. The current
    ``session_revision`` is stamped onto the identity so delayed writes can
    detect a profile that changed since the match.
    """
    from .profile_store import get_profile

    profile = get_profile(user_id)
    if profile is None or not profile.enabled:
        return None
    try:
        vault = Path(profile.vault_path) if profile.vault_path else None
        return resolve_identity(
            profile.user_id,
            source=source,
            profile_revision=profile.session_revision,
            vault=vault,
            calendar_entity=profile.calendar_entity,
            todo_entity=profile.todo_entity,
        )
    except ValueError:
        logger.warning("Profile %s has an unusable user_id; refusing identity", user_id)
        return None
