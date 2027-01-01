"""Profile management routes: create, list, switch, lock, PIN reset.

These routes are operator-only (require dashboard password session) or
profile-only (require valid profile session). PIN authentication grants
access to the user's own data — not setup, provisioning or other users.

Profile management additionally requires ``household.enabled`` in config:
while the flag is off the installation behaves as a single user and every
management route refuses. The login picker (GET /profiles) stays readable so
a household can sign in, but it never exposes vault paths or voice data.
"""

import logging
import math
import threading
import time
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, validator

from .lifecycle import AppContext
from .profile_sessions import (
    PROFILE_COOKIE,
    create_session,
    revoke_all_user_sessions,
    revoke_session,
    verify_session,
)
from .profile_store import (
    create_profile,
    delete_profile,
    get_profile,
    list_profiles,
    update_profile,
    verify_pin,
)
from .voice_id_wizard import purge_drafts_for_session, purge_drafts_for_user

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PIN brute-force throttle
#
# Per (user_id, client host) with escalating cooldowns: after
# ``PIN_MAX_ATTEMPTS`` consecutive failures each further attempt extends the
# lockout (``PIN_BASE_LOCKOUT_S`` doubling, capped at ``PIN_MAX_LOCKOUT_S``).
# Counters are in-memory only — a restart clears them, which is acceptable
# for the single-process home server; the plan's persistent store is future
# work. A successful PIN clears the counter. PINs are never logged.
# ---------------------------------------------------------------------------
PIN_MAX_ATTEMPTS = 5
PIN_BASE_LOCKOUT_S = 60.0
PIN_MAX_LOCKOUT_S = 900.0
_pin_state_lock = threading.Lock()
_pin_failures: dict = {}  # key -> [consecutive_failures, locked_until_epoch]


def _pin_key(request: Request, user_id: str) -> str:
    host = request.client.host if request.client else "unknown"
    return f"{user_id}|{host}"


def _pin_locked_seconds(key: str) -> float:
    """Seconds this key remains locked out (0.0 when attempts are allowed)."""
    with _pin_state_lock:
        entry = _pin_failures.get(key)
        if not entry or entry[0] < PIN_MAX_ATTEMPTS:
            return 0.0
        return max(0.0, entry[1] - time.time())


def _pin_record_failure(key: str) -> float:
    """Record one failed PIN attempt; return the new lockout length, if any."""
    with _pin_state_lock:
        failures = _pin_failures.get(key, [0, 0.0])[0] + 1
        entry = [failures, 0.0]
        if failures >= PIN_MAX_ATTEMPTS:
            exponent = min(failures - PIN_MAX_ATTEMPTS, 20)
            lockout = min(PIN_BASE_LOCKOUT_S * (2**exponent), PIN_MAX_LOCKOUT_S)
            entry[1] = time.time() + lockout
            _pin_failures[key] = entry
            return lockout
        _pin_failures[key] = entry
        return 0.0


def _pin_clear(key: str) -> None:
    with _pin_state_lock:
        _pin_failures.pop(key, None)


def _cookie_secure(request: Request) -> bool:
    """Whether the profile cookie must carry the ``Secure`` flag.

    Secure is correct only when the dashboard itself is served over HTTPS.
    Plain-HTTP installs (the localhost default) must NOT mark the cookie
    Secure — browsers then drop it and PIN login silently fails. A TLS
    proxy forwards ``X-Forwarded-Proto``.
    """
    proto = request.headers.get("x-forwarded-proto", "")
    if proto:
        return proto.split(",")[0].strip().lower() == "https"
    return request.url.scheme == "https"


class CreateProfileRequest(BaseModel):
    name: str
    pin: str
    vault_path: Optional[str] = None

    @validator("name")
    def name_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("Name must be non-empty")
        return v.strip()

    @validator("pin")
    def pin_six_digits(cls, v):
        if not isinstance(v, str) or len(v) != 6 or not v.isdigit():
            raise ValueError("PIN must be exactly 6 digits")
        return v


class VaultPathRequest(BaseModel):
    path: str


class SwitchProfileRequest(BaseModel):
    user_id: str
    pin: str

    @validator("pin")
    def pin_six_digits(cls, v):
        if not isinstance(v, str) or len(v) != 6 or not v.isdigit():
            raise ValueError("PIN must be exactly 6 digits")
        return v


class ChangePinRequest(BaseModel):
    current_pin: str
    new_pin: str

    @validator("current_pin", "new_pin")
    def pin_six_digits(cls, v):
        if not isinstance(v, str) or len(v) != 6 or not v.isdigit():
            raise ValueError("PIN must be exactly 6 digits")
        return v


class SharedMicConsentRequest(BaseModel):
    enabled: bool = False


class EntityOverridesRequest(BaseModel):
    """Per-person Home Assistant calendar/todo entity overrides.

    Omitted fields stay unchanged; a null or empty string clears the
    override, falling back to the shared household entities. Values are
    validated as ``calendar.*`` / ``todo.*`` entity ids.
    """

    calendar_entity: Optional[str] = None
    todo_entity: Optional[str] = None


def register_profile_routes(app: FastAPI, context: AppContext) -> None:
    """Register profile management and authentication routes."""

    def _require_household() -> None:
        from .household import household_enabled

        if not household_enabled(context.config_path):
            raise HTTPException(status_code=403, detail="Household profiles are disabled.")

    def _end_learning_for(user_id: Optional[str]) -> None:
        """End `user_id`'s active Learn reservation (lock or profile switch).

        `routes_chat` installs the hook on the context; without it (e.g. the
        integration-only app) there is nothing to tear down. A teardown
        failure must never block the lock itself.
        """
        hook = getattr(context, "end_learning_for_user", None)
        if not user_id or not callable(hook):
            return
        try:
            hook(user_id)
        except Exception:
            logger.exception("Could not end the learning session for %s", user_id)

    def _require_operator(request: Request) -> None:
        """Installation-password session required for managing people."""
        from .auth import SESSION_COOKIE

        if not context.dashboard_password_hash:
            raise HTTPException(
                status_code=403, detail="Set a dashboard password to manage people."
            )
        sid = request.cookies.get(SESSION_COOKIE, "")
        if not (sid and sid in context.sessions):
            raise HTTPException(status_code=401, detail="Operator sign-in required.")

    def _require_own_profile(request: Request, user_id: str) -> None:
        """A valid profile session for this user, or the operator session."""
        from .auth import SESSION_COOKIE

        sid = request.cookies.get(SESSION_COOKIE, "")
        if sid and sid in context.sessions:
            return
        session = verify_session(request.cookies.get(PROFILE_COOKIE, ""))
        if session is None or session.user_id != user_id:
            raise HTTPException(status_code=401, detail="Sign in as this person first.")

    def _other_vaults(exclude_user_id: Optional[str] = None) -> list:
        """Vaults already bound to other profiles (for overlap refusal)."""
        from pathlib import Path as _P

        out = []
        for profile in list_profiles():
            if exclude_user_id is not None and profile.user_id == exclude_user_id:
                continue
            if profile.vault_path:
                out.append(_P(profile.vault_path))
        return out

    def _shared_notes_root():
        from tools import notes_root

        try:
            return notes_root.global_root()
        except Exception:
            return None

    @app.get("/profiles")
    def list_all_profiles() -> JSONResponse:
        """Login picker: names only. Never exposes vault paths or voice data."""
        profiles = list_profiles()
        return JSONResponse({
            "profiles": [
                {
                    "user_id": p.user_id,
                    "name": p.name,
                    "enabled": p.enabled,
                }
                for p in profiles
            ]
        })

    @app.post("/profiles")
    def create_new_profile(req: CreateProfileRequest, request: Request) -> JSONResponse:
        """Create a new profile. Operator-only."""
        _require_household()
        _require_operator(request)
        vault_path = None
        if req.vault_path and req.vault_path.strip():
            from .vault_binding import validate_vault_path

            try:
                vault_path = str(validate_vault_path(
                    req.vault_path,
                    other_vaults=_other_vaults(),
                    shared_root=_shared_notes_root(),
                ))
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
        try:
            profile = create_profile(
                name=req.name,
                pin=req.pin,
                vault_path=vault_path,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        logger.info("Profile created via dashboard: %s", profile.name)
        return JSONResponse({
            "user_id": profile.user_id,
            "name": profile.name,
        })

    @app.get("/profiles/manage")
    def manage_profiles(request: Request) -> JSONResponse:
        """Operator-only view: profiles with vault bindings and voice status."""
        _require_household()
        _require_operator(request)
        profiles = list_profiles()
        return JSONResponse({
            "profiles": [
                {
                    "user_id": p.user_id,
                    "name": p.name,
                    "enabled": p.enabled,
                    "vault_path": p.vault_path,
                    "voice_enrolled": bool(p.voice_ref),
                    "allow_shared_mic": bool(p.allow_shared_mic),
                    "calendar_entity": p.calendar_entity,
                    "todo_entity": p.todo_entity,
                }
                for p in profiles
            ]
        })

    @app.post("/profiles/vault/check")
    def check_vault_path(req: VaultPathRequest, request: Request) -> JSONResponse:
        """Read/write status for a candidate vault directory. Operator-only."""
        _require_household()
        _require_operator(request)
        from .vault_binding import vault_status

        return JSONResponse(vault_status(
            req.path,
            other_vaults=_other_vaults(),
            shared_root=_shared_notes_root(),
        ))

    @app.put("/profiles/{user_id}/vault")
    def bind_vault(user_id: str, req: VaultPathRequest, request: Request) -> JSONResponse:
        """Bind (or unbind) a profile's vault. Operator-only.

        Rebinding bumps the profile revision, which signs out that person's
        sessions — their next request re-resolves the new private vault.
        """
        _require_household()
        _require_operator(request)
        profile = get_profile(user_id)
        if profile is None:
            raise HTTPException(status_code=404, detail="Profile not found")
        raw = (req.path or "").strip()
        if not raw:
            update_profile(user_id, vault_path=None)
            logger.info("Vault unbound for profile %s", user_id)
            return JSONResponse({"ok": True, "vault": None})
        from .vault_binding import validate_vault_path

        try:
            resolved = validate_vault_path(
                raw,
                other_vaults=_other_vaults(exclude_user_id=user_id),
                shared_root=_shared_notes_root(),
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        update_profile(user_id, vault_path=str(resolved))
        logger.info("Vault bound for profile %s: %s", user_id, resolved)
        return JSONResponse({"ok": True, "vault": str(resolved)})

    @app.put("/profiles/{user_id}/entity-overrides")
    def set_entity_overrides(
        user_id: str, req: EntityOverridesRequest, request: Request
    ) -> JSONResponse:
        """Set (or clear) a profile's calendar/todo entity overrides. Operator-only.

        Household routing only — it never signs the person out. An empty or
        null value clears the override, so the person falls back to the
        shared household calendar/todo entities. Values must be HA entity
        ids in the matching domain (``calendar.*`` / ``todo.*``).
        """
        _require_household()
        _require_operator(request)
        profile = get_profile(user_id)
        if profile is None:
            raise HTTPException(status_code=404, detail="Profile not found")
        # exclude_unset keeps omitted fields untouched; null/empty clears.
        supplied = req.dict(exclude_unset=True)
        kwargs = {f: supplied[f] for f in ("calendar_entity", "todo_entity") if f in supplied}
        try:
            updated = update_profile(user_id, **kwargs)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        logger.info("Entity overrides updated for profile %s", user_id)
        return JSONResponse({
            "ok": True,
            "calendar_entity": updated.calendar_entity,
            "todo_entity": updated.todo_entity,
        })

    @app.put("/profiles/{user_id}/pin")
    def change_user_pin(user_id: str, req: ChangePinRequest, request: Request) -> JSONResponse:
        """Change profile PIN. The person themself or the operator may do this."""
        _require_household()
        _require_own_profile(request, user_id)
        # Verify current PIN.
        if not verify_pin(user_id, req.current_pin):
            raise HTTPException(status_code=401, detail="Current PIN is incorrect")

        # Update to new PIN; the revision bump invalidates outstanding sessions.
        try:
            update_profile(user_id, pin=req.new_pin)
            revoke_all_user_sessions(user_id)
            # An in-progress Voice ID enrolment never survives a PIN change.
            purge_drafts_for_user(user_id)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        logger.info("PIN changed for user %s", user_id)
        return JSONResponse({"ok": True})

    @app.put("/profiles/{user_id}/shared-mic-consent")
    def set_shared_mic_consent(
        user_id: str, req: SharedMicConsentRequest, request: Request
    ) -> JSONResponse:
        """Allow or revoke shared-microphone Voice ID use for one profile.

        The person themself (valid PIN session) or the operator. Revoking
        excludes them from recognition on the very next turn — the matching
        registry re-reads the profile store — and never signs anybody out.
        """
        _require_household()
        _require_own_profile(request, user_id)
        profile = get_profile(user_id)
        if profile is None:
            raise HTTPException(status_code=404, detail="Profile not found")
        update_profile(user_id, allow_shared_mic=req.enabled)
        logger.info(
            "Shared-mic Voice ID consent %s for profile %s",
            "granted" if req.enabled else "revoked",
            user_id,
        )
        return JSONResponse({"ok": True, "allow_shared_mic": bool(req.enabled)})

    @app.delete("/profiles/{user_id}")
    def delete_user_profile(user_id: str, request: Request) -> JSONResponse:
        """Delete profile. Operator-only. Does not delete vault or voice files."""
        _require_household()
        _require_operator(request)
        profile = get_profile(user_id)
        if profile is None:
            raise HTTPException(status_code=404, detail="Profile not found")
        delete_profile(user_id)
        revoke_all_user_sessions(user_id)
        purge_drafts_for_user(user_id)
        logger.info("Profile deleted: %s", profile.name)
        return JSONResponse({"ok": True})

    @app.post("/auth/profile")
    def authenticate_profile(req: SwitchProfileRequest, request: Request) -> JSONResponse:
        """Authenticate with profile PIN. Sets profile cookie.

        Throttled per (user_id, client host) with escalating cooldowns; the
        cookie's ``Secure`` flag matches how the dashboard is served (a
        plain-HTTP install would otherwise drop it and login silently fail).
        """
        _require_household()

        # Brute-force throttle before anything touches the PIN store.
        key = _pin_key(request, req.user_id)
        locked = _pin_locked_seconds(key)
        if locked > 0:
            raise HTTPException(
                status_code=429,
                detail="Too many failed attempts. Try again later.",
                headers={"Retry-After": str(int(math.ceil(locked)))},
            )

        # Verify PIN.
        if not verify_pin(req.user_id, req.pin):
            _pin_record_failure(key)
            raise HTTPException(status_code=401, detail="Invalid user_id or PIN")

        # Check profile exists and is enabled.
        profile = get_profile(req.user_id)
        if profile is None:
            _pin_record_failure(key)
            raise HTTPException(status_code=401, detail="Invalid user_id or PIN")
        if not profile.enabled:
            raise HTTPException(status_code=403, detail="Profile is disabled")
        _pin_clear(key)

        # Rotating the profile: whatever signed in before this request (a
        # different person on a shared browser) is signed out and their
        # Learn reservation ends, so neither survives into the next session.
        previous_sid = request.cookies.get(PROFILE_COOKIE, "")
        if previous_sid:
            previous = verify_session(previous_sid)
            revoke_session(previous_sid)
            if previous is not None and previous.user_id != req.user_id:
                _end_learning_for(previous.user_id)
                purge_drafts_for_session(previous_sid)

        # Create session pinned to the profile's current revision.
        session_id = create_session(req.user_id, profile_revision=profile.session_revision)

        # Set the cookie on the response actually returned. FastAPI only
        # merges headers set on the injected ``response`` parameter when the
        # endpoint returns plain data; returning a JSONResponse of our own
        # would silently drop it (the original login bug).
        body = JSONResponse({
            "ok": True,
            "user_id": profile.user_id,
            "name": profile.name,
        })
        body.set_cookie(
            PROFILE_COOKIE,
            session_id,
            httponly=True,
            samesite="lax",
            secure=_cookie_secure(request),
            max_age=8 * 60 * 60,  # Match absolute timeout.
            path="/",
        )

        logger.info("Profile authenticated: %s", profile.name)
        return body

    @app.get("/me")
    def get_current_profile(request: Request) -> JSONResponse:
        """Current profile session probe.

        Always 200: the dashboard polls this to decide whether to show the
        profile UI, and a 401 here would trip the global sign-in redirect.
        ``profile`` is null when nobody is signed in with a PIN.
        """
        from .household import household_enabled

        session = verify_session(request.cookies.get(PROFILE_COOKIE, ""))
        profile = None
        if session is not None:
            p = get_profile(session.user_id)
            if p is not None and p.enabled:
                profile = {
                    "user_id": p.user_id,
                    "name": p.name,
                    "voice_enrolled": bool(p.voice_ref),
                    # Shared-mic Voice ID consent (Phase 5): the profile menu
                    # shows and toggles this; recognition matches only when it
                    # is on and the person is enrolled.
                    "allow_shared_mic": bool(p.allow_shared_mic),
                }
        # Whether this browser also holds the installation-password session
        # (drives the operator-only vault management UI).
        from .auth import SESSION_COOKIE

        sid = request.cookies.get(SESSION_COOKIE, "")
        operator = bool(context.dashboard_password_hash and sid and sid in context.sessions)
        return JSONResponse({
            "household": household_enabled(context.config_path),
            "profile": profile,
            "operator": operator,
        })

    @app.post("/auth/lock")
    def lock_profile(request: Request) -> JSONResponse:
        """Lock current profile. Revokes session and clears cookie.

        Locking also ends that person's active Learn reservation (the
        server-side hook installed by the chat routes) and drops any
        in-progress Voice ID draft, so nothing keeps running — or keeps
        writing — under a locked profile.
        """
        session_id = request.cookies.get(PROFILE_COOKIE, "")
        locked_user = None
        if session_id:
            session = verify_session(session_id)
            locked_user = session.user_id if session is not None else None
            revoke_session(session_id)
            # Locking the profile also drops any in-progress Voice ID draft.
            purge_drafts_for_session(session_id)

        _end_learning_for(locked_user)

        # Same as login: the deletion must ride on the response actually
        # returned, or the browser keeps the (now dead) cookie forever.
        body = JSONResponse({"ok": True})
        body.delete_cookie(
            PROFILE_COOKIE, path="/", httponly=True, samesite="lax",
            secure=_cookie_secure(request),
        )
        logger.info("Profile locked")
        return body
