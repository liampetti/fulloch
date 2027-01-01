"""Per-turn satellite identity — deliberately dependency-free (no imports
beyond the stdlib) so a tool module can import this cheaply instead of
pulling in `core.agent_loop`/`core.assistant` (both heavy: `core.slm` alone
imports `torch` at module level). Tool modules otherwise only import leaf
`core` utilities (`core.datetime_utils`, `core.url_utils`) — this module is
meant to join that list, not break the pattern.

Turn context and the live assistant registry live here:
  - `current_satellite_id`: a contextvar `AgentLoop.run()` sets for the
    duration of a turn, so a tool can ask "which satellite is this call for?"
    (`tools/home_assistant.py`'s per-satellite HA area default, #14 6b, is
     the only consumer today).
  - `current_satellite_ha_area`: the effective HA room for this turn, supplied
    by a voice satellite or a typed browser request. None means no explicit
    turn context; an empty string explicitly clears any session default.
  - `get_current_assistant()` / `set_current_assistant()`: a registry for
    the single live `Assistant` instance. Set once by
    `server/lifecycle.py`'s `AppContext.set_assistant` when the real
    assistant attaches (setup mode has none yet; a bare test-constructed
    `Assistant` never calls this, so it can't leak between tests). Lets a
    tool resolve a satellite id into its `SatelliteSession` (e.g. `.ha_area`)
    without a live handle threaded through the whole tool-dispatch call chain.
"""

import contextvars
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

current_conversation_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "current_conversation_id", default=None
)


@dataclass(frozen=True)
class UserIdentity:
    """Immutable per-turn identity of the person a turn belongs to.

    Resolved server-side only — never from prompts, tool arguments or client
    headers. ``source`` records how the identity was established:
    ``"pin"`` (dashboard profile session) or ``"voice"`` (confident
    shared-microphone match); unidentified context binds no identity at all
    and uses the general household stores. ``vault_path`` is
    the resolved private notes root for this person in household mode;
    ``profile_revision`` lets delayed writes detect a stale match.
    ``calendar_entity`` / ``todo_entity`` carry the person's optional Home
    Assistant entity overrides (validated ``calendar.*`` / ``todo.*`` ids);
    tools fall back to the shared entities when these are None.
    """

    user_id: str
    source: str  # "pin" | "voice"
    profile_revision: int = 0
    vault_path: Optional[Path] = None
    calendar_entity: Optional[str] = None
    todo_entity: Optional[str] = None


current_user_identity: "contextvars.ContextVar[Optional[UserIdentity]]" = contextvars.ContextVar(
    "current_user_identity", default=None
)
current_satellite_id: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar(
    "current_satellite_id", default=None
)
current_satellite_ha_area: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar(
    "current_satellite_ha_area", default=None
)
current_response_language: "contextvars.ContextVar[str]" = contextvars.ContextVar(
    "current_response_language", default="en"
)
current_response_intents_dir: "contextvars.ContextVar[str]" = contextvars.ContextVar(
    "current_response_intents_dir", default="./data/intents"
)
# True only while a medical/health turn's web-search summariser runs: the
# summariser then uses thinking mode and a larger token budget, because the
# untrusted snippets of a health question must be weighed against clinical
# source authority (seen live: a phobia-list site's invented diagnosis was
# summarised into established fact).
current_medical_lookup: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "current_medical_lookup", default=False
)
# Scoped to a verified timer-start dispatch, never to the shared assistant.
current_timer_response_language: "contextvars.ContextVar[str]" = contextvars.ContextVar(
    "current_timer_response_language", default="en"
)
current_timer_response_intents_dir: "contextvars.ContextVar[str]" = contextvars.ContextVar(
    "current_timer_response_intents_dir", default="./data/intents"
)

_current_assistant: Optional[Any] = None


def get_current_assistant() -> Optional[Any]:
    """The live, running `Assistant`, or `None` (setup mode, or no assistant
    has ever been registered — e.g. most unit tests)."""
    return _current_assistant


def set_current_assistant(assistant: Optional[Any]) -> None:
    global _current_assistant
    _current_assistant = assistant
