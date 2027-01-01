"""Research guidance and the self-learning store, scoped by the bound profile.

Playbooks are distilled from completed work and (unless ``learning.write_approval``
is on) saved without a click: quality gates replace the approval card. Every
lifecycle field defaults, so rows saved before the learning loop keep loading
unchanged, and the curator archives long-unused rows instead of deleting them.
"""

import logging
import re
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import insight_data
from .satellite_context import current_user_identity

logger = logging.getLogger(__name__)

# Lifecycle constants (self-learning review R8/R9): usage is recorded on every
# injection; a playbook untouched for a month is archived — never deleted —
# and the active set stays small enough that matching stays meaningful.
ARCHIVE_AFTER_DAYS = 30
ACTIVE_CAP = 25
ARCHIVE_LIMIT = 500

# Match thresholds (R11). A literal phrase always scores 1.0; token overlap
# must cover most of the trigger, so "waterski trips" never wakes "ski trips"
# while "how do I fix my boiler" wakes "fix my boiler".
MATCH_THRESHOLD = 0.6
PATCH_THRESHOLD = 0.75

_STOPWORDS = frozenset(
    """a an the and or then than that this these those is are was were be been being
    do does did doing i me my we our you your he she it they them his her its
    of to in on at by from with without for about into over after before how what
    which who whom when where why can could should would will shall may might must
    get gets make makes done not no yes""".split()
)

# A stored playbook is research guidance, never an action script: reject
# anything smelling of credentials or Home-Assistant actuation before it can
# reach a prompt (R7). Checked on every write path; legacy rows still load.
_DANGEROUS_PATTERNS = (
    re.compile(r"(?i)\b(api[\s_-]?key|secret|password|passwd|credential|bearer|private[\s_-]?key|token)\b"),
    re.compile(r"-----BEGIN"),
    re.compile(r"(?i)\b(authorization|authentication)\s*:"),
    re.compile(r"://[^/\s]*:[^/\s]*@"),
    re.compile(r"(?i)\b(service_call|call_service|perform_action|hass\.[a-z_])"),
    re.compile(r"(?i)\b(light|switch|media_player|fan|climate|cover|lock|vacuum|automation|script|input_\w+)\.[a-z0-9_]+"),
)


def check_playbook(entry) -> None:
    """Raise ValueError when a playbook would smuggle secrets or actions."""
    text = " ".join([entry.trigger, entry.steps, entry.completion, *entry.variants])
    for pattern in _DANGEROUS_PATTERNS:
        if pattern.search(text):
            raise ValueError("A playbook cannot contain credentials or device-control instructions.")


class Playbook(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    trigger: str = Field(min_length=3, max_length=80)
    steps: str = Field(min_length=5, max_length=900)
    completion: str = Field(min_length=3, max_length=250)
    # Self-learning lifecycle. Defaults keep every pre-learning row valid.
    variants: list[str] = Field(default_factory=list)
    corrections: list[str] = Field(default_factory=list)
    source: str = Field(default="", max_length=64)
    created_at: float = 0.0
    last_used: float = 0.0
    use_count: int = 0
    archived_at: float | None = None

    @model_validator(mode="after")
    def _normalise_lists(self):
        variants, seen = [], set()
        for value in self.variants:
            text = value.strip()
            key = text.casefold()
            if 2 <= len(text) <= 80 and key not in seen:
                seen.add(key)
                variants.append(text)
        self.variants = variants[:3]
        corrections, seen = [], set()
        for value in self.corrections:
            text = value.strip()[:200]
            key = text.casefold()
            if text and key not in seen:
                seen.add(key)
                corrections.append(text)
        self.corrections = corrections[-3:]
        return self


STYLES = {
    "short": "Keep the reply brief and put the answer first.",
    "detail": "Explain the answer in detail, including important assumptions.",
    "quiet_sources": "Avoid reading out a source list; keep any required attribution concise.",
}


class Correction(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    trigger: str = Field(min_length=2, max_length=80)
    kind: Literal["entity", "short", "detail", "quiet_sources"]
    target: str = Field(default="", max_length=120)
    room: str = Field(default="", max_length=80)
    channel: Literal["all", "voice", "text"] = "all"


def _valid_alias(trigger, target, channel):
    return (channel == "all" and "." not in trigger and trigger.strip() != "*"
            and re.fullmatch(r"(light|sensor|fan|switch|media_player)\.[a-z0-9_]+", target))


def save_correction(entry, identifier=""):
    if entry.kind == "entity":
        from tools import ha_client

        if (not _valid_alias(entry.trigger, entry.target, entry.channel)
                or not any(e["entity_id"] == entry.target and not e["denied"] for e in ha_client.list_entities())):
            raise ValueError("Use an allowed light, sensor, fan, switch or media player and both channels.")
    elif entry.target:
        raise ValueError("Only device corrections take an entity ID.")
    return save("corrections", entry, identifier)


def _preferences(collection, schema):
    """An unreadable optional preference must not take down ordinary turns."""
    try:
        entries = insight_data.records(collection)
        return [schema.model_validate({k: v for k, v in row.items() if k != "id"}).model_dump()
                for row in entries]
    except (OSError, ValueError):
        logging.getLogger(__name__).warning("Could not load %s preferences", collection)
        return []


def corrections():
    from .satellite_context import current_satellite_ha_area

    if not available():
        return []
    room = (current_satellite_ha_area.get() or "").casefold()
    return sorted((r for r in _preferences("corrections", Correction)
                   if not r["room"] or r["room"].casefold() == room),
                  key=lambda r: (bool(r["room"]), r["trigger"].casefold() != "always",
                                 len(r["trigger"]), r["channel"] != "all"), reverse=True)


def entity(name, domains):
    for row in corrections():
        if row["kind"] != "entity" or row["trigger"].casefold() != name.strip().casefold():
            continue
        target = row["target"]
        if not _valid_alias(name, target, row["channel"]):
            continue
        if domains and target.split(".")[0] not in domains:
            continue
        # Preserve the exact target for the HA service deny-list backstop.
        return target


def style(prompt, channel):
    for row in corrections():
        if row["kind"] in STYLES and row["channel"] in ("all", channel) and (
            row["trigger"].casefold() == "always" or re.search(r"(?<!\w)" + re.escape(row["trigger"]) + r"(?!\w)", prompt, re.I)
        ):
            return "\nResponse preference: " + STYLES[row["kind"]]
    return ""


def available():
    from server.household import household_enabled

    return not household_enabled() or current_user_identity.get() is not None


_LIFECYCLE_KEYS = ("source", "created_at", "last_used", "use_count", "corrections", "archived_at")


def save(collection, entry, identifier=""):
    if not available():
        raise ValueError("Unlock a profile to save preferences.")
    if isinstance(entry, Playbook):
        check_playbook(entry)
    value = entry.model_dump()
    if isinstance(entry, Playbook) and not identifier and not value["created_at"]:
        value["created_at"] = time.time()
    with insight_data.lock:
        if any(other["trigger"].casefold() == entry.trigger.casefold() and other["id"] != identifier
               and other.get("room", "").casefold() == getattr(entry, "room", "").casefold()
               and other.get("channel") == getattr(entry, "channel", None)
               for other in insight_data.records(collection)):
            raise ValueError("Edit the existing entry for that phrase.")
        if identifier and isinstance(entry, Playbook):
            # A dashboard edit carries only the editable fields; keep the
            # lifecycle provenance the store already holds for this row.
            existing = next((row for row in insight_data.records(collection) if row["id"] == identifier), None)
            if existing:
                for key in _LIFECYCLE_KEYS:
                    if key in existing and not value.get(key):
                        value[key] = existing[key]
        return insight_data.put(collection, value, identifier)


def _tokens(text):
    return {token for token in re.findall(r"[a-z0-9]+", text.casefold()) if token not in _STOPWORDS}


def _match_score(phrases, question, q_tokens=None):
    """1.0 for a literal phrase hit, else best per-phrase token coverage."""
    for phrase in phrases:
        if re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", question, re.I):
            return 1.0
    if q_tokens is None:
        q_tokens = _tokens(question)
    best = 0.0
    for phrase in phrases:
        tokens = _tokens(phrase)
        if tokens and q_tokens:
            best = max(best, len(tokens & q_tokens) / len(tokens))
    return best


def _similarity(left, right):
    """Token containment between two stored phrases (patch-before-create)."""
    a, b = _tokens(left), _tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def _bump_usage(ids):
    if not ids:
        return
    now = time.time()
    try:
        with insight_data.lock:
            for row in insight_data.records("playbooks"):
                if row["id"] in ids:
                    row["last_used"] = now
                    row["use_count"] = int(row.get("use_count") or 0) + 1
                    insight_data.put("playbooks", row, row["id"])
    except Exception:
        logger.debug("Could not record playbook usage", exc_info=True)


def _load_playbooks(rows):
    out = []
    for row in rows:
        try:
            pb = Playbook.model_validate({k: v for k, v in row.items() if k != "id"})
        except Exception:
            continue
        out.append((pb, row))
    return out


def matching(question):
    """Active playbooks this question wakes, best first (top 2), usage bumped.

    Literal phrase hits win; otherwise stopword-free token overlap must cover
    most of the trigger. Archived rows never match, and every injection
    records itself (R8) so the curator can age playbooks out on usage.
    """
    if not available():
        return []
    try:
        rows = insight_data.records("playbooks")
    except (OSError, ValueError):
        logger.warning("Could not load playbooks")
        return []
    q_tokens = _tokens(question)
    scored = []
    for pb, row in _load_playbooks(rows):
        if pb.archived_at is not None:
            continue
        score = _match_score([pb.trigger, *pb.variants], question, q_tokens)
        if score >= MATCH_THRESHOLD:
            scored.append((score, len(pb.trigger), pb, row))
    scored.sort(key=lambda item: (-item[0], -item[1]))
    top = scored[:2]
    _bump_usage([item[3]["id"] for item in top])
    return [
        {"trigger": pb.trigger, "steps": pb.steps, "completion": pb.completion,
         "corrections": list(pb.corrections)}
        for _, _, pb, _ in top
    ]


def save_auto(entry):
    """Store a distilled playbook without a click (R3/R5).

    Patch-before-create: an exact trigger refreshes the entry in place, a
    near-duplicate (token containment >= PATCH_THRESHOLD) is updated rather
    than crowding matching's top slots, anything else is created with full
    provenance. Returns ("patched" | "created", row).
    """
    if not available():
        raise ValueError("Unlock a profile to save preferences.")
    check_playbook(entry)
    value = entry.model_dump()
    now = time.time()
    new_text = " ".join([entry.trigger, *entry.variants])
    with insight_data.lock:
        best, best_score = None, 0.0
        for pb, row in _load_playbooks(insight_data.records("playbooks")):
            if pb.archived_at is not None:
                continue
            score = 1.0 if pb.trigger.casefold() == entry.trigger.casefold() \
                else _similarity(" ".join([pb.trigger, *pb.variants]), new_text)
            if score > best_score:
                best, best_score = row, score
        if best is not None and best_score >= PATCH_THRESHOLD:
            best.update({
                "steps": entry.steps, "completion": entry.completion,
                "variants": entry.variants, "source": entry.source,
            })
            insight_data.put("playbooks", best, best["id"])
            return "patched", best
        value["created_at"] = value["last_used"] = now
        return "created", insight_data.put("playbooks", value)


def playbook_rows():
    """Active playbooks, most recently used first (voice listing, audits)."""
    if not available():
        return []
    try:
        rows = _load_playbooks(insight_data.records("playbooks"))
    except (OSError, ValueError):
        return []
    pairs = [(pb, row) for pb, row in rows if pb.archived_at is None]
    pairs.sort(key=lambda item: -(item[0].last_used or item[0].created_at))
    return pairs


def playbook_list():
    return [pb.trigger for pb, _ in playbook_rows()]


def forget_playbook(query):
    """User-initiated forget (R6): remove the best match, return its trigger."""
    best, best_score = None, 0.0
    q_tokens = _tokens(query)
    for pb, row in playbook_rows():
        score = _match_score([pb.trigger, *pb.variants], query, q_tokens)
        if score > best_score:
            best, best_score = row, score
    if best is None or best_score < MATCH_THRESHOLD:
        return None
    insight_data.put("playbooks", None, best["id"])
    return str(best.get("trigger") or "")


def append_correction(trigger, text):
    """Record a user correction on the playbook it was learned from (R10).

    Bounded: newest three win, each capped at 200 characters, exact
    duplicates ignored. Returns True when a playbook was patched.
    """
    content = text.strip()[:200]
    if not available() or not content:
        return False
    with insight_data.lock:
        for pb, row in _load_playbooks(insight_data.records("playbooks")):
            if pb.archived_at is None and pb.trigger.casefold() == trigger.casefold():
                if any(c.casefold() == content.casefold() for c in pb.corrections):
                    return False  # Already recorded where it was learned.
                corrections = pb.corrections + [content]
                row["corrections"] = corrections[-3:]
                insight_data.put("playbooks", row, row["id"])
                return True
    return False
