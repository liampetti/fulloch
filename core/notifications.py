"""Notification card store — Fulloch's persistent "insights" inbox.

Cards are suggestions, not actions: creating one is free, but every
world-changing action attached to a card still needs the user's explicit
confirm (Phase 2 routes / Phase 4 spoken path). The store owns validation,
dedup, trimming and persistence; producers (Deep Think completions, the
proactive engine, the dashboard test injector) only hand it bounded fields.

File format (mirrors the research-task ledger): versioned JSON, atomic
writes (temp file + ``os.replace``), trimmed to ``max_cards`` /
``retain_days`` from the ``proactive`` config block.
"""

import hashlib
import json
import logging
import os
import re
import threading
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

from utils import local_time

logger = logging.getLogger("fulloch.notifications")

DEFAULT_PATH = Path("data/notifications.json")
DEFAULT_MAX_CARDS = 40
DEFAULT_RETAIN_DAYS = 14
DEDUPE_WINDOW_S = 24 * 3600  # same fingerprint inside this window = one card

KINDS = (
    "insight", "automation_suggestion", "report", "event", "fact_suggestion",
    "fact_review", "guidance_proposal", "learned",
)
STATUSES = ("new", "seen", "dismissed", "done", "expired")
# The action allow-list. Nothing outside this set can ever reach a card.
ALLOWED_ACTIONS = frozenset({
    "read_aloud", "open_report", "run_deep_think",
    "add_calendar_event", "add_todo", "create_automation", "remember_fact",
    "save_playbook", "save_correction", "dismiss",
})
WRITES = frozenset({
    "create_automation", "add_calendar_event", "add_todo", "remember_fact",
    "save_playbook", "save_correction",
})


def has_write(card):
    return any(a["type"] in WRITES for a in card["actions"])


# Same rule the dashboard JS enforces (artifact-cards.js validReportUrl):
# only Deep Think reports under fulloch-reports/ may be linked.
REPORT_URL_RE = re.compile(
    r"^/reports/fulloch-reports/"
    r"(?:[0-9]{8}T[0-9]{12}Z-[a-z0-9-]{1,64}-[0-9a-f]{8}(?:-partial)?"
    r"|[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9a-f]{8})$"
)

MAX_TITLE_CHARS = 160
MAX_BODY_CHARS = 800
MAX_EVIDENCE = 6
MAX_ACTIONS = 6
MAX_AUTOMATION_YAML_CHARS = 4000
MAX_CHART_POINTS = 40
# Chart artifact types a card may embed; the dashboard already renders these
# (artifact-cards.js), produced by Home Assistant history reads.
CHART_TYPES = frozenset({"temperature_history", "light_history"})


def _now() -> datetime:
    return local_time.now()


def _proactive_config() -> dict:
    try:
        from tools._config import config

        cfg = config.get("proactive")
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def _int_setting(name: str, default: int, low: int, high: int) -> int:
    raw = _proactive_config().get(name, default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = default
    return max(low, min(value, high))


def fingerprint_of(*parts: str) -> str:
    joined = "\x1f".join(str(p) for p in parts if p)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:16]


def _clean_str(value, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())[:limit]


def _finite(value):
    """A finite number, or None for anything else (bools are not numbers)."""
    import math

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def validate_chart(data) -> dict | None:
    """Normalise one bounded Home Assistant chart artifact for a card.

    A card may carry a single timeline the investigation already retrieved
    (temperature or light history). Unrecognised, oversized or malformed
    charts are dropped — the card still stands without one.
    """
    if not isinstance(data, dict) or data.get("type") not in CHART_TYPES:
        return None
    title = _clean_str(data.get("title"), 120)
    points = data.get("points")
    if not title or not isinstance(points, list) or not 1 <= len(points) <= MAX_CHART_POINTS:
        return None
    if data["type"] == "temperature_history":
        current, low, high = _finite(data.get("current")), _finite(data.get("min")), _finite(data.get("max"))
        if current is None or low is None or high is None:
            return None
        cleaned = [p for p in points
                   if isinstance(p, dict) and isinstance(p.get("time"), str)
                   and _finite(p.get("value")) is not None]
        if not cleaned:
            return None
        return {
            "type": "temperature_history",
            "title": title,
            "unit": _clean_str(data.get("unit"), 8),
            "current": current,
            "min": low,
            "max": high,
            "target": _finite(data.get("target")),
            "points": [{"time": p["time"][:40], "value": _finite(p["value"])} for p in cleaned],
        }
    cleaned = [p for p in points
               if isinstance(p, dict) and isinstance(p.get("time"), str)
               and isinstance(p.get("on"), bool)]
    if not cleaned:
        return None
    return {
        "type": "light_history",
        "title": title,
        "state": _clean_str(data.get("state"), 20) or "unknown",
        "brightness": _finite(data.get("brightness")),
        "points": [{"time": p["time"][:40], "on": p["on"],
                    "brightness": _finite(p.get("brightness"))} for p in cleaned],
    }


def _validate_action(action) -> dict | None:
    """Return a normalised action dict, or None when malformed.

    Strict on purpose: one bad action rejects the whole card rather than
    shipping a partially-trusted payload.
    """
    if not isinstance(action, dict):
        return None
    kind = action.get("type")
    if not isinstance(kind, str) or kind not in ALLOWED_ACTIONS:
        return None
    out: dict = {"type": kind}
    if kind == "read_aloud":
        text = _clean_str(action.get("text"), MAX_BODY_CHARS)
        if text:
            out["text"] = text
    elif kind == "remember_fact":
        from .fact_suggestions import valid_text

        if not valid_text(action.get("fact")):
            return None
        out["fact"] = action["fact"].strip()
        until = action.get("until")
        if until is not None:
            try:
                out["until"] = datetime.strptime(until, "%Y-%m-%d").date().isoformat()
            except (TypeError, ValueError):
                return None
    elif kind in ("save_playbook", "save_correction"):
        from pydantic import ValidationError

        from .personal_guidance import Correction, Playbook

        # The guidance schemas own the field limits; a card carries exactly
        # the normalised payload that approval will save verbatim.
        schema = Playbook if kind == "save_playbook" else Correction
        try:
            payload = schema.model_validate(
                {key: value for key, value in action.items() if key != "type"}
            ).model_dump()
        except ValidationError:
            return None
        out.update(payload)
    elif kind == "run_deep_think":
        task = _clean_str(action.get("task"), 300)
        if task:
            out["task"] = task
    elif kind == "add_calendar_event":
        summary = _clean_str(action.get("summary"), 120)
        date = _clean_str(action.get("date"), 10)
        if not summary or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            return None
        try:
            datetime.fromisoformat(date)
        except ValueError:
            return None
        out["summary"] = summary
        out["date"] = date
        for key in ("time", "end_time"):
            value = _clean_str(action.get(key), 5)
            if value:
                if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
                    return None
                out[key] = value
    elif kind == "add_todo":
        item = _clean_str(action.get("item"), 200)
        if not item:
            return None
        out["item"] = item
    elif kind == "create_automation":
        yaml_text = action.get("automation_yaml")
        if not isinstance(yaml_text, str) or not yaml_text.strip():
            return None
        if len(yaml_text) > MAX_AUTOMATION_YAML_CHARS:
            return None
        out["automation_yaml"] = yaml_text
    # open_report / dismiss carry no payload (the report URL lives on the card).
    return out


def validate_card(data: dict) -> dict | None:
    """Validate + normalise one producer-supplied card dict, or None.

    Caller-supplied id/status/created are ignored — the store owns those.
    """
    if not isinstance(data, dict):
        return None
    kind = data.get("kind")
    if kind not in KINDS:
        return None
    title = _clean_str(data.get("title"), MAX_TITLE_CHARS)
    body = _clean_str(data.get("body"), MAX_BODY_CHARS)
    if not title:
        return None
    if kind != "report" and not body:
        return None  # a card with nothing to read is noise

    evidence = []
    raw_evidence = data.get("evidence") or []
    if isinstance(raw_evidence, list):
        for item in raw_evidence[:MAX_EVIDENCE]:
            if not isinstance(item, dict):
                continue
            source = _clean_str(item.get("source"), 64)
            ref = _clean_str(item.get("ref"), 200)
            if not source and not ref:
                continue
            evidence.append({
                "source": source,
                "ref": ref,
                "detail": _clean_str(item.get("detail"), 300),
            })

    raw_actions = data.get("actions")
    actions: list[dict] = []
    if isinstance(raw_actions, list):
        for item in raw_actions[:MAX_ACTIONS]:
            validated = _validate_action(item)
            if validated is None:
                return None  # reject the whole card on one bad action
            actions.append(validated)

    fact_actions = [a for a in actions if a["type"] == "remember_fact"]
    save_actions = [a for a in actions if a["type"] in {"save_playbook", "save_correction"}]
    if kind == "fact_suggestion":
        if len(fact_actions) != 1 or any(a["type"] not in {"remember_fact", "dismiss", "read_aloud"} for a in actions):
            return None
    elif kind == "guidance_proposal":
        # One proposal per card: a playbook or a correction, never both, and
        # nothing that changes the world besides the single save action.
        if len(save_actions) != 1 or any(
            a["type"] not in {"save_playbook", "save_correction", "dismiss", "read_aloud"} for a in actions
        ):
            return None
    elif fact_actions or save_actions:
        return None

    report_url = data.get("report_url")
    if report_url is not None:
        if not isinstance(report_url, str) or not REPORT_URL_RE.fullmatch(report_url):
            return None
        report_url = report_url
    else:
        report_url = None

    fingerprint = data.get("fingerprint")
    if fingerprint is not None:
        fingerprint = _clean_str(fingerprint, 128) or None

    expires = data.get("expires")
    if expires is not None:
        expires = _clean_str(expires, 10)
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", expires):
            return None

    # An open_report action is meaningless without a valid report URL, and a
    # report card should offer one; enforce both directions here.
    if any(a["type"] == "open_report" for a in actions) and not report_url:
        return None

    return {
        "kind": kind,
        "title": title,
        "body": body,
        "evidence": evidence,
        "actions": actions,
        "report_url": report_url,
        "fingerprint": fingerprint,
        "expires": expires,
        "artifact": validate_chart(data.get("artifact")),
    }


class NotificationStore:
    """Thread-safe, persisted inbox of notification cards."""

    def __init__(self, path: Path | str = DEFAULT_PATH):
        self._path = Path(path)
        self._lock = threading.RLock()
        self._listener: Optional[Callable[[dict], None]] = None
        self._integration_listener: Optional[Callable[[dict], None]] = None
        self._cards: list[dict] = []
        self._load()

    # -- persistence ---------------------------------------------------------

    def _load(self) -> None:
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            self._cards = []
            return
        cards = payload.get("cards") if isinstance(payload, dict) else None
        if not isinstance(cards, list):
            self._cards = []
            return
        restored = []
        for item in cards:
            card = self._rehydrate(item)
            if card is not None:
                restored.append(card)
        self._cards = restored

    def _rehydrate(self, item) -> dict | None:
        """Re-validate a stored card; one corrupt entry never poisons the rest."""
        if not isinstance(item, dict) or item.get("status") not in STATUSES:
            return None
        normalised = validate_card(item)
        if normalised is None:
            return None
        card_id = _clean_str(item.get("id"), 32)
        if not card_id:
            return None
        if result := _clean_str(item.get("write_result"), MAX_BODY_CHARS):
            normalised["write_result"] = result
        return {
            **normalised,
            "id": card_id,
            "created": _clean_str(item.get("created"), 40),
            "status": item["status"],
        }

    def _persist(self, *, required=False) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._path.with_name(f".{self._path.name}.{os.getpid()}.tmp")
            temporary.write_text(
                json.dumps({"version": 1, "cards": self._cards}, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(temporary, self._path)
        except OSError:
            logger.exception("Could not persist notifications store")
            if required:
                raise

    def claim_write(self, notification_id, action):
        """Consume before external I/O, including when interrupted after dispatch."""
        with self._lock:
            self._expire_stale()
            for card in self._cards:
                if (card["id"] == notification_id and card["status"] in {"new", "seen"}
                        and action["type"] in WRITES and action in card["actions"]):
                    old = card["status"]
                    card["status"] = "done"
                    card["write_result"] = "Approval received. If no result appears, check Home Assistant before retrying."
                    try:
                        self._persist(required=True)
                    except OSError:
                        card["status"] = old
                        card.pop("write_result")
                        raise
                    self._notify(card)
                    return
            raise RuntimeError("That proposal is no longer pending.")

    def record_write_result(self, notification_id, result):
        """Keep the outcome visible even if the browser missed the response."""
        with self._lock:
            for card in self._cards:
                if card["id"] == notification_id and "write_result" in card:
                    card["write_result"] = _clean_str(result, MAX_BODY_CHARS)
                    self._persist()
                    self._notify(card)
                    return

    def _trim(self) -> None:
        max_cards = _int_setting("max_cards", DEFAULT_MAX_CARDS, 5, 500)
        if len(self._cards) > max_cards:
            self._cards.sort(key=lambda c: c.get("created", ""), reverse=True)
            self._cards = self._cards[:max_cards]

    def _expire_stale(self) -> None:
        today = _now().date().isoformat()
        changed = False
        for card in self._cards:
            expires = card.get("expires")
            if card.get("status") in {"new", "seen"} and expires and expires < today:
                card["status"] = "expired"
                changed = True
        # Retention: every card leaves the inbox once it is older than
        # retain_days — unread ones included — so the insights view never
        # accumulates stale cards.
        retain_days = _int_setting("retain_days", DEFAULT_RETAIN_DAYS, 1, 365)
        cutoff = (_now() - timedelta(days=retain_days)).date().isoformat()
        kept = [c for c in self._cards if c.get("created", "")[:10] >= cutoff]
        if len(kept) != len(self._cards):
            self._cards = kept
            changed = True
        if changed:
            self._persist()

    # -- public API ----------------------------------------------------------

    def set_listener(self, listener: Optional[Callable[[dict], None]]) -> None:
        """Register the dashboard change listener (SSE broadcast)."""
        with self._lock:
            self._listener = listener

    def set_integration_listener(self, listener: Optional[Callable[[dict], None]]) -> None:
        """The integration API's mirror slot — kept separate from the
        dashboard listener so neither registration can clobber the other."""
        with self._lock:
            self._integration_listener = listener

    def _notify(self, card: dict, *, created: bool = False) -> None:
        with self._lock:
            listener = self._listener
            integration = self._integration_listener
        if listener is not None:
            try:
                listener(dict(card))
            except Exception:
                logger.debug("notification listener failed", exc_info=True)
        # HA treats every event as a new notification. Edits, reads and
        # report attachments should only refresh the dashboard.
        if integration is not None and created:
            try:
                integration(dict(card))
            except Exception:
                logger.debug("integration notification listener failed", exc_info=True)

    def create_card(
        self,
        *,
        kind: str,
        title: str,
        body: str = "",
        evidence: list | None = None,
        actions: list | None = None,
        report_url: str | None = None,
        fingerprint: str | None = None,
        expires: str | None = None,
        artifact: dict | None = None,
        reject_duplicate: bool = False,
    ) -> dict | None:
        """Validate, dedup and file one card. Returns it, or None if rejected.

        A fingerprint seen inside the dedup window returns the existing card
        untouched, or None when the caller needs a strictly new card.
        """
        candidate = validate_card({
            "kind": kind, "title": title, "body": body, "evidence": evidence,
            "actions": actions, "report_url": report_url,
            "fingerprint": fingerprint, "expires": expires,
            "artifact": artifact,
        })
        if candidate is None:
            logger.debug("Rejected malformed notification card: %r", kind)
            return None
        with self._lock:
            self._expire_stale()
            if candidate.get("fingerprint"):
                window_start = (_now() - timedelta(seconds=DEDUPE_WINDOW_S)).isoformat()
                for existing in self._cards:
                    if (existing.get("fingerprint") == candidate["fingerprint"]
                            and existing.get("created", "") >= window_start):
                        return None if reject_duplicate else dict(existing)
            card = {
                **candidate,
                "id": f"n-{uuid.uuid4().hex[:16]}",
                "created": _now().isoformat(),
                "status": "new",
            }
            self._cards.append(card)
            self._trim()
            self._persist()
            self._notify(card, created=True)
            return dict(card)

    def list_cards(self, *, include_dismissed: bool = False) -> tuple[list[dict], int]:
        """Cards newest-first plus the unread count. Expired cards are excluded."""
        with self._lock:
            self._expire_stale()
            unread = sum(1 for c in self._cards if c["status"] == "new")
            cards = [
                dict(c) for c in sorted(
                    (c for c in self._cards
                     if c["status"] != "expired"
                     and (include_dismissed or c["status"] != "dismissed")),
                    key=lambda c: c.get("created", ""), reverse=True,
                )
            ]
            return cards, unread

    def unread_count(self) -> int:
        with self._lock:
            self._expire_stale()
            return sum(1 for c in self._cards if c["status"] == "new")

    def get(self, notification_id: str) -> dict | None:
        with self._lock:
            self._expire_stale()
            for card in self._cards:
                if card["id"] == notification_id:
                    return dict(card)
            return None

    def has_fingerprint(self, fingerprint: str, *, since_iso: str | None = None) -> bool:
        """True when a card with this fingerprint exists since `since_iso`.

        The built-in dedup window is 24 h; producers with longer cooldowns
        (the proactive engine's week-long one) query this directly.
        """
        if not fingerprint:
            return False
        with self._lock:
            self._expire_stale()
            for card in self._cards:
                if card.get("fingerprint") != fingerprint:
                    continue
                if since_iso is None or card.get("created", "") >= since_iso:
                    return True
        return False

    def record_research(self, card_id: str, job_id: str, question: str) -> None:
        """Link research only after a new card was admitted and the job queued."""
        with self._lock:
            for card in self._cards:
                if card["id"] == card_id:
                    entry = {"source": "deep_think_queued", "ref": job_id, "detail": question}
                    card["evidence"] = [entry, *card["evidence"]][:MAX_EVIDENCE]
                    self._persist()
                    self._notify(card)
                    return

    def find_by_evidence(self, source: str, ref: str) -> dict | None:
        """Newest live card whose evidence carries (source, ref), else None."""
        if not source or not ref:
            return None
        with self._lock:
            self._expire_stale()
            matches = [
                card for card in self._cards
                if card["status"] in {"new", "seen", "done"}
                and any(
                    isinstance(entry, dict)
                    and entry.get("source") == source
                    and entry.get("ref") == ref
                    for entry in (card.get("evidence") or [])
                )
            ]
        if not matches:
            return None
        return dict(max(matches, key=lambda card: card.get("created", "")))

    def attach_report_url(self, card_id: str, report_url: str) -> dict | None:
        """Link a finished Deep Think report onto an existing card.

        Adds an ``open_report`` action when missing and persists the update;
        listeners see the merged card on the SSE stream. Returns the updated
        card, or None when the id is unknown or the URL fails the same rule
        the dashboard enforces.
        """
        if not card_id or not report_url or not REPORT_URL_RE.fullmatch(report_url):
            return None
        with self._lock:
            for card in self._cards:
                if card["id"] != card_id:
                    continue
                actions = [a for a in (card.get("actions") or []) if isinstance(a, dict)]
                if not any(a.get("type") == "open_report" for a in actions):
                    actions.insert(0, {"type": "open_report"})
                card["report_url"] = report_url
                card["actions"] = actions[:MAX_ACTIONS]
                self._persist()
                self._notify(card)
                return dict(card)
        return None

    def mark_seen(self, notification_id: str) -> bool:
        return self._transition(notification_id, "seen")

    def approve_fact(self, notification_id: str, *, edited: str | None = None) -> str:
        """Recheck the live card under lock so two approvals cannot both run."""
        from .fact_suggestions import save

        with self._lock:
            card = self.get(notification_id)
            if not card or card["kind"] != "fact_suggestion" or card["status"] not in {"new", "seen"}:
                raise RuntimeError("That suggestion is no longer pending.")
            action = next(a for a in card["actions"] if a["type"] == "remember_fact")
            result = save(action["fact"] if edited is None else edited.strip(), action.get("until"))
            self.mark_done(notification_id)
            return result

    def approve_guidance(self, notification_id: str) -> str:
        """Recheck the live card under lock so two approvals cannot both run.

        The saved entry is exactly the payload the card was validated with —
        approval never edits, and a duplicate trigger fails the save (the
        card stays pending) instead of silently replacing an existing entry.
        """
        from . import personal_guidance

        with self._lock:
            card = self.get(notification_id)
            if not card or card["kind"] != "guidance_proposal" or card["status"] not in {"new", "seen"}:
                raise RuntimeError("That suggestion is no longer pending.")
            action = next(a for a in card["actions"] if a["type"] in ("save_playbook", "save_correction"))
            payload = {key: value for key, value in action.items() if key != "type"}
            if action["type"] == "save_playbook":
                personal_guidance.save("playbooks", personal_guidance.Playbook.model_validate(payload))
                self.mark_done(notification_id)
                return "Saved as a research playbook."
            personal_guidance.save_correction(personal_guidance.Correction.model_validate(payload))
            self.mark_done(notification_id)
            return "Saved your correction."

    def mark_done(self, notification_id: str) -> bool:
        return self._transition(notification_id, "done")

    def dismiss(self, notification_id: str) -> bool:
        return self._transition(notification_id, "dismissed")

    def _transition(self, notification_id: str, status: str) -> bool:
        with self._lock:
            self._expire_stale()
            for card in self._cards:
                if card["id"] == notification_id:
                    if card["status"] in {"dismissed", "expired"}:
                        return False
                    if status == "seen" and card["status"] != "new":
                        return False
                    card["status"] = status
                    self._persist()
                    self._notify(card)
                    return True
            return False


# -- module-level singleton ---------------------------------------------------

_store: Optional[NotificationStore] = None
_store_path: Optional[Path] = None
_scoped_stores = {}
_scope_lock = threading.Lock()


def get_store(path: Path | str | None = None) -> NotificationStore:
    """The process-wide store, keyed by path.

    The dashboard registers it against the config directory at startup; the
    Deep Think hook and the proactive engine reuse the same instance.
    """
    global _store, _store_path
    from server.household import household_enabled

    from . import insight_data
    from .satellite_context import current_user_identity

    if current_user_identity.get() or household_enabled():
        # Isolate the legacy inbox. Private stores never register broadcast listeners.
        target = (insight_data.directory() / "notifications.json").resolve()
        with _scope_lock:
            if target not in _scoped_stores:
                _scoped_stores[target] = NotificationStore(target)
            return _scoped_stores[target]
    target = Path(path or os.environ.get("FULLOCH_NOTIFICATIONS") or _store_path or DEFAULT_PATH).resolve()
    if _store is None or _store_path != target:
        _store = NotificationStore(target)
        _store_path = target
    return _store
