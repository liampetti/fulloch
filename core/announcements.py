"""Randomised voice check-ins about unread notification cards (Phase 4).

One to two proposals per day inside ``proactive.announce_window``, only when
unread cards exist and the house is idle — never during an active turn, a
learning lesson, or while the models are still warming. The text is a
proposal ("You've got three new insights — want me to read them, or would
you rather look in the app?") spoken with ``follow_up=True`` so the
microphone stays open for the answer; the answer routes through the normal
agent path and the notification tools.

The scheduler owns timing and gates; the wording comes from the validated
response templates (``data/intents/*/fulloch-responses.yaml``) with the
hand-authored phrases in ``utils/phrases.py`` as fallback. Nothing here acts
on a card — acting is the user's decision, made by tap or by voice.
"""

import logging
import random
import threading
from datetime import datetime, timedelta

from .proactive import assistant_is_busy, in_time_window, parse_time_window
from .telemetry import event as telemetry_event

logger = logging.getLogger("fulloch.announcements")

POLL_INTERVAL_S = 300.0      # gate re-check cadence
RETRY_MIN_S = 15 * 60.0      # randomised re-check when a gate blocked a fire
RETRY_MAX_S = 45 * 60.0
MIN_SPACING_MIN = 180        # two check-ins the same day stay >= 3 h apart
DAILY_CAP_LIMIT = 4          # announce_max is clamped to 1..4 when > 0


def _settings() -> dict:
    """Hot-read the announcement settings; a bad value disables, never crashes."""
    try:
        from tools._config import config

        raw = config.get("proactive")
        cfg = raw if isinstance(raw, dict) else {}
    except Exception:
        cfg = {}
    try:
        announce_max = int(cfg.get("announce_max", 2))
    except (TypeError, ValueError):
        announce_max = 0
    if announce_max <= 0:
        announce_max = 0
    else:
        announce_max = min(announce_max, DAILY_CAP_LIMIT)
    if not cfg.get("announce_enabled", True):
        announce_max = 0
    return {
        "announce_max": announce_max,
        "announce_window": str(cfg.get("announce_window", "08:00-21:00")),
    }


def _now() -> datetime:
    # The announce window and the daily counter are wall-clock user settings:
    # they follow the configured general.timezone (the same clock proactive
    # quiet hours use), never the container's own clock — containers run UTC,
    # which once spoke a check-in at 23:08 Sydney time inside a 09:00-19:00
    # window evaluated as 12:08 UTC.
    from utils.local_time import now as local_now

    return local_now()


class AnnouncementScheduler:
    """Daemon that proposes unread cards by voice at randomised moments."""

    def __init__(self, assistant, *, rng: random.Random | None = None):
        self._assistant = assistant
        self._rng = rng or random.Random()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._date = ""
        self._announced_today = 0
        self._next_at: datetime | None = None

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="notification-announcements",
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            if self._stop.wait(POLL_INTERVAL_S):
                return
            try:
                self._tick(_now())
            except Exception:
                logger.exception("Announcement tick failed")

    # -- gates ------------------------------------------------------------------

    def _is_blocked(self) -> bool:
        from server.household import household_enabled

        if household_enabled():
            # Unread cards may belong to one person's private conversation;
            # until producers carry ownership, nothing is announced aloud.
            return True
        assistant = self._assistant
        if getattr(assistant, "_learning_owner_id", None):
            return True
        if not getattr(assistant, "models_ready", threading.Event()).is_set():
            return True
        return assistant_is_busy(assistant)

    def _sample_moment(self, now: datetime, window: tuple[int, int], *, earliest_min: int | None = None) -> datetime | None:
        """A random local minute inside the announce window, at or after `now`.

        Returns None when the window offers no future minute (the scheduler
        then waits for the next tick, which re-enters the window fresh).
        """
        start, end = window
        current = now.hour * 60 + now.minute
        if start <= end:
            low = max(start, current)
            high = end
        else:
            # A wrapping window (e.g. 21:00-08:00): only the tail of today
            # applies to `now`; the morning part is sampled tomorrow.
            low, high = (max(start, current), 24 * 60) if current >= start else (0, end)
        if earliest_min is not None:
            low = max(low, earliest_min)
        if low >= high:
            return None
        minute = self._rng.randint(low, high - 1)
        return now.replace(hour=minute // 60, minute=minute % 60, second=0, microsecond=0)

    # -- the tick -----------------------------------------------------------------

    def _tick(self, now: datetime) -> None:
        settings = _settings()
        cap = settings["announce_max"]
        if cap <= 0:
            self._next_at = None
            return
        window = parse_time_window(settings["announce_window"])
        if window is None:
            return
        today = now.date().isoformat()
        if self._date != today:
            self._date, self._announced_today = today, 0
            self._next_at = None
        if self._announced_today >= cap:
            return
        if not in_time_window(now, settings["announce_window"]):
            self._next_at = None
            return
        if self._next_at is None:
            earliest = None
            if self._announced_today:
                # Keep same-day check-ins spaced out, not back-to-back.
                earliest = now.hour * 60 + now.minute + MIN_SPACING_MIN
            self._next_at = self._sample_moment(now, window, earliest_min=earliest)
            if self._next_at is None:
                return
        if now < self._next_at:
            return

        from . import notifications as store_mod

        store = store_mod.get_store()
        unread = store.unread_count()
        if unread <= 0:
            self._retry_later(now)
            return
        if self._is_blocked():
            self._retry_later(now)
            return

        text = self._announcement_text(store, unread)
        if not text:
            logger.warning("Announcement template unavailable; skipping this check-in")
            return
        self._assistant.speak_proactive(text, follow_up=True)
        self._announced_today += 1
        self._next_at = None
        telemetry_event("proactive_announcement", unread=unread, text_chars=len(text))
        logger.info("Voice check-in proposed: %r (%d unread)", text, unread)

    def _retry_later(self, now: datetime) -> None:
        # timedelta keeps `now`'s tzinfo: _tick compares it against the
        # aware clock, so a naive result here would raise on every tick.
        self._next_at = now + timedelta(seconds=self._rng.uniform(RETRY_MIN_S, RETRY_MAX_S))

    # -- wording ------------------------------------------------------------------

    def _announcement_text(self, store, unread: int) -> str:
        from core.satellite_context import (
            current_response_intents_dir,
            current_response_language,
        )
        from utils.number_words import number_words
        from utils.response_language import detect_response_language, response

        cards, _ = store.list_cards()
        first_new = next((c for c in cards if c["status"] == "new"), None)
        title = (first_new or {}).get("title") or ""
        language = detect_response_language(title) if title.strip() else "en"
        dir_token = current_response_intents_dir.set(
            getattr(self._assistant, "_hassil_intents_dir", "./data/intents")
        )
        lang_token = current_response_language.set(language)
        try:
            if unread <= 1:
                text = response("proactive_announcement_single")
            else:
                text = response("proactive_announcement_many", count=number_words(unread, language))
        finally:
            current_response_intents_dir.reset(dir_token)
            current_response_language.reset(lang_token)
        if text:
            return text
        # No resource rendered (missing or invalid template): fall back to the
        # hand-authored phrases, exactly like the reminder prefix does.
        from utils.phrases import (
            ANNOUNCEMENT_PROPOSAL,
            ANNOUNCEMENT_PROPOSAL_SINGULAR,
        )

        if unread <= 1:
            return ANNOUNCEMENT_PROPOSAL_SINGULAR
        return ANNOUNCEMENT_PROPOSAL.format(count=number_words(unread))
