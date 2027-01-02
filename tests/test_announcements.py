"""Randomised voice check-ins about unread cards (Phase 4 announcements).

The scheduler owns timing and gates; the wording comes from the validated
response templates. Tests drive ``_tick`` with an explicit clock and a fake
assistant, and pre-set ``_next_at`` so the randomised sampling itself is
tested separately from the firing logic.
"""

import random
import threading
from datetime import datetime, timedelta

import pytest

from core import announcements
from core import notifications as store_mod
from core.announcements import AnnouncementScheduler

WINDOW = "08:00-21:00"
NOON = datetime(2026, 12, 25, 12, 0, tzinfo=None).astimezone()


class FakeAssistant:
    """The attributes the scheduler's gates and text path touch."""

    def __init__(self):
        self._learning_owner_id = None
        self.models_ready = threading.Event()
        self.models_ready.set()
        self._turn_arbiter = None
        self.satellites = {}
        self.thinking_jobs = None
        self.spoken = []
        self._hassil_intents_dir = "./data/intents"

    def speak_proactive(self, text, *, follow_up=False, **kwargs):
        self.spoken.append((text, follow_up))


@pytest.fixture
def assistant():
    return FakeAssistant()


@pytest.fixture
def scheduler(assistant):
    # Deterministic rng: sampling tests below pin the seed.
    return AnnouncementScheduler(assistant, rng=random.Random(42))


def _config(monkeypatch, **proactive):
    monkeypatch.setattr("tools._config.config", {"proactive": proactive})


def _unread_cards(count):
    for i in range(count):
        card = store_mod.get_store().create_card(
            kind="insight",
            title=f"Insight number {i} about the guest AC",
            body="Bodies are never read by the scheduler, only counted.",
            actions=[{"type": "read_aloud"}],
        )
        assert card is not None


def _fire(scheduler, now):
    """Run one tick with the next-moment already due (bypasses sampling).

    The date is pinned to `now` first: a real first tick of the day always
    re-samples the moment, which would wipe the pre-set due time.
    """
    scheduler._date = now.date().isoformat()
    scheduler._next_at = now - timedelta(minutes=1)
    scheduler._tick(now)


# ---------------------------------------------------------------------------
# Firing
# ---------------------------------------------------------------------------

def test_proposes_read_or_look_with_the_microphone_open(scheduler, assistant, monkeypatch):
    _config(monkeypatch, announce_max=2, announce_window=WINDOW)
    _unread_cards(3)
    _fire(scheduler, NOON)
    assert len(assistant.spoken) == 1
    text, follow_up = assistant.spoken[0]
    assert follow_up is True, "the microphone must stay open for the answer"
    assert "three" in text
    assert "or" in text, "the proposal must offer both paths"


def test_singular_wording_for_one_card(scheduler, assistant, monkeypatch):
    _config(monkeypatch, announce_max=2, announce_window=WINDOW)
    _unread_cards(1)
    _fire(scheduler, NOON)
    text, _ = assistant.spoken[0]
    assert "a new insight" in text


def test_silent_when_no_cards_are_unread(scheduler, assistant, monkeypatch):
    _config(monkeypatch, announce_max=2, announce_window=WINDOW)
    _fire(scheduler, NOON)
    assert assistant.spoken == []
    assert scheduler._next_at is not None, "a blocked moment should be retried later"


def test_zero_cap_disables_check_ins(scheduler, assistant, monkeypatch):
    _config(monkeypatch, announce_max=0, announce_window=WINDOW)
    _unread_cards(2)
    _fire(scheduler, NOON)
    assert assistant.spoken == []


def test_bad_cap_value_disables_never_crashes(scheduler, assistant, monkeypatch):
    _config(monkeypatch, announce_max="lots", announce_window=WINDOW)
    _unread_cards(2)
    _fire(scheduler, NOON)
    assert assistant.spoken == []


def test_settings_toggle_off_disables_check_ins(scheduler, assistant, monkeypatch):
    _config(monkeypatch, announce_enabled=False, announce_max=2, announce_window=WINDOW)
    _unread_cards(2)
    _fire(scheduler, NOON)
    assert assistant.spoken == []
    assert announcements._settings()["announce_max"] == 0


def test_check_ins_default_to_enabled(monkeypatch):
    # No announce_enabled key (older configs): the toggle defaults to on.
    _config(monkeypatch, announce_max=2, announce_window=WINDOW)
    assert announcements._settings()["announce_max"] == 2


def test_clock_follows_the_configured_timezone(monkeypatch):
    """The 23:08-Sydney announcement bug: the window and the daily counter
    are wall-clock user settings, so the scheduler clock must be the
    configured general.timezone — not the container's own (UTC) clock."""
    from datetime import timezone
    from zoneinfo import ZoneInfo

    from utils import local_time

    sydney = ZoneInfo("Australia/Sydney")
    monkeypatch.setattr(local_time, "_tz", sydney)
    now = announcements._now()
    utc = datetime.now(timezone.utc)
    assert abs((now - utc).total_seconds()) < 10, "must be the same instant"
    assert now.utcoffset() == datetime.now(sydney).utcoffset(), "must read local wall time"


def test_outside_the_window_is_quiet(scheduler, assistant, monkeypatch):
    _config(monkeypatch, announce_max=2, announce_window=WINDOW)
    _unread_cards(2)
    night = NOON.replace(hour=23, minute=30)
    scheduler._tick(night)
    assert assistant.spoken == []
    assert scheduler._next_at is None


def test_invalid_window_spec_is_ignored(scheduler, assistant, monkeypatch):
    _config(monkeypatch, announce_max=2, announce_window="half past eight")
    _unread_cards(2)
    _fire(scheduler, NOON)
    assert assistant.spoken == []


# ---------------------------------------------------------------------------
# Gates: never fight the house
# ---------------------------------------------------------------------------

def test_busy_assistant_blocks_and_retries(scheduler, assistant, monkeypatch):
    class Arbiter:
        owner = object()

    assistant._turn_arbiter = Arbiter()
    _config(monkeypatch, announce_max=2, announce_window=WINDOW)
    _unread_cards(2)
    _fire(scheduler, NOON)
    assert assistant.spoken == []
    # Retried at a randomised later moment, not immediately.
    assert scheduler._next_at > NOON + timedelta(minutes=10)


def test_lesson_blocks(scheduler, assistant, monkeypatch):
    assistant._learning_owner_id = "someone-else"
    _config(monkeypatch, announce_max=2, announce_window=WINDOW)
    _unread_cards(2)
    _fire(scheduler, NOON)
    assert assistant.spoken == []


def test_models_still_warming_blocks(scheduler, assistant, monkeypatch):
    assistant.models_ready = threading.Event()  # never set
    _config(monkeypatch, announce_max=2, announce_window=WINDOW)
    _unread_cards(2)
    _fire(scheduler, NOON)
    assert assistant.spoken == []


def test_active_deep_think_blocks(scheduler, assistant, monkeypatch):
    class Jobs:
        def active(self):
            return object()

    assistant.thinking_jobs = Jobs()
    _config(monkeypatch, announce_max=2, announce_window=WINDOW)
    _unread_cards(2)
    _fire(scheduler, NOON)
    assert assistant.spoken == []


# ---------------------------------------------------------------------------
# Caps and spacing
# ---------------------------------------------------------------------------

def test_daily_cap_is_respected(scheduler, assistant, monkeypatch):
    _config(monkeypatch, announce_max=1, announce_window=WINDOW)
    _unread_cards(3)
    _fire(scheduler, NOON)
    assert len(assistant.spoken) == 1
    # Later the same day: nothing more, even with unread cards waiting.
    later = NOON + timedelta(hours=3)
    _fire(scheduler, later)
    assert len(assistant.spoken) == 1


def test_cap_is_clamped(scheduler, assistant, monkeypatch):
    _config(monkeypatch, announce_max=99, announce_window=WINDOW)
    assert announcements._settings()["announce_max"] == announcements.DAILY_CAP_LIMIT


def test_same_day_check_ins_stay_spaced(scheduler, assistant, monkeypatch):
    _config(monkeypatch, announce_max=4, announce_window=WINDOW)
    _unread_cards(3)
    _fire(scheduler, NOON)
    assert len(assistant.spoken) == 1
    # The next tick re-samples, but never within the minimum spacing.
    scheduler._tick(NOON + timedelta(minutes=1))
    if scheduler._next_at is not None:
        assert scheduler._next_at >= NOON + timedelta(minutes=1 + announcements.MIN_SPACING_MIN)


def test_counter_resets_on_a_new_day(scheduler, assistant, monkeypatch):
    _config(monkeypatch, announce_max=1, announce_window=WINDOW)
    _unread_cards(3)
    _fire(scheduler, NOON)
    assert len(assistant.spoken) == 1
    tomorrow = NOON + timedelta(days=1)
    # A real tick on the new day resets the counter (and re-samples).
    scheduler._tick(tomorrow)
    assert scheduler._date == tomorrow.date().isoformat()
    assert scheduler._announced_today == 0
    # With the new day's moment due, its first check-in fires.
    scheduler._next_at = tomorrow - timedelta(minutes=1)
    scheduler._tick(tomorrow)
    assert len(assistant.spoken) == 2


# ---------------------------------------------------------------------------
# Sampling and wording
# ---------------------------------------------------------------------------

def test_sample_moment_stays_inside_the_window(scheduler):
    window = announcements.parse_time_window(WINDOW)
    for _ in range(50):
        moment = scheduler._sample_moment(NOON, window)
        assert moment is not None
        assert 8 * 60 <= moment.hour * 60 + moment.minute < 21 * 60
        assert moment.second == 0 and moment.microsecond == 0


def test_sample_moment_honours_earliest_spacing(scheduler):
    window = announcements.parse_time_window(WINDOW)
    earliest = 14 * 60  # 14:00
    for _ in range(50):
        moment = scheduler._sample_moment(NOON, window, earliest_min=earliest)
        assert moment.hour * 60 + moment.minute >= earliest


def test_wrapping_window_samples_only_the_applicable_tail(scheduler):
    window = announcements.parse_time_window("21:00-08:00")
    evening = NOON.replace(hour=22, minute=0)
    moment = scheduler._sample_moment(evening, window)
    assert moment.hour * 60 + moment.minute >= 22 * 60
    # In the morning, only the window's end (08:00) can still be sampled.
    morning = NOON.replace(hour=6, minute=0)
    moment = scheduler._sample_moment(morning, window)
    assert moment.hour * 60 + moment.minute < 8 * 60


def test_proactive_settings_hot_apply_to_the_live_snapshot(monkeypatch):
    """Saving a proactive field in the dashboard must reach the scheduler
    without a restart: apply_hot_config refreshes the shared tools._config
    snapshot that every tick re-reads."""
    from unittest.mock import MagicMock

    from core.assistant import Assistant
    from tools import _config as tools_config

    monkeypatch.setattr(tools_config, "config", {"proactive": {"announce_max": 2, "announce_window": WINDOW}})
    fake = MagicMock()
    fake._tts_backend = "kokoro-onnx"

    applied = Assistant.apply_hot_config(
        fake,
        [
            {"path": "proactive.announce_max", "value": 1},
            {"path": "proactive.announce_window", "value": "09:00-20:00"},
        ],
    )
    assert applied == {"proactive.announce_max", "proactive.announce_window"}
    settings = announcements._settings()
    assert settings["announce_max"] == 1
    assert settings["announce_window"] == "09:00-20:00"

    # `enabled` gates the investigation daemon at startup: restart-only.
    assert Assistant.apply_hot_config(fake, [{"path": "proactive.enabled", "value": True}]) == set()
    assert "enabled" not in tools_config.config.get("proactive", {})


def test_missing_template_falls_back_to_hand_authored_phrases(scheduler, assistant, monkeypatch):
    _config(monkeypatch, announce_max=2, announce_window=WINDOW)
    _unread_cards(2)
    monkeypatch.setattr("utils.response_language.response", lambda *a, **k: None)
    _fire(scheduler, NOON)
    text, follow_up = assistant.spoken[0]
    assert follow_up is True
    assert "You've got two new insights" in text
