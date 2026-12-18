"""Calendar, review scheduling and long-term reachability of the sticker collection."""

import sqlite3
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from core.language_learning import PHRASEBOOK
from core.learning_stickers import SCENARIOS
from server.learning_progress import DAY, SCHEMA, prepare_review, record_turn, stickers
from utils import local_time

SETTINGS = {"primary": "en", "target": "de", "level": "beginner"}
START = datetime(2026, 1, 1, 12, tzinfo=UTC).timestamp()


@pytest.fixture
def db():
    connection = sqlite3.connect(":memory:")
    connection.executescript(SCHEMA)
    yield connection
    connection.close()


def practice(db, before, stamp, *, outcome="success", mode="text", next_kind="repeat"):
    after = {"task_kind": next_kind}
    awards = record_turn(db, before, after, outcome, {"role": "user", "ts": stamp, "input_mode": mode})
    return set(awards)


def quiz(phrase):
    return {"settings": SETTINGS, "task": "Question?", "task_kind": "question",
            "repeated_phrases": [phrase], "questions_answered": 0}


def test_review_prioritises_misses_and_requires_delayed_recall(db):
    first, second = "Wie geht es dir?", "Ich wohne hier."
    practice(db, quiz(first), START)
    practice(db, quiz(second), START + 1, outcome="prompt")

    def queue(stamp):
        lesson = {"settings": {**SETTINGS, "primary": "fr"}}
        prepare_review(db, lesson, stamp)
        return lesson.get("struggled", []), lesson.get("meanings", {})

    assert queue(START + 60) == ([second], {second: "J'habite ici."})
    assert queue(START + DAY)[0] == [second, first]
    assert "puzzle" in practice(db, quiz(second), START + DAY)
    repeated = practice(db, {"settings": SETTINGS, "task": first}, START + DAY)
    assert "hourglass" not in repeated
    assert "hourglass" in practice(db, quiz(first), START + DAY + 1)
    assert queue(START + DAY + 2)[0] == []
    assert queue(START + 2 * DAY + 2)[0] == [second]
    assert first in queue(START + 5 * DAY)[0]


def test_streaks_use_household_midnight_and_keep_earned_awards(db, monkeypatch):
    monkeypatch.setattr(local_time, "get_tz", lambda: ZoneInfo("Australia/Sydney"))
    before = {"settings": SETTINGS, "task": "Guten Tag!"}
    # 23:00 local, then 01:00 the next day. A duplicate day never extends a streak.
    for hours in (0, 2, 3):
        assert "flame" not in practice(db, before, START + hours * 3600)
    assert "flame" in practice(db, before, START + 26 * 3600)
    assert "heart" in practice(db, before, START + 5 * DAY)
    book = {s["id"]: s for s in stickers(db, "de", full=True)["items"]}
    assert book["flame"]["earned"] and book["calendar"]["current"] == 4


def test_all_stickers_reachable_and_graduation_needs_no_mic(db):
    # Simulate saved turns over a course, without directly setting achievement counters.
    awards = set()
    for day in range(32):
        now = START + (day + int(day >= 30)) * DAY
        for index in range(5):
            phrase = PHRASEBOOK[day % 3 * 5 + index]["de"]
            repeat = {"settings": SETTINGS, "task": phrase}
            if day == 0:
                practice(db, repeat, now, outcome="retry")
                repeat["fails"] = 1
            awards.update(practice(db, repeat, now))
            question = {**quiz(phrase), "round_recalls": index}
            awards.update(practice(db, question, now, next_kind="question" if index < 4 else "repeat"))
    for index in range(680):
        role = {"settings": {**SETTINGS, "level": "intermediate" if index < 340 else "advanced"},
                "task": "Bitte?", "scenario": list(SCENARIOS)[index % 8]}
        awards.update(practice(db, role, now))
    assert "fulloch-trophy" in awards
    assert "music-bubble" not in awards
    for _ in range(100):
        awards.update(practice(db, role, now, mode="voice"))
    book = stickers(db, "de", full=True)
    assert len(awards) == book["count"] == book["total"] == 64
    assert stickers(db, "de")["goal"] is None
