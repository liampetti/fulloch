"""Per-language progress. All writes share the conversation store's transaction."""

import json
from datetime import datetime

from core.language_learning import BEGINNER_PHRASES, BEGINNER_QUESTIONS, _phrase_words
from core.learning_stickers import CATALOGUE, SCENARIOS, collection, unlocks
from utils import local_time

DAY = 86400
SCHEMA = """
    CREATE TABLE IF NOT EXISTS learner_profiles (
        target TEXT PRIMARY KEY, stats TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS learning_awards (
        target TEXT NOT NULL, sticker TEXT NOT NULL, earned REAL NOT NULL,
        PRIMARY KEY (target, sticker)
    );
    CREATE TABLE IF NOT EXISTS learning_phrases (
        target TEXT NOT NULL, phrase_key TEXT NOT NULL, memory TEXT NOT NULL,
        missed INTEGER NOT NULL, due REAL NOT NULL, PRIMARY KEY (target, phrase_key)
    );
    CREATE INDEX IF NOT EXISTS learning_review ON learning_phrases(target, missed DESC, due);
"""


def _profile(db, target):
    row = db.execute("SELECT stats FROM learner_profiles WHERE target=?", (target,)).fetchone()
    stats = json.loads(row[0]) if row else {}
    earned = dict(db.execute(
        "SELECT sticker, earned FROM learning_awards WHERE target=? ORDER BY earned DESC", (target,),
    ))
    return stats, earned


def _save_profile(db, target, stats):
    db.execute("INSERT OR REPLACE INTO learner_profiles VALUES (?, ?)", (target, json.dumps(stats)))


def stickers(db, target, **options):
    stats, earned = _profile(db, target)
    if local_time.today().toordinal() - stats.get("last_day", 0) > 1:
        stats["streak"] = 0
    return collection(stats, earned, **options)


def set_goal(db, target, sticker):
    stats, earned = _profile(db, target)
    if sticker is not None and (sticker not in CATALOGUE or sticker in earned):
        raise ValueError("Choose an unearned sticker.")
    stats["goal"] = sticker
    _save_profile(db, target, stats)


def prepare_review(db, state, now):
    """Seed only a new Beginner lesson. Resuming must never replace an open task."""
    settings = state["settings"]
    if settings["level"] != "beginner":
        return
    target, primary = settings["target"], settings["primary"]
    rows = db.execute(
        "SELECT phrase_key, memory FROM learning_phrases WHERE target=? AND due<=? "
        "ORDER BY missed DESC, due, phrase_key LIMIT ?", (target, now, BEGINNER_QUESTIONS),
    )
    for key, data in rows:
        memory = json.loads(data)
        phrase = memory["phrase"]
        state.setdefault("struggled", []).append(phrase)
        # A generated translation may be in a different primary language.
        meaning = memory["meanings"].get(primary) or BEGINNER_PHRASES[target].get(key, {}).get(primary)
        if meaning:
            state.setdefault("meanings", {})[phrase] = meaning


def _increment(stats, key):
    stats[key] = stats.get(key, 0) + 1


def _practice_day(stats, stamp):
    day = datetime.fromtimestamp(stamp, local_time.get_tz()).date().toordinal()
    previous = stats.get("last_day")
    if previous is not None and day <= previous:
        return
    if previous is not None and day - previous > 1:
        _increment(stats, "returns")
    stats["streak"] = stats.get("streak", 0) + 1 if previous == day - 1 else 1
    stats["last_day"] = day
    _increment(stats, "days")


def _record_phrase(db, before, stats, success, stamp):
    """FSRS-style stability in days at 90% recall. Repetition is exposure, not recall."""
    settings = before["settings"]
    target = settings["target"]
    quiz = before.get("task_kind") == "question"
    phrase = before["repeated_phrases"][before["questions_answered"]] if quiz else before["task"]
    key = _phrase_words(phrase)
    row = db.execute(
        "SELECT memory, missed, due FROM learning_phrases WHERE target=? AND phrase_key=?", (target, key),
    ).fetchone()
    if row:
        memory, missed, due = json.loads(row[0]), row[1], row[2]
    else:
        memory = {"phrase": phrase, "meanings": {}, "stability": 1, "difficulty": 5}
        missed, due = False, stamp + DAY
    memory["last_seen"] = stamp
    meaning = before.get("meanings", {}).get(phrase)
    if meaning:
        memory["meanings"][settings["primary"]] = meaning
    if not success:
        if not missed:
            memory["difficulty"] = min(10, memory["difficulty"] + 1)
            memory["stability"] = max(1, memory["stability"] / 2)
        missed, due = True, stamp
    elif quiz:
        previous = memory.get("last_recall")
        if previous is None:
            _increment(stats, "distinct")
        elif stamp >= due and stamp - previous >= DAY and not missed:
            _increment(stats, "delayed")
            stability = memory["stability"]
            elapsed = (stamp - previous) / DAY
            retention = (1 + 19 / 81 * elapsed / stability) ** -0.5
            growth = (11 - memory["difficulty"]) * (1 - retention) * 2
            memory["stability"] = min(365, stability * (1 + growth))
            memory["difficulty"] = max(1, memory["difficulty"] - 0.5)
        if missed and not memory.get("recovered"):
            memory["recovered"] = True
            _increment(stats, "recovered")
        if missed or previous is None or stamp >= due:
            memory["last_recall"] = stamp
            missed, due = False, stamp + memory["stability"] * DAY
    db.execute("INSERT OR REPLACE INTO learning_phrases VALUES (?, ?, ?, ?, ?)",
               (target, key, json.dumps(memory), missed, due))


def record_turn(db, before, state, outcome, event):
    """Use the previously saved task, never the next exercise staged by the tutor."""
    if not before["task"] or event["role"] != "user":
        return []
    target, level = (before["settings"][key] for key in ("target", "level"))
    success = outcome == "success"
    if outcome == "topic_change":
        state["round_recalls"] = 0
    # Third misses advance with a prompt but award no credit.
    if not success and outcome not in {"retry", "prompt"}:
        return []
    stamp = event["ts"]
    stats, earned = _profile(db, target)
    if level == "beginner":
        _record_phrase(db, before, stats, success, stamp)
        if before.get("task_kind") == "question":
            count = before.get("round_recalls", 0) + int(success)
            # Teaching can be interleaved with retrieval inside a round.
            state["round_recalls"] = count if state.get("rounds", 0) == before.get("rounds", 0) else 0
            if success:
                stats["round_best"] = max(stats.get("round_best", 0), count)
                if count == BEGINNER_QUESTIONS:
                    _increment(stats, "perfect")
                _increment(stats, "recalls")
        elif success:
            _increment(stats, "repeats")
    if not success:
        return []
    if level != "beginner":
        _increment(stats, "roleplay")
        _increment(stats, level)
        scenario = before.get("scenario")
        if scenario in SCENARIOS:
            _increment(stats, scenario)
            if stats[scenario] == CATALOGUE[scenario].target:
                _increment(stats, "scenes")
    if before.get("fails"):
        _increment(stats, "repairs")
    _increment(stats, "tasks")
    _increment(stats, "voice" if event["input_mode"] == "voice" else "typed")
    _practice_day(stats, stamp)
    awards = list(unlocks(stats, earned))
    if stats.get("goal") in awards:
        stats.pop("goal")
    _save_profile(db, target, stats)
    db.executemany("INSERT INTO learning_awards VALUES (?, ?, ?)",
                   ((target, sticker, stamp) for sticker in awards))
    return awards
