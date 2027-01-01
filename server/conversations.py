"""Durable dashboard transcript and saved conversations."""

import json
import math
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from core.embeddings import embed

from . import learning_progress

NEW_CHAT_TITLE = "New chat"

# One ConversationStore per person in household mode (keyed by user id);
# the legacy shared store keeps key None. Stores are created lazily and
# reused so each person's active-chat state, search index, lessons and
# titles live in their own database file.
_STORES: dict = {}
_STORES_LOCK = threading.Lock()


def store_for(key, path):
    """Return the cached ConversationStore for one owner key.

    ``key`` is a user id (household) or None (the shared single-user store).
    ``path`` is the database file for that owner; it is only consulted on
    first use, then the store is reused for the process lifetime.
    """
    with _STORES_LOCK:
        store = _STORES.get(key)
        if store is None:
            store = ConversationStore(path)
            _STORES[key] = store
        return store


def reset_stores() -> None:
    """Drop the registry (test isolation helper)."""
    with _STORES_LOCK:
        _STORES.clear()


def _chunks(events):
    text = "\n".join(
        f"{event.get('role')}: {event.get('content', '')}"
        for event in events
        if event.get("role") in {"user", "assistant"} and event.get("source") != "startup"
    )
    return [text[pos:pos + 1200] for pos in range(0, len(text), 1000)]


def conversation_title(events):
    title = next((event.get("content") for event in events if event.get("role") == "user"), None)
    if not title:
        title = next((event.get("task") for event in events if event.get("role") == "thinking"), None)
    return str(title or "Conversation")[:100]


def _last_query_at(events, fallback):
    latest = None
    for event in events:
        if event.get("role") != "user" or event.get("busy"):
            continue
        stamp = event.get("ts")
        if not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
            stamp = fallback
        latest = stamp if latest is None else max(latest, stamp)
    return latest


class ConversationStore:
    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS active_events (id INTEGER PRIMARY KEY, event TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS active_context (id INTEGER PRIMARY KEY CHECK (id = 1), context TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS snapshots (
                    id TEXT PRIMARY KEY, created REAL NOT NULL, events TEXT NOT NULL, context TEXT NOT NULL,
                    title TEXT, title_chars INTEGER NOT NULL DEFAULT 0, last_query_at REAL
                );
                CREATE TABLE IF NOT EXISTS search_chunks (snapshot_id TEXT NOT NULL, ordinal INTEGER NOT NULL, text TEXT NOT NULL, embedding TEXT, PRIMARY KEY(snapshot_id, ordinal), FOREIGN KEY(snapshot_id) REFERENCES snapshots(id) ON DELETE CASCADE);
                CREATE TABLE IF NOT EXISTS active_selection (id INTEGER PRIMARY KEY CHECK (id = 1), snapshot_id TEXT NOT NULL REFERENCES snapshots(id) ON DELETE CASCADE);
                CREATE TABLE IF NOT EXISTS active_chat (id INTEGER PRIMARY KEY CHECK (id = 1), chat_id TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS learning (
                    chat_id TEXT PRIMARY KEY REFERENCES snapshots(id) ON DELETE CASCADE,
                    state TEXT NOT NULL
                );
            """)
            db.executescript(learning_progress.SCHEMA)
            columns = {column[1] for column in db.execute("PRAGMA table_info(snapshots)")}
            if "title" not in columns:
                db.execute("ALTER TABLE snapshots ADD COLUMN title TEXT")
            if "title_chars" not in columns:
                db.execute("ALTER TABLE snapshots ADD COLUMN title_chars INTEGER NOT NULL DEFAULT 0")
            db.execute("INSERT OR IGNORE INTO active_chat VALUES (1, ?)",
                       (self._active_identifier(db) or str(uuid.uuid4()),))
            if "last_query_at" not in columns:
                db.execute("ALTER TABLE snapshots ADD COLUMN last_query_at REAL")
                rows = db.execute("SELECT id, created, events FROM snapshots")
                db.executemany(
                    "UPDATE snapshots SET last_query_at = ? WHERE id = ?",
                    ((_last_query_at(json.loads(events), created), identifier)
                     for identifier, created, events in rows),
                )
                active = (json.loads(row[0]) for row in db.execute("SELECT event FROM active_events"))
                self._record_active_query(db, _last_query_at(active, time.time()))
            db.execute("CREATE INDEX IF NOT EXISTS snapshots_recency "
                       "ON snapshots(last_query_at DESC, created DESC, id DESC)")

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db
        finally:
            db.close()

    def active(self):
        with self._lock, self._connect() as db:
            events = [json.loads(row[0]) for row in db.execute("SELECT event FROM active_events ORDER BY id")]
            row = db.execute("SELECT context FROM active_context WHERE id = 1").fetchone()
            return events, json.loads(row[0]) if row else []

    def active_identifier(self):
        with self._lock, self._connect() as db:
            return self._active_identifier(db)

    def chat_id(self):
        with self._lock, self._connect() as db:
            return self._chat_id(db)

    def title_info(self, chat_id):
        with self._lock, self._connect() as db:
            return db.execute("SELECT title, title_chars FROM snapshots WHERE id = ?", (chat_id,)).fetchone()

    def set_title(self, chat_id, title, message_chars):
        """Apply a newer title only to the conversation that supplied its text."""
        with self._lock, self._connect() as db:
            current = db.execute("SELECT title, title_chars FROM snapshots WHERE id = ?", (chat_id,)).fetchone()
            if current is None:
                if self._chat_id(db) != chat_id:
                    return False
                row = db.execute("SELECT context FROM active_context WHERE id = 1").fetchone()
                if self._save(db, json.loads(row[0]) if row else [], archive=True) is None:
                    return False
                current = (NEW_CHAT_TITLE, 0)
            if current[1] >= message_chars:
                return False
            db.execute("UPDATE snapshots SET title = ?, title_chars = ? WHERE id = ?", (title, message_chars, chat_id))
            return current[0] != title

    @staticmethod
    def _chat_id(db):
        return db.execute("SELECT chat_id FROM active_chat WHERE id = 1").fetchone()[0]

    @staticmethod
    def _active_identifier(db):
        row = db.execute("SELECT snapshot_id FROM active_selection WHERE id = 1").fetchone()
        return row[0] if row else None

    def append(self, event, context=None):
        with self._lock, self._connect() as db:
            db.execute("INSERT INTO active_events(event) VALUES (?)", (json.dumps(event),))
            if context is not None:
                db.execute("INSERT OR REPLACE INTO active_context(id, context) VALUES (1, ?)",
                           (json.dumps(context),))
            return self._record_active_query(db, _last_query_at((event,), time.time()))

    def replace_active(self, events, context):
        """Replace the live transcript and working context in one transaction.

        The undo endpoint trims the newest exchange from the transcript mirror
        and rebuilds the model's working context, then persists both here so a
        reload cannot resurrect the removed events. The active chat's snapshot
        copy and search index are rewritten to match. When nothing of substance
        remains, the draft snapshot is dropped and the active chat reset
        instead; the returned ``reset`` flag tells the caller to restart the
        session.
        """
        with self._lock, self._connect() as db:
            db.execute("DELETE FROM active_events")
            db.executemany("INSERT INTO active_events(event) VALUES (?)",
                           [(json.dumps(event),) for event in events])
            db.execute("INSERT OR REPLACE INTO active_context(id, context) VALUES (1, ?)",
                       (json.dumps(context),))
            identifier = self._chat_id(db)
            if not any(event.get("role") in {"user", "thinking"} for event in events):
                db.execute("DELETE FROM snapshots WHERE id = ?", (identifier,))
                self._clear_active(db)
                return {"reset": True}
            encoded = json.dumps(events)
            previous = db.execute("SELECT created FROM snapshots WHERE id = ?", (identifier,)).fetchone()
            if previous is None:
                db.execute("INSERT INTO snapshots (id, created, events, context, title) VALUES (?, ?, ?, ?, ?)",
                           (identifier, time.time(), encoded, json.dumps(context), NEW_CHAT_TITLE))
            else:
                db.execute("UPDATE snapshots SET events = ?, context = ? WHERE id = ?",
                           (encoded, json.dumps(context), identifier))
            self._index(db, identifier, events)
            return {"reset": False}

    @staticmethod
    def _record_saved_query(db, chat_id, stamp):
        return db.execute(
            "UPDATE snapshots SET last_query_at = MAX(COALESCE(last_query_at, ?), ?) WHERE id = ?",
            (stamp, stamp, chat_id),
        ).rowcount > 0

    def _record_active_query(self, db, stamp):
        if stamp is None:
            return False
        if not self._record_saved_query(db, self._chat_id(db), stamp):
            # The very first query can precede any snapshot or title creation.
            row = db.execute("SELECT context FROM active_context WHERE id = 1").fetchone()
            self._save(db, json.loads(row[0]) if row else [], last_query_at=stamp)
        return True

    def append_archived(self, chat_id, event):
        """Deliver late events only to an existing, saved conversation."""
        with self._lock, self._connect() as db:
            row = db.execute("SELECT events FROM snapshots WHERE id = ?", (chat_id,)).fetchone()
            if row is None:
                return
            events = json.loads(row[0])
            events.append(event)
            db.execute("UPDATE snapshots SET events = ? WHERE id = ?", (json.dumps(events), chat_id))
            if event.get("role") in {"user", "assistant"}:
                self._index(db, chat_id, events)
            stamp = _last_query_at((event,), time.time())
            return stamp is not None and self._record_saved_query(db, chat_id, stamp)

    def events_for_chat(self, chat_id):
        with self._lock, self._connect() as db:
            if self._chat_id(db) == chat_id:
                return [json.loads(row[0]) for row in db.execute("SELECT event FROM active_events ORDER BY id")]
            row = db.execute("SELECT events FROM snapshots WHERE id = ?", (chat_id,)).fetchone()
            return json.loads(row[0]) if row else []

    def clear(self):
        with self._lock, self._connect() as db:
            self._clear_active(db)

    @staticmethod
    def _clear_active(db):
        db.execute("DELETE FROM active_events")
        db.execute("DELETE FROM active_context")
        db.execute("DELETE FROM active_selection")
        db.execute("UPDATE active_chat SET chat_id = ? WHERE id = 1", (str(uuid.uuid4()),))

    def _save(self, db, context, *, archive=False, last_query_at=None):
        events = [json.loads(row[0]) for row in db.execute("SELECT event FROM active_events ORDER BY id")]
        if not any(e.get("role") in {"user", "thinking"} for e in events):
            if archive:
                return None
            raise ValueError("The current conversation is empty")
        identifier = self._chat_id(db)
        encoded = json.dumps(events)
        previous = db.execute("SELECT created, events FROM snapshots WHERE id = ?", (identifier,)).fetchone()
        if previous is None:
            created = time.time()
            db.execute("INSERT INTO snapshots (id, created, events, context, title, last_query_at) "
                       "VALUES (?, ?, ?, ?, ?, ?)",
                       (identifier, created, encoded, json.dumps(context), NEW_CHAT_TITLE, last_query_at))
        else:
            created, old_events = previous
            db.execute("UPDATE snapshots SET events = ?, context = ? WHERE id = ?",
                       (encoded, json.dumps(context), identifier))
            if _chunks(json.loads(old_events)) == _chunks(events):
                return {"id": identifier, "created_at": created}
        self._index(db, identifier, events)
        return {"id": identifier, "created_at": created}

    @staticmethod
    def _index(db, identifier, events):
        db.execute("DELETE FROM search_chunks WHERE snapshot_id = ?", (identifier,))
        db.executemany("INSERT INTO search_chunks(snapshot_id, ordinal, text) VALUES (?, ?, ?)",
                       [(identifier, i, text) for i, text in enumerate(_chunks(events))])

    def save(self, context):
        with self._lock, self._connect() as db:
            return self._save(db, context)

    def start_new(self, context, *, learning=None, title=NEW_CHAT_TITLE):
        with self._lock, self._connect() as db:
            self._save(db, context, archive=True)
            self._clear_active(db)
            identifier = self._chat_id(db)
            db.execute("INSERT INTO snapshots (id, created, events, context, title) VALUES (?, ?, '[]', '[]', ?)",
                       (identifier, time.time(), title))
            if learning is not None:
                learning_progress.prepare_review(db, learning, time.time())
                db.execute("INSERT INTO learning VALUES (?, ?)", (identifier, json.dumps(learning)))
            db.execute("INSERT INTO active_selection VALUES (1, ?)", (identifier,))

    def learning(self, chat_id):
        with self._lock, self._connect() as db:
            row = db.execute("SELECT state FROM learning WHERE chat_id = ?", (chat_id,)).fetchone()
            return json.loads(row[0]) if row else None

    def lessons(self, offset, limit=20):
        """Page through saved lessons without reading entire transcripts."""
        with self._lock, self._connect() as db:
            rows = db.execute(
                "SELECT id, COALESCE(NULLIF(last_query_at, 0), created) AS recent, state "
                "FROM snapshots JOIN learning ON id = chat_id ORDER BY recent DESC, id DESC LIMIT ? OFFSET ?",
                (limit + 1, offset),
            ).fetchall()
        items = []
        for identifier, recent, raw in rows[:limit]:
            state = json.loads(raw)
            items.append({"id": identifier, "updated": recent, "settings": state["settings"],
                          "completed": state["completed"]})
        return {"lessons": items, "next_offset": offset + limit if len(rows) > limit else None}

    def stickers(self, target, **options):
        with self._lock, self._connect() as db:
            return learning_progress.stickers(db, target, **options)

    def set_sticker_goal(self, target, sticker):
        with self._lock, self._connect() as db:
            learning_progress.set_goal(db, target, sticker)

    def append_learning(self, chat_id, events, state, *, outcome=None):
        """Commit transcript, task, review schedule and earned awards together."""
        with self._lock, self._connect() as db:
            awards = []
            if outcome is not None:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT state FROM learning WHERE chat_id=?", (chat_id,)).fetchone()
                before = json.loads(row[0]) if row else None
                # The pair (chat_id, turn_number) identifies a single saved exchange.
                if not before or state["turn_number"] != before.get("turn_number", 0) + 1:
                    raise ValueError("This practice turn is no longer current")
                awards = learning_progress.record_turn(db, before, state, outcome, events[0])
            if self._chat_id(db) != chat_id or db.execute(
                "UPDATE learning SET state = ? WHERE chat_id = ?", (json.dumps(state), chat_id),
            ).rowcount != 1:
                raise ValueError("The active learning chat changed")
            db.executemany("INSERT INTO active_events(event) VALUES (?)",
                           [(json.dumps(event),) for event in events])
            full_history = [json.loads(row[0]) for row in db.execute(
                "SELECT event FROM active_events ORDER BY id"
            )]
            db.execute("UPDATE snapshots SET events = ? WHERE id = ?", (json.dumps(full_history), chat_id))
            self._index(db, chat_id, full_history)
            stamp = _last_query_at(events, time.time())
            changed = stamp is not None and self._record_saved_query(db, chat_id, stamp)
            return changed, awards

    def list(self, offset=0, limit=20, query=""):
        if query:
            with self._lock, self._connect() as db:
                pending = db.execute("SELECT snapshot_id, ordinal, text FROM search_chunks WHERE embedding IS NULL").fetchall()
            # Model inference can be slow. Do not hold the transcript write lock
            # while embedding, so active conversations remain responsive.
            for start in range(0, len(pending), 32):
                batch = pending[start:start + 32]
                vectors = embed([row[2] for row in batch])
                with self._lock, self._connect() as db:
                    # The conversation may have been edited while embedding ran.
                    db.executemany("UPDATE search_chunks SET embedding = ? WHERE snapshot_id = ? AND ordinal = ? AND text = ?",
                                   [(json.dumps(vector.tolist()), *row) for row, vector in zip(batch, vectors, strict=True)])
            vector = embed([query], query=True)[0]
        with self._lock, self._connect() as db:
            recent = ("SELECT id, created, events, title, last_query_at FROM snapshots "
                      "ORDER BY last_query_at DESC, created DESC, id DESC")
            if query:
                rows = db.execute(recent).fetchall()
                scores = {}
                for identifier, encoded in db.execute("SELECT snapshot_id, embedding FROM search_chunks WHERE embedding IS NOT NULL"):
                    score = float(np.dot(np.asarray(json.loads(encoded), dtype=np.float32), vector))
                    scores[identifier] = max(score, scores.get(identifier, -1.0))
                rows = sorted((row for row in rows if scores.get(row[0], -1) >= 0.25),
                              key=lambda row: -scores[row[0]])
                page = rows[offset:offset + limit + 1]
            else:
                page = db.execute(recent + " LIMIT ? OFFSET ?",
                                  (limit + 1, min(offset, 2**63 - 1))).fetchall()
            learning_ids = {row[0] for row in db.execute("SELECT chat_id FROM learning")}
            items = [{"id": identifier, "created_at": created, "title": title or conversation_title(json.loads(raw)),
                      "last_query_at": last_query_at,
                      **({"learning": True} if identifier in learning_ids else {})}
                     for identifier, created, raw, title, last_query_at in page[:limit]]
            return {"conversations": items, "next_offset": offset + limit if len(page) > limit else None}

    def load(self, identifier, save_context=None, *, archive=False):
        with self._lock, self._connect() as db:
            row = db.execute("SELECT events, context FROM snapshots WHERE id = ?", (identifier,)).fetchone()
            if row is None:
                return None
            snapshot = self._save(db, save_context, archive=archive) if save_context is not None else None
            if snapshot and snapshot["id"] == identifier:
                row = db.execute("SELECT events, context FROM snapshots WHERE id = ?", (identifier,)).fetchone()
            events, context = json.loads(row[0]), json.loads(row[1])
            self._clear_active(db)
            db.executemany("INSERT INTO active_events(event) VALUES (?)", [(json.dumps(event),) for event in events])
            db.execute("INSERT INTO active_context(id, context) VALUES (1, ?)", (json.dumps(context),))
            db.execute("INSERT INTO active_selection(id, snapshot_id) VALUES (1, ?)", (identifier,))
            db.execute("UPDATE active_chat SET chat_id = ? WHERE id = 1", (identifier,))
            return events, context, snapshot

    def delete(self, identifier):
        with self._lock, self._connect() as db:
            if self._chat_id(db) == identifier:
                self._clear_active(db)
            return db.execute("DELETE FROM snapshots WHERE id = ?", (identifier,)).rowcount > 0
