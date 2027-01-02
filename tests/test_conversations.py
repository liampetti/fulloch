"""Durable conversation and dashboard management regression tests."""

import json
import sqlite3
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from server.conversations import ConversationStore
from server.dashboard import create_app
from server.lifecycle import READY, AppContext, Lifecycle


def test_store_persists_snapshots_search_and_restores_context(tmp_path, monkeypatch):
    path = tmp_path / "conversations.sqlite3"
    store = ConversationStore(path)
    monkeypatch.setattr("server.conversations.embed", lambda texts, query=False: np.array(
        [[1.0, 0.0] if "garden" in text.lower() else [0.0, 1.0] for text in texts], dtype=np.float32
    ))
    store.append({"role": "user", "content": "Garden project", "source": "text", "ts": 1})
    store.append({"role": "assistant", "content": "Plant herbs", "source": "text", "ts": 2},
                 [{"role": "user", "content": "Garden project"}])
    first = store.save([{"role": "user", "content": "Garden project"}])
    store.clear()
    store.append({"role": "user", "content": "Weather forecast", "source": "text", "ts": 3})
    second = store.save([])

    assert first["id"] != second["id"]
    assert len(store.list(limit=1)["conversations"]) == 1
    assert store.list(limit=1)["next_offset"] == 1
    assert [item["id"] for item in store.list(query="garden")["conversations"]] == [first["id"]]
    reopened = ConversationStore(path)
    events, context, saved = reopened.load(first["id"])
    assert saved is None
    assert events[0]["content"] == "Garden project"
    assert context == [{"role": "user", "content": "Garden project"}]
    assert reopened.active() == (events, context)
    assert reopened.delete(first["id"])
    assert not reopened.delete(first["id"])
    assert reopened.load(first["id"]) is None


def test_saved_lessons_page_across_languages_without_including_ordinary_chats(tmp_path):
    path = tmp_path / "practice.sqlite3"
    store = ConversationStore(path)
    ids = []
    for target in ("de", "ja", "nl"):
        store.start_new([], learning={
            "settings": {"level": "beginner", "primary": "en", "target": target},
            "task": "", "completed": 0,
        })
        ids.append(store.chat_id())
    store.start_new([])
    store = ConversationStore(path)
    first = store.lessons(0, limit=2)
    assert first["next_offset"] == 2
    last = store.lessons(first["next_offset"], limit=2)
    assert last["next_offset"] is None
    lessons = first["lessons"] + last["lessons"]
    assert [lesson["id"] for lesson in lessons] == ids[::-1]
    assert [lesson["settings"]["target"] for lesson in lessons] == ["nl", "ja", "de"]
    assert store.delete(ids[1])
    assert len(store.lessons(0)["lessons"]) == 2


def test_learning_profile_migrates_without_backfill_and_commits_once(tmp_path, monkeypatch):
    path = tmp_path / "practice.sqlite3"
    store = ConversationStore(path)
    settings = {"level": "beginner", "primary": "en", "target": "de"}
    old = {"settings": settings, "task": "Guten Tag!", "completed": 18}
    store.start_new([], learning=old)
    chat = store.chat_id()
    with sqlite3.connect(path) as db:
        db.executescript("DROP TABLE learner_profiles; DROP TABLE learning_awards; DROP TABLE learning_phrases;")
    store = ConversationStore(path)
    assert store.learning(chat) == old
    assert store.stickers("de")["count"] == 0
    new = {**old, "turn_number": 1, "completed": 19, "task": "Danke schön!"}
    events = [{"role": "user", "input_mode": "voice", "ts": 100, "content": "Guten Tag"},
              {"role": "assistant", "ts": 101, "content": "Danke schön!"}]
    with monkeypatch.context() as patch:
        patch.setattr(store, "_index", MagicMock(side_effect=sqlite3.OperationalError("disk full")))
        with pytest.raises(sqlite3.OperationalError):
            store.append_learning(chat, events, new, outcome="success")
    assert store.learning(chat) == old
    assert store.stickers("de")["count"] == 0
    assert not store.active()[0]
    _, awards = store.append_learning(chat, events, new, outcome="success")
    assert set(awards) == {"fulloch-headset", "music-bubble"}
    with pytest.raises(ValueError):
        store.append_learning(chat, events, new, outcome="success")
    assert store.active()[0] == events
    assert store.delete(chat)
    store = ConversationStore(path)
    assert store.learning(chat) is None
    assert store.stickers("de")["count"] == 2
    assert store.stickers("fr")["count"] == 0
    assert next(s for s in store.stickers("de", full=True)["items"] if s["id"] == "sprout")["current"] == 1


def test_migration_uses_last_query_from_saved_and_live_transcripts(tmp_path):
    path = tmp_path / "conversations.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE snapshots (
                id TEXT PRIMARY KEY, created REAL NOT NULL, events TEXT NOT NULL, context TEXT NOT NULL
            );
            CREATE TABLE active_events (id INTEGER PRIMARY KEY, event TEXT NOT NULL);
            CREATE TABLE active_chat (id INTEGER PRIMARY KEY, chat_id TEXT NOT NULL);
            INSERT INTO active_chat VALUES (1, 'active');
        """)
        db.executemany("INSERT INTO snapshots VALUES (?, ?, ?, '[]')", [
            ("older", 100, json.dumps([{"role": "user", "ts": 250}, {"role": "assistant", "ts": 450}])),
            ("newer", 200, json.dumps([{"role": "user", "ts": 200}, {"role": "user", "busy": True, "ts": 500}])),
            ("draft", 400, "[]"),
        ])
        db.execute("INSERT INTO active_events(event) VALUES (?)", (json.dumps({"role": "user", "ts": 300}),))

    store = ConversationStore(path)
    page = store.list(limit=2)
    assert [(row["id"], row["last_query_at"]) for row in page["conversations"]] == [
        ("active", 300), ("older", 250),
    ]
    assert page["next_offset"] == 2
    assert [row["id"] for row in store.list(offset=2)["conversations"]] == ["newer", "draft"]


def _assistant():
    listeners = []
    assistant = SimpleNamespace(
        greeting_text="", register_turn_listener=listeners.append, _history=[],
        _turn_lock=threading.Lock(), _turn_arbiter=SimpleNamespace(owner=None),
        _laya_context=None,
    )
    return assistant, listeners


def test_dashboard_restart_save_load_clear_and_busy_protection(tmp_path):
    config = tmp_path / "config.yml"
    config.write_text("general: {}\n")
    first, listeners = _assistant()
    context = AppContext(lifecycle=Lifecycle(phase=READY), assistant=first, config_path=str(config))
    client = TestClient(create_app(context=context))
    listeners[0]({"role": "user", "source": "text", "satellite_id": "dashboard-text", "content": "Hello", "ts": 1})
    first._history[:] = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]
    listeners[0]({"role": "assistant", "source": "text", "satellite_id": "dashboard-text", "content": "Hi", "ts": 2})
    saved = client.post("/conversations").json()
    assert saved["id"]
    assert client.get("/conversations").json()["conversations"][0]["id"] == saved["id"]

    second, second_listeners = _assistant()
    restart = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=second, config_path=str(config),
    )))
    assert [event["content"] for event in restart.get("/history").json()] == ["Hello", "Hi"]
    assert second._history == first._history
    second._turn_lock.acquire()
    try:
        assert restart.post("/reset").status_code == 409
        assert restart.post(f"/conversations/{saved['id']}/load", json={"current": "clear"}).status_code == 409
    finally:
        second._turn_lock.release()
    assert restart.post("/reset").status_code == 200
    assert second._history == []
    assert restart.post(f"/conversations/{saved['id']}/load", json={"current": "clear"}).status_code == 200
    assert [event["content"] for event in restart.get("/history").json()] == ["Hello", "Hi"]
    assert second._history == first._history
    assert restart.delete(f"/conversations/{saved['id']}").status_code == 200
    assert restart.post(f"/conversations/{saved['id']}/load", json={"current": "clear"}).status_code == 404
    assert second_listeners


def test_transcript_retains_more_than_old_limit_while_context_is_bounded(tmp_path):
    assistant, listeners = _assistant()
    context = AppContext(lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(tmp_path / "config.yml"))
    client = TestClient(create_app(context=context))
    for index in range(205):
        listeners[0]({"role": "user", "source": "text", "content": f"Message {index}", "ts": index})
    assistant._history[:] = [{"role": "user", "content": f"Message {index}"} for index in range(75)]
    listeners[0]({"role": "assistant", "source": "text", "content": "Finished", "ts": 205})
    assert len(client.get("/history").json()) == 206
    snapshot = client.post("/conversations").json()

    other, _ = _assistant()
    restarted = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=other, config_path=context.config_path,
    )))
    assert len(restarted.get("/history").json()) == 206
    assert len(other._history) == 50
    assert other._history[0]["content"] == "Message 25"
    assert restarted.post(f"/conversations/{snapshot['id']}/load", json={"current": "clear"}).status_code == 200
    assert len(restarted.get("/history").json()) == 206
    assert len(other._history) == 50


def test_load_with_save_preserves_current_before_replacing(tmp_path):
    assistant, listeners = _assistant()
    client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(tmp_path / "config.yml"),
    )))
    listeners[0]({"role": "user", "source": "text", "content": "First", "ts": 1})
    first = client.post("/conversations").json()["id"]
    assert client.post("/reset").status_code == 200
    listeners[0]({"role": "user", "source": "text", "content": "Second", "ts": 2})
    assert client.post(f"/conversations/{first}/load", json={"current": "save"}).status_code == 200
    snapshots = client.get("/conversations").json()["conversations"]
    assert len(snapshots) == 2
    assert {item["title"] for item in snapshots} == {"New chat"}
    assert client.get("/history").json()[0]["content"] == "First"


def test_new_chat_archives_once_and_reopening_continues_the_same_chat(tmp_path, monkeypatch):
    monkeypatch.setattr("server.conversations.embed", lambda texts, query=False: np.array(
        [[1.0, 0.0] if "continued" in text.lower() else [0.0, 1.0] for text in texts], dtype=np.float32
    ))
    assistant, listeners = _assistant()
    config = str(tmp_path / "config.yml")
    client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=config,
    )))
    history_url = "/history?state=true"
    assert client.post("/conversations/new").json()["revision"] == 1
    first_chat_id = client.get(history_url).json()["conversation_id"]
    recent = client.get("/conversations").json()["conversations"]
    assert [(item["id"], item["title"]) for item in recent] == [(first_chat_id, "New chat")]
    assert client.get(history_url).json()["active_id"] == first_chat_id
    listeners[0]({"role": "user", "source": "text", "content": "First", "ts": 1})
    assert client.post("/conversations/new").status_code == 200
    assert client.get(history_url).json()["events"] == []
    second_chat_id = client.get(history_url).json()["conversation_id"]
    assert [row["id"] for row in client.get("/conversations").json()["conversations"]] == [first_chat_id, second_chat_id]
    first_id = first_chat_id
    assert client.post("/conversations/search", json={"query": "continued"}).json()["conversations"] == []

    listeners[0]({"role": "user", "source": "text", "content": "Second", "ts": 2})
    load = f"/conversations/{first_id}/load"
    opened = client.post(load, json={"current": "archive"}).json()
    assert opened["saved"]
    second_id = opened["saved"]["id"]
    assert second_id == second_chat_id
    state = client.get(history_url).json()
    assert state["active_id"] == first_id
    assert state["conversation_id"] == first_id
    assert state["title"] == "New chat"
    assert [row["id"] for row in client.get("/conversations").json()["conversations"]] == [second_id, first_id]
    listeners[0]({"role": "user", "source": "voice", "content": "Continued", "ts": 3})
    assert [row["id"] for row in client.get("/conversations").json()["conversations"]] == [first_id, second_id]
    assert client.post(load, json={"current": "archive"}).json()["revision"] == state["revision"]
    assert len(client.get(history_url).json()["events"]) == 2
    assert client.post("/conversations/new").status_code == 200
    third_id = client.get(history_url).json()["conversation_id"]
    assert [row["id"] for row in client.get("/conversations").json()["conversations"]] == [first_id, second_id, third_id]
    matches = client.post("/conversations/search", json={"query": "continued"}).json()["conversations"]
    assert [item["id"] for item in matches] == [first_id]
    assert client.post(load, json={"current": "archive"}).status_code == 200

    other, _ = _assistant()
    restart = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=other, config_path=config,
    )))
    state = restart.get(history_url).json()
    assert state["active_id"] == first_id
    assert state["conversation_id"] == first_id
    assert [event["content"] for event in state["events"]] == ["First", "Continued"]
    other._turn_lock.acquire()
    try:
        assert restart.delete(f"/conversations/{first_id}").status_code == 409
        assert restart.get(history_url).json() == state
    finally:
        other._turn_lock.release()
    deleted = restart.delete(f"/conversations/{first_id}")
    assert deleted.status_code == 200
    assert restart.get(history_url).json()["active_id"] is None
    assert restart.get(history_url).json()["events"] == []
    assert restart.post("/chat", json={"text": "Outdated", "conversation_revision": state["revision"]}).status_code == 409
    assert [item["id"] for item in restart.get("/conversations").json()["conversations"]] == [second_id, third_id]


@pytest.mark.parametrize("barge_in", [False, True])
def test_idle_voice_turn_archives_last_text_chat_and_keeps_late_research_with_it(tmp_path, monkeypatch, barge_in):
    from core.assistant import Assistant
    from core.satellite import SatelliteSession
    from core.satellite_context import current_conversation_id
    from core.tts_session import TtsSession

    now = 10_000.0
    clock = SimpleNamespace(time=lambda: now, monotonic=time.monotonic, sleep=time.sleep)
    monkeypatch.setattr("server.routes_chat.time", clock)
    monkeypatch.setattr("core.assistant.time", clock)
    monkeypatch.setattr("core.assistant.AudioCapture", MagicMock())
    assistant = Assistant(wakeword="hey atticus")
    assistant.models_ready.set()
    assistant.llm_enabled = False
    assistant._tts_backend = "breeze-tts-2-gguf"
    assistant.satellites["kitchen"] = SatelliteSession(id="kitchen", chunk_q=None)
    assistant.speak_stream = MagicMock(return_value=None)
    assistant._mark_turn_end = MagicMock()
    seen = []

    def answer(prompt, *, satellite_id, **_kwargs):
        chat_id = current_conversation_id.get()
        history = assistant._history_for_id(satellite_id)
        seen.append((chat_id, list(history)))
        history.append({"role": "user", "content": prompt})
        return f"Reply to {prompt}"

    assistant._handle_wakeword = answer
    client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(tmp_path / "config.yml"),
    )))
    history_url = "/history?state=true"
    first_id = client.get(history_url).json()["conversation_id"]
    assert client.post("/chat", json={"text": "Research solar options"}).status_code == 200
    now += 1800
    assert client.post("/chat", json={"text": "One more detail"}).status_code == 200
    assert seen[-1] == (first_id, [{"role": "user", "content": "Research solar options"}])

    now += 1801
    assistant._dispatch_event({
        "role": "thinking", "status": "RUNNING", "conversation_id": first_id, "ts": now - 1,
    })
    if barge_in:
        assert assistant._turn_arbiter.try_acquire("kitchen")
        assistant._run_turn("What's the forecast?", TtsSession(), "kitchen")
    else:
        assistant._run_half_duplex("What's the forecast?", "kitchen")

    state = client.get(history_url).json()
    second_id = state["conversation_id"]
    assert second_id != first_id
    assert state["revision"] == 1
    assert seen[-1] == (second_id, [])
    assert assistant._history == []
    assert [event["role"] for event in state["events"]] == ["user", "assistant"]
    assert all(event["conversation_id"] == second_id for event in state["events"])

    now += 1
    assistant._dispatch_event({
        "role": "thinking", "status": "READY", "conversation_id": first_id, "ts": now,
    })
    assert client.get(history_url).json() == state
    assert client.post(f"/conversations/{first_id}/load", json={"current": "archive"}).status_code == 200
    assert client.post("/chat", json={"text": "Continue the analysis"}).status_code == 200
    state = client.get(history_url).json()
    assert state["conversation_id"] == first_id
    assert seen[-1] == (first_id, [
        {"role": "user", "content": "Research solar options"},
        {"role": "user", "content": "One more detail"},
    ])
    assert [event["status"] for event in state["events"] if event["role"] == "thinking"] == ["RUNNING", "READY"]

    # Opening the app the next day fetches the active transcript without an
    # explicit /load. Sending from that view should append without a reset.
    now += 86400
    opened = client.get(history_url).json()
    follow_up = "Which panels would you recommend?"
    assert client.post("/chat", json={
        "text": follow_up, "conversation_revision": opened["revision"],
    }).status_code == 200
    assert seen[-1] == (first_id, [
        {"role": "user", "content": "Research solar options"},
        {"role": "user", "content": "One more detail"},
        {"role": "user", "content": "Continue the analysis"},
    ])
    updated = client.get(history_url).json()
    assert updated["conversation_id"] == first_id
    assert updated["revision"] == opened["revision"]
    assert [event["content"] for event in updated["events"] if event["role"] == "user"] == [
        "Research solar options", "One more detail", "Continue the analysis", follow_up,
    ]


def test_voice_turn_never_revives_a_chat_reopened_after_the_idle_timeout(tmp_path, monkeypatch):
    """The 23:34 lamp-request bug: merely opening an old chat in the browser
    must not keep it eligible for satellite turns. The 30-minute rule counts
    from the last user query, however long ago the chat was loaded."""
    assistant, listeners = _assistant()
    now = 10_000.0
    clock = SimpleNamespace(time=lambda: now, monotonic=time.monotonic, sleep=time.sleep)
    monkeypatch.setattr("server.routes_chat.time", clock)
    client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(tmp_path / "config.yml"),
    )))
    history_url = "/history?state=true"
    listeners[0]({"role": "user", "source": "text", "content": "How do I make curry?", "ts": now})
    old_id = client.get(history_url).json()["conversation_id"]

    # An hour later: a new chat exists and the old one is opened in the UI.
    now += 3600
    assert client.post("/conversations/new").status_code == 200
    assert client.post(f"/conversations/{old_id}/load", json={"current": "archive"}).status_code == 200
    assert client.get(history_url).json()["conversation_id"] == old_id

    # A satellite voice request arrives. Opening a chat is not a query: the
    # turn must start a fresh conversation instead of appending to the stale
    # one, and the stale one stays browsable in history.
    assert assistant._chat_turn_start() != old_id
    listeners[0]({"role": "user", "source": "voice", "content": "Turn off the living room lamp", "ts": now + 1})
    listeners[0]({"role": "assistant", "source": "voice", "content": "The living room lamp is off.", "ts": now + 2})
    state = client.get(history_url).json()
    assert state["conversation_id"] != old_id
    assert [event["content"] for event in state["events"]] == [
        "Turn off the living room lamp", "The living room lamp is off.",
    ]
    assert old_id in {row["id"] for row in client.get("/conversations").json()["conversations"]}


def test_proactive_announcement_never_lands_in_an_expired_conversation(tmp_path, monkeypatch):
    """The 23:08 announcement bug: proactive speech was appended to whatever
    chat happened to be open, hours after the user's last query."""
    assistant, listeners = _assistant()
    now = 10_000.0
    clock = SimpleNamespace(time=lambda: now, monotonic=time.monotonic, sleep=time.sleep)
    monkeypatch.setattr("server.routes_chat.time", clock)
    client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(tmp_path / "config.yml"),
    )))
    history_url = "/history?state=true"
    listeners[0]({"role": "user", "source": "text", "content": "Plan a Disney trip", "ts": now})
    old_id = client.get(history_url).json()["conversation_id"]

    now += 3600
    announcement = "You've got three new insights — want me to read them?"
    listeners[0]({"role": "assistant", "source": "proactive", "content": announcement, "ts": now})
    state = client.get(history_url).json()
    assert state["conversation_id"] != old_id
    assert [event["content"] for event in state["events"]] == [announcement]
    assert old_id in {row["id"] for row in client.get("/conversations").json()["conversations"]}

    # Inside the timeout, announcements still join the live conversation.
    now += 600
    listeners[0]({"role": "assistant", "source": "proactive", "content": "Second check-in", "ts": now})
    state = client.get(history_url).json()
    assert state["conversation_id"] != old_id
    assert [event["content"] for event in state["events"]] == [announcement, "Second check-in"]


def test_titles_start_on_first_voice_query_and_revise_after_100_more_characters(tmp_path, monkeypatch):
    assistant, listeners = _assistant()
    started = threading.Event()
    release = threading.Event()
    stored = threading.Event()
    prompts = []

    def generate(messages):
        prompts.append(messages)
        if len(prompts) == 1:
            started.set()
            assert release.wait(5)
            return "Designing a Vegetable Garden"
        return "Designing and Irrigating a Vegetable Garden"

    write_title = ConversationStore.set_title

    def record_title(store, *args):
        changed = write_title(store, *args)
        stored.set()
        return changed

    assistant.generate_conversation_title = generate
    monkeypatch.setattr(ConversationStore, "set_title", record_title)
    config = str(tmp_path / "config.yml")
    client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=config,
    )))
    history_url = "/history?state=true"
    assert client.post("/conversations/new").status_code == 200
    first_id = client.get(history_url).json()["conversation_id"]

    def turn(content, source="text"):
        listeners[0]({"role": "user", "source": source, "content": content})
        listeners[0]({"role": "assistant", "source": source, "content": "A reply."})

    first_message = "Help me plan a vegetable garden."
    turn(first_message, source="voice")
    assert started.wait(3)
    try:
        assert client.get(history_url).json()["title"] == "New chat"
        assert client.post("/conversations/new").status_code == 200
        second_id = client.get(history_url).json()["conversation_id"]
        assert second_id != first_id
    finally:
        release.set()
    assert stored.wait(3)
    recent = client.get("/conversations").json()["conversations"]
    assert [(entry["id"], entry["title"]) for entry in recent] == [
        (first_id, "Designing a Vegetable Garden"), (second_id, "New chat"),
    ]
    assert client.get(history_url).json()["title"] == "New chat"
    assert prompts == [[first_message]]

    assert client.post(f"/conversations/{first_id}/load", json={"current": "archive"}).status_code == 200
    stored.clear()
    follow_up = "Please include drip irrigation, watering schedules, and ways to conserve water in the summer heat?!"
    assert len(follow_up) == 99
    turn(follow_up)
    assert client.get(history_url).json()["title"] == "Designing a Vegetable Garden"
    turn("?")
    assert stored.wait(3)
    assert prompts == [[first_message], [first_message, follow_up, "?"]]
    restarted, _ = _assistant()
    restarted_client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=restarted, config_path=config,
    )))
    assert restarted_client.get(history_url).json()["title"] == "Designing and Irrigating a Vegetable Garden"


def test_title_timeout_saves_a_title_from_the_first_message(tmp_path, monkeypatch):
    assistant, listeners = _assistant()
    stored = threading.Event()
    write_title = ConversationStore.set_title

    def generate(_messages):
        raise TimeoutError("The model did not finish")

    def record_title(store, *args):
        changed = write_title(store, *args)
        stored.set()
        return changed

    assistant.generate_conversation_title = generate
    monkeypatch.setattr(ConversationStore, "set_title", record_title)
    client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(tmp_path / "config.yml"),
    )))
    listeners[0]({"role": "user", "source": "text", "content": "  Compare\nsolar options  "})
    listeners[0]({"role": "assistant", "source": "text", "content": "Sure."})

    assert stored.wait(3)
    assert client.get("/history?state=true").json()["title"] == "Compare solar options"


def test_title_yields_to_foreground_without_taking_the_turn_lock(monkeypatch):
    from core import assistant as assistant_module

    assistant = assistant_module.Assistant.__new__(assistant_module.Assistant)
    assistant.slm_model = object()
    assistant.llm_enabled = True
    assistant._remote_llm_retry_blocked = lambda: False
    assistant.thinking_server_slots = 1
    assistant.models_ready = threading.Event()
    assistant.models_ready.set()
    assistant.satellites = {}
    assistant._turn_lock = threading.Lock()
    assistant._turn_arbiter = assistant_module.TurnArbiter()

    def generate(_model, *, generation_timeout, cancel_check, diagnostics, **_kwargs):
        assert generation_timeout == 15.0
        assert not cancel_check()
        assert assistant._turn_arbiter.try_acquire("dashboard-text")
        assert assistant._turn_lock.acquire(blocking=False)
        try:
            assert cancel_check()
        finally:
            assistant._turn_lock.release()
            assistant._turn_arbiter.release("dashboard-text")
        diagnostics["termination"] = "cancelled"
        return "Incomplete title"

    monkeypatch.setattr(assistant_module, "generate_slm", generate)
    assert assistant.generate_conversation_title(["Compare solar options"]) is None


def test_failed_transcript_write_is_visible_and_blocks_incomplete_save(tmp_path, monkeypatch):
    assistant, listeners = _assistant()
    client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(tmp_path / "config.yml"),
    )))
    monkeypatch.setattr(ConversationStore, "append", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")))
    listeners[0]({"role": "user", "source": "text", "content": "Not persisted", "ts": 1})
    assert client.get("/history").json()[0]["content"] == "Not persisted"
    assert client.get("/conversations/status").json() == {"persisted": False}
    assert client.post("/conversations").status_code == 503
    assert client.post("/conversations/new").status_code == 503
    assert client.get("/history?state=true").json()["events"][0]["content"] == "Not persisted"
    assert client.post("/reset").status_code == 200
    assert client.get("/conversations/status").json() == {"persisted": True}


def test_dashboard_has_no_idle_timeout_but_voice_still_does(monkeypatch):
    from core import assistant as assistant_module

    histories = {"dashboard-text": [{"role": "user", "content": "hello"}],
                 "kitchen": [{"role": "user", "content": "hello"}]}
    sessions = {name: SimpleNamespace(last_turn_end=1.0) for name in histories}
    assistant = SimpleNamespace(_history_for_id=histories.__getitem__, satellites=sessions, _laya_context={})
    monkeypatch.setattr(assistant_module.time, "monotonic", lambda: 5000.0)
    assistant_module.Assistant._maybe_reset_session(assistant, "dashboard-text")
    assistant_module.Assistant._maybe_reset_session(assistant, "kitchen")
    assert histories["dashboard-text"]
    assert not histories["kitchen"]


def test_snapshot_restores_satellite_context_with_voice_timeout(tmp_path, monkeypatch):
    from core import assistant as assistant_module

    assistant, listeners = _assistant()
    assistant._satellite_histories = {"kitchen": [{"role": "user", "content": "Turn on lamp"}]}
    assistant.satellites = {"kitchen": SimpleNamespace(last_turn_end=0.0)}
    assistant._history_for_id = lambda satellite_id: assistant._satellite_histories[satellite_id]
    client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(tmp_path / "config.yml"),
    )))
    listeners[0]({"role": "user", "source": "voice", "satellite_id": "kitchen", "content": "Turn on lamp", "ts": 1})
    listeners[0]({"role": "assistant", "source": "voice", "satellite_id": "kitchen", "content": "Lamp on", "ts": 2})
    identifier = client.post("/conversations").json()["id"]
    assistant._satellite_histories["kitchen"] = []
    monkeypatch.setattr(assistant_module.time, "monotonic", lambda: 1000.0)
    assert client.post(f"/conversations/{identifier}/load", json={"current": "clear"}).status_code == 200
    assert assistant._satellite_histories["kitchen"][0]["content"] == "Turn on lamp"
    monkeypatch.setattr(assistant_module.time, "monotonic", lambda: 2801.0)
    assistant_module.Assistant._maybe_reset_session(assistant, "kitchen")
    assert assistant._satellite_histories["kitchen"] == []


def test_clearing_chat_discards_voice_context_for_the_previous_chat(tmp_path):
    assistant, listeners = _assistant()
    assistant._satellite_histories = {
        "kitchen": [{"role": "user", "content": "Current voice conversation"}],
        "office": [{"role": "user", "content": "Separate conversation"}],
    }
    client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(tmp_path / "config.yml"),
    )))
    listeners[0]({"role": "user", "source": "voice", "satellite_id": "kitchen", "content": "Hello", "ts": 1})
    assert client.post("/reset").status_code == 200
    assert assistant._satellite_histories == {}


def test_tools_and_late_research_results_are_bound_to_the_originating_chat(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from core import thinking_reports
    from core.assistant import Assistant
    from core.background_jobs import BackgroundJob, JobSnapshot, JobStatus
    from core.satellite_context import current_conversation_id
    from tools import notes_storage, thinking

    monkeypatch.setattr("core.assistant.AudioCapture", MagicMock())
    monkeypatch.setattr(thinking_reports.notes_root, "get_notes_root", lambda: tmp_path / "vault")
    monkeypatch.setattr(thinking_reports.notes, "_after_write", lambda _: None)
    config = str(tmp_path / "config.yml")
    settings = {"task_ledger_path": tmp_path / "jobs.json"}
    assistant = Assistant(wakeword="hey atticus", thinking=settings)
    assistant.thinking_jobs._admission_check = lambda: False
    legacy = BackgroundJob("legacy", JobSnapshot(
        "Old dashboard job", origin_satellite_id="dashboard-text", origin_source="conversation",
    ), status=JobStatus.FAILED)
    assistant.thinking_jobs._jobs[legacy.id] = legacy
    assistant.models_ready.set()
    assistant.replan_stall_cache = []
    assistant._generate_with_context_recovery = MagicMock(side_effect=[
        '{"reply": "Research request."}',
        """{"reply": "I don't have a favourite colour."}""",
        """{"reply": "I don't experience personal preferences."}""",
    ])
    monkeypatch.setattr(thinking, "get_current_assistant", lambda: assistant)
    client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=config,
    )))
    history_url = "/history?state=true"
    first_id = client.get(history_url).json()["conversation_id"]
    assert client.post("/chat", json={"text": "Give me a deep analysis on the next Formula 1 race"}).status_code == 200
    active = client.get("/status").json()["thinking_job"]
    status_url = f"/thinking/{active['id']}"
    assert active["origin_conversation_id"] == first_id
    assert "Formula 1" in client.post("/chat", json={"text": "Why not?"}).json()["answer"]
    assert any(event["role"] == "agent" and event["kind"] == "step"
               and event["conversation_id"] == first_id for event in client.get(history_url).json()["events"])

    assert client.post("/conversations/new").status_code == 200
    second_id = client.get(history_url).json()["conversation_id"]
    assert second_id != first_id
    assert client.post("/chat", json={"text": "What is your favourite colour?"}).status_code == 200
    assert client.post("/chat", json={"text": "Why not?"}).json()["answer"] == "I don't experience personal preferences."
    assert client.get("/status").json()["thinking_job"] is None
    assert client.get(status_url).status_code == 404
    assert client.get("/thinking/legacy").status_code == 404
    assert client.post(f"{status_url}/cancel").status_code == 404
    assert assistant.thinking_jobs.jobs_for_thread(conversation_id=second_id) == []

    job = assistant.thinking_jobs.jobs_for_thread(conversation_id=first_id)[0]
    job.summary = "# Race preview\n\n## Summary\n\nThe real report."
    job.note_id = thinking_reports.save_report(job)
    job.status = JobStatus.READY
    assistant.thinking_jobs._notify(job)
    assert all(event["conversation_id"] == second_id for event in client.get(history_url).json()["events"])
    assert not any(entry.get("name") == "deep_think" for entry in assistant._history)
    monkeypatch.setattr(notes_storage, "get_current_assistant", lambda: assistant)
    token = current_conversation_id.set(second_id)
    try:
        assert list(notes_storage.iter_notes()) == []
    finally:
        current_conversation_id.reset(token)

    restarted = Assistant(wakeword="hey atticus", thinking=settings)
    restarted_client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=restarted, config_path=config,
    )))
    assert restarted_client.get(history_url).json()["conversation_id"] == second_id
    assert restarted_client.get(status_url).status_code == 404
    assert restarted_client.post(f"/conversations/{first_id}/load", json={"current": "archive"}).status_code == 200
    assert restarted_client.get(status_url).json()["status"] == "READY"
    archived_events = restarted_client.get(history_url).json()["events"]
    assert all(event["conversation_id"] == first_id for event in archived_events)
    assert any((event.get("artifact") or {}).get("report_url") == f"/reports/{job.note_id}" for event in archived_events)
    monkeypatch.setattr(notes_storage, "get_current_assistant", lambda: restarted)
    token = current_conversation_id.set(first_id)
    try:
        assert list(notes_storage.iter_notes()) == [thinking_reports.report_path(job.note_id)]
    finally:
        current_conversation_id.reset(token)


def test_agent_uses_chat_bubbles_and_research_failure_as_context(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from core.assistant import Assistant
    from core.background_jobs import BackgroundJob, JobSnapshot, JobStatus

    monkeypatch.setattr("core.assistant.AudioCapture", MagicMock())
    assistant = Assistant(wakeword="hey atticus")
    assistant.models_ready.set()
    assistant.llm_enabled = True
    assistant.replan_stall_cache = []
    assistant._generate_with_context_recovery = MagicMock(return_value='{"reply":"I can explain."}')
    client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(tmp_path / "config.yml"),
    )))
    history_url = "/history?state=true"
    chat_id = client.get(history_url).json()["conversation_id"]
    assistant._emit_turn_event("user", "Please investigate the solar options.", "voice")
    assistant._emit_turn_event("assistant", "I’ll look into solar models.", "voice")

    job = BackgroundJob(
        "abc12345", JobSnapshot("Compare solar options", origin_source="conversation", origin_conversation_id=chat_id),
        status=JobStatus.FAILED, stage="Analysing evidence", error="Review: the model request timed out.",
    )
    assistant.thinking_jobs._jobs[job.id] = job
    assistant._on_thinking_job_status(job)
    status_reply = client.post("/chat", json={"text": "What happened?"}).json()["answer"]
    assert "timed out" in status_reply
    assistant._generate_with_context_recovery.assert_not_called()
    assistant._history.append({"role": "assistant", "content": "Unpublished draft."})

    question = "Could you clarify your last message?"
    assert client.post("/chat", json={"text": question}).json()["answer"] == "I can explain."
    messages = assistant._generate_with_context_recovery.call_args.kwargs["history"]
    contents = [message["content"] for message in messages]
    assert "Please investigate the solar options." in contents
    assert "I’ll look into solar models." in contents
    assert "I couldn't complete that report." in contents
    assert any("Research job failed:" in item and "timed out" in item for item in contents)
    assert status_reply in contents
    assert contents.count(question) == 1
    assert "Unpublished draft." not in contents

    assert client.post("/conversations/new").status_code == 200
    assert client.post("/chat", json={"text": question}).status_code == 200
    assert assistant._generate_with_context_recovery.call_args.kwargs["history"] == [
        {"role": "user", "content": question},
    ]

    assert client.post(f"/conversations/{chat_id}/load", json={"current": "archive"}).status_code == 200
    assert client.post("/chat", json={"text": "Hello"}).status_code == 200
    request = assistant._generate_with_context_recovery.call_args.kwargs
    assert "Available tools:" not in request["system_prompt"]
    assert any(message["content"] == status_reply for message in request["history"])


def test_undo_last_turn_trims_transcript_context_and_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr("server.conversations.embed", lambda texts, query=False: np.array(
        [[1.0, 0.0] if "first" in text.lower() else [0.0, 1.0] for text in texts], dtype=np.float32
    ))
    assistant, listeners = _assistant()
    config = str(tmp_path / "config.yml")
    client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=config,
    )))
    history_url = "/history?state=true"
    listeners[0]({"role": "user", "source": "text", "content": "First", "ts": 1})
    listeners[0]({"role": "assistant", "source": "text", "content": "Hi", "ts": 2})
    listeners[0]({"role": "user", "source": "text", "content": "Second", "ts": 3})
    listeners[0]({"role": "assistant", "source": "text", "content": "Oops", "ts": 4})
    assistant._history[:] = [
        {"role": "user", "content": "First"}, {"role": "assistant", "content": "Hi"},
        {"role": "user", "content": "Second"}, {"role": "assistant", "content": "Oops"},
    ]
    assert client.get(history_url).json()["events"][-1]["content"] == "Oops"

    undo = client.post("/undo")
    assert undo.status_code == 200
    # The reverted message's text goes back to the composer for editing.
    assert undo.json()["text"] == "Second"
    state = client.get(history_url).json()
    assert [event["content"] for event in state["events"]] == ["First", "Hi"]
    assert state["revision"] == undo.json()["revision"]
    # The live working context lost the undone exchange...
    assert assistant._history == [
        {"role": "user", "content": "First"}, {"role": "assistant", "content": "Hi"},
    ]
    # ...and so did the transcript and saved context across a restart.
    other, _ = _assistant()
    restart = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=other, config_path=config,
    )))
    assert [event["content"] for event in restart.get(history_url).json()["events"]] == ["First", "Hi"]
    assert other._history == assistant._history
    # Search no longer finds the undone exchange.
    assert client.post("/conversations/search", json={"query": "Oops"}).json()["conversations"] == []
    matches = client.post("/conversations/search", json={"query": "First"}).json()["conversations"]
    assert [item["id"] for item in matches] == [state["conversation_id"]]


def test_undo_without_a_user_turn_or_during_a_turn_is_rejected(tmp_path):
    assistant, listeners = _assistant()
    client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(tmp_path / "config.yml"),
    )))
    assert client.post("/undo").status_code == 404
    listeners[0]({"role": "assistant", "source": "text", "content": "Hello", "ts": 1})
    assert client.post("/undo").status_code == 404  # no user turn to roll back
    listeners[0]({"role": "user", "source": "text", "content": "Hi", "ts": 2})
    assistant._turn_lock.acquire()
    try:
        assert client.post("/undo").status_code == 409
    finally:
        assistant._turn_lock.release()
    assert client.post("/undo").status_code == 200


def test_undo_of_the_only_exchange_starts_a_fresh_chat(tmp_path):
    assistant, listeners = _assistant()
    config = str(tmp_path / "config.yml")
    client = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=config,
    )))
    history_url = "/history?state=true"
    old_id = client.get(history_url).json()["conversation_id"]
    listeners[0]({"role": "user", "source": "text", "content": "Hi", "ts": 1})
    listeners[0]({"role": "assistant", "source": "text", "content": "Hello", "ts": 2})
    undo = client.post("/undo")
    assert undo.status_code == 200
    # Even the reset path hands the text back so the question can be re-asked.
    assert undo.json()["text"] == "Hi"
    state = client.get(history_url).json()
    assert state["events"] == []
    assert state["active_id"] is None
    assert state["conversation_id"] != old_id
    assert client.get("/conversations").json()["conversations"] == []
    other, _ = _assistant()
    restart = TestClient(create_app(context=AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=other, config_path=config,
    )))
    assert restart.get(history_url).json()["events"] == []
