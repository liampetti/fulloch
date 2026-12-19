"""Practice sessions use a separate, tool-free path and durable task state."""

import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core.asr import stream_generator
from core.assistant import Assistant, ConversationModeUnavailable
from core.language_learning import PHRASEBOOK, learning_phrases, tutor_reply, tutor_speech
from core.learning_languages import LANGUAGES
from core.learning_stickers import SCENARIOS
from core.satellite import SatelliteSession
from core.tts_session import TtsSession
from server.auth import SESSION_COOKIE
from server.dashboard import create_app
from server.lifecycle import READY, AppContext, Lifecycle

OWNER = {"X-Fulloch-Tab": "a" * 32}
OTHER = {"X-Fulloch-Tab": "b" * 32}
SETTINGS = {"primary": "en", "target": "de", "level": "beginner", "correction": "requested"}


def dashboard(tmp_path, monkeypatch, generate, *, password=False, opt_in=True):
    monkeypatch.setattr("core.assistant.AudioCapture", MagicMock())
    config_path = tmp_path / "config.yml"
    if opt_in and not config_path.exists():
        config_path.write_text("language_learning:\n  enabled: true\n")
    assistant = Assistant(wakeword="hey atticus")
    assistant.llm_enabled = True
    assistant.slm_model = SimpleNamespace(_fulloch_remote=True, generate=generate)
    assistant.handle_text_turn = MagicMock(return_value="Ordinary reply")
    context = AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(config_path),
    )
    if password:
        context.dashboard_password_hash = "configured"
        context.sessions["trusted"] = 1
    client = TestClient(create_app(context=context))
    if password:
        client.cookies.set(SESSION_COOKIE, "trusted")
    return client, assistant


def tutor_response(**kwargs):
    text = kwargs["user_prompt"]
    assert "You have no tools" in kwargs["system_prompt"]
    if text == "Explain that":
        return json.dumps({"outcome": "clarification", "guidance": "It means hello.", "practice": ""})
    if text == "Guten Tag":
        return json.dumps({"outcome": "success", "guidance": "Good—repeat this morning greeting.",
                           "practice": "Guten Morgen! (Good morning!)"})
    return json.dumps({"outcome": "retry", "guidance": "Try saying the greeting.", "practice": ""})


def start(client, **settings):
    response = client.post("/learn/start", json={**SETTINGS, **settings}, headers=OWNER)
    assert response.status_code == 200, response.text
    return response.json()["session"]


def turn(client, session, **kwargs):
    return client.post("/learn/turn", headers=OWNER, json={"session": session, **kwargs})


def test_stickers_are_saved_only_on_success_and_never_recelebrated(tmp_path, monkeypatch):
    client, _ = dashboard(tmp_path, monkeypatch, tutor_response)
    session = start(client)
    book = "/learn/stickers?target=de"
    goal = {"target": "de", "sticker": "sprout"}
    assert client.get(book, headers=OTHER).status_code == 409
    assert client.post("/learn/goal", headers=OTHER, json=goal).status_code == 409
    assert client.post("/learn/goal", headers=OWNER, json=goal).is_success
    for text in ("", "wrong", "Explain that"):
        assert turn(client, session, text=text).is_success
    assert client.get(book, headers=OWNER).json()["count"] == 0
    assert turn(client, session, text="Guten Tag", turn_number=3).is_success
    assert turn(client, session, text="Guten Tag", turn_number=3).status_code == 409
    status = client.get("/status", headers=OWNER).json()
    lesson = status["learning"]
    assert {s["id"] for s in lesson["unlocks"]} == {"fulloch-headset", "turtle"}
    assert lesson["stickers"]["goal"]["id"] == "sprout"
    assert lesson["stickers"]["goal"]["current"] == 1
    data = client.get(book, headers=OWNER).json()
    assert len(data["items"]) == data["total"] == 64
    assert data["count"] == 2
    assert client.get(data["items"][0]["asset"]).headers["content-type"] == "image/webp"
    assert client.post("/learn/goal", headers=OWNER, json={**goal, "sticker": "turtle"}).status_code == 422
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success
    client, _ = dashboard(tmp_path, monkeypatch, tutor_response)
    path = f"/conversations/{status['conversation_id']}/load"
    assert client.post(path, json={"current": "archive"}, headers=OWNER).is_success
    resumed = client.get("/status", headers=OWNER).json()["learning"]
    assert not resumed["unlocks"] and resumed["stickers"] == lesson["stickers"]
    assert client.post("/learn/stop", headers=OWNER, json={"session": resumed["session"]}).is_success
    session = start(client)
    assert turn(client, session).is_success
    assert turn(client, session, text="Guten Tag").is_success
    assert client.get("/status", headers=OWNER).json()["learning"]["stickers"]["goal"]["current"] == 2
    assert client.get("/learn/stickers?target=fr", headers=OWNER).json()["count"] == 0
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success


def test_new_lesson_opens_with_missed_phrase_in_current_primary_language(tmp_path, monkeypatch):
    client, _ = dashboard(tmp_path, monkeypatch, tutor_response)
    session = start(client)
    assert turn(client, session).is_success
    for text in ("Guten Tag", "wrong", "wrong", "wrong"):
        assert turn(client, session, text=text).is_success
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success
    session = start(client, primary="fr")
    assert turn(client, session).is_success
    guidance, task = client.get("/history").json()
    assert task["content"] == "Guten Morgen!" and "Bonjour" in guidance["content"]
    state = client.get("/status", headers=OWNER).json()["learning"]
    assert state["completed"] == 0 and state["stickers"]["count"] == 1 and not state["unlocks"]
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success


@pytest.mark.parametrize(("target", "scene", "opening"), [
    ("de", "hotel", "Hotel"), ("fr", "train", "gare"), ("en", "bakery", "bakery"),
])
def test_roleplay_scenario_credit_stops_at_topic_change(tmp_path, monkeypatch, target, scene, opening):
    def model(**kwargs):
        outcome = "topic_change" if kwargs["user_prompt"] == "switch" else "success"
        return json.dumps({"outcome": outcome, "guidance": "", "practice": "And then?"})

    client, _ = dashboard(tmp_path, monkeypatch, model)
    for skip in (True, False):
        session = start(client, target=target, level="intermediate", scenario=scene)
        assert turn(client, session).is_success
        assert opening in client.get("/history").json()[-1]["content"]
        for text in (["one", "two", "switch", "other"] if skip else ["three"]):
            assert turn(client, session, text=text).is_success
        items = client.get(f"/learn/stickers?target={target}", headers=OWNER).json()["items"]
        award = next(s for s in items if s["id"] == scene)
        assert award["current"] == (2 if skip else 3)
        assert bool(award["earned"]) is not skip
        assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success


def test_learn_opt_in_and_read_only_history_when_disabled(tmp_path, monkeypatch):
    client, _ = dashboard(tmp_path, monkeypatch, tutor_response, opt_in=False)
    assert client.get("/status", headers=OWNER).json()["learn_enabled"] is False
    assert client.post("/learn/start", headers=OWNER, json=SETTINGS).status_code == 403
    assert turn(client, "inactive").status_code == 403
    assert client.get("/status", headers=OTHER).json()["exclusive"] is None

    def configure(client, enabled):
        response = client.put("/config", json={"updates": {"language_learning.enabled": enabled}})
        assert response.is_success and response.json()["restart_required"]

    configure(client, True)
    assert client.get("/status", headers=OWNER).json()["learn_enabled"] is False
    enabled, _ = dashboard(tmp_path, monkeypatch, tutor_response)
    assert enabled.get("/status", headers=OWNER).json()["learn_enabled"] is True
    session = start(enabled)
    assert turn(enabled, session).is_success
    assert turn(enabled, session, text="Guten Tag").is_success
    transcript = enabled.get("/history").json()
    chat_id = enabled.get("/status", headers=OWNER).json()["conversation_id"]
    path = f"/conversations/{chat_id}/load"
    assert enabled.post("/conversations/new", headers=OWNER).is_success
    configure(enabled, False)

    disabled, _ = dashboard(tmp_path, monkeypatch, tutor_response)
    assert disabled.post(path, json={"current": "archive"}, headers=OWNER).is_success
    status = disabled.get("/status", headers=OWNER).json()
    assert status["learn_enabled"] is False and status["exclusive"] is None
    state = status["learning"]
    assert (state["session"], state["voice"], state["completed"], state["task"]) == (
        None, False, 1, "Guten Morgen!",
    )
    assert disabled.get("/history").json() == transcript
    assert turn(disabled, session, text="Guten Morgen!").status_code == 403
    assert disabled.post("/conversations/new", headers=OWNER).is_success
    assert disabled.post("/chat", headers=OWNER, json={"text": "Hello"}).is_success

    configure(disabled, True)
    reenabled, _ = dashboard(tmp_path, monkeypatch, tutor_response)
    assert reenabled.post(path, json={"current": "archive"}, headers=OWNER).is_success
    state = reenabled.get("/status", headers=OWNER).json()["learning"]
    assert state["session"] and state["session"] != session and state["completed"] == 1
    assert reenabled.post("/learn/stop", headers=OWNER, json={"session": state["session"]}).json()["ok"]


def test_practice_progress_resume_and_isolation(tmp_path, monkeypatch):
    client, assistant = dashboard(tmp_path, monkeypatch, tutor_response)
    assistant.satellites["kitchen"] = SatelliteSession(id="kitchen", chunk_q=queue.Queue())
    session = start(client)
    assert "kitchen" not in assistant.satellites
    assert not client.get("/status", headers=OTHER).json()["exclusive"]["own"]
    assert client.post("/conversations/new", headers=OTHER).status_code == 409
    assert client.post("/stop", headers=OTHER).status_code == 409
    assert not client.post("/learn/stop", json={"session": session}, headers=OTHER).json()["ok"]
    assert client.post("/chat", json={"text": "Turn off the lights"}, headers=OWNER).status_code == 409
    assert turn(client, session).status_code == 200
    assert turn(client, session, text="Explain that").status_code == 200
    state = client.get("/status", headers=OWNER).json()["learning"]
    assert (state["completed"], state["task"]) == (0, "Guten Tag!")
    assert turn(client, session, text="Turn off the lights").status_code == 200
    assistant.handle_text_turn.assert_not_called()
    assert turn(client, session, text="Guten Tag").status_code == 200
    item = client.get("/conversations").json()["conversations"][0]
    assert item["learning"] and item["title"] == "German practice"
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).json()["ok"]
    assert client.get("/status", headers=OTHER).json()["exclusive"] is None

    restarted, assistant = dashboard(tmp_path, monkeypatch, tutor_response)
    path = f"/conversations/{item['id']}/load"
    assert restarted.post(path, json={"current": "archive"}, headers=OWNER).status_code == 200
    state = restarted.get("/status", headers=OWNER).json()["learning"]
    assert state["session"] != session
    assert (state["completed"], state["task"]) == (1, "Guten Morgen!")
    transcript = restarted.get("/history").json()
    assert len(transcript) == 11
    assert [event["language"] for event in transcript if event["role"] == "assistant"] == ["en", "de"] * 4
    assert transcript[4]["content"] == transcript[7]["content"] == "Guten Tag!"
    assert all(previous["ts"] < current["ts"] for previous, current in zip(transcript, transcript[1:], strict=False))
    assert assistant._history == []
    assert turn(restarted, session, text="Stale answer").status_code == 409
    assert restarted.post("/conversations/new", headers=OWNER).status_code == 200
    assert restarted.post("/chat", json={"text": "Hello"}, headers=OTHER).status_code == 200


def test_cancelled_turn_cannot_save_after_switch(tmp_path, monkeypatch):
    generating = threading.Event()
    finish = threading.Event()

    def model(**kwargs):
        generating.set()
        assert finish.wait(5)
        return tutor_response(**kwargs)

    client, _ = dashboard(tmp_path, monkeypatch, model)
    session = start(client)
    assert turn(client, session).status_code == 200
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(turn, client, session, text="Ich heiße Alex")
        try:
            assert generating.wait(5)
            assert client.post("/conversations/new", headers=OWNER).status_code == 200
        finally:
            finish.set()
        assert not future.result(timeout=5).json()["ok"]
    item = next(item for item in client.get("/conversations").json()["conversations"] if item.get("learning"))
    assert client.post(f"/conversations/{item['id']}/load", json={"current": "archive"}, headers=OWNER).is_success
    assert client.get("/status", headers=OWNER).json()["learning"]["completed"] == 0
    assert len(client.get("/history").json()) == 2
    assert client.post("/conversations/new", headers=OWNER).is_success


@pytest.mark.parametrize(("asr", "tts", "languages", "inline_example"), [
    ("qwen", "qwen", ["English", "German", "English", "German"], "'Wie geht es dir?'"),
    ("orukeet", "pocket-tts-pytorch", ["en", "de", "en", "de"], "wie geht es dir"),
])
def test_voice_turn_uses_transcript_and_language_specific_reply(
    tmp_path, monkeypatch, asr, tts, languages, inline_example,
):
    def model(**kwargs):
        assert kwargs["user_prompt"] == "How do I say how are you in German?"
        assert "The input is a voice transcript" in kwargs["system_prompt"]
        assert "Each field is spoken separately" in kwargs["system_prompt"]
        return json.dumps({
            "outcome": "translation",
            "guidance": f"How are you in German is {inline_example}",
            "practice": "Wie geht es dir? (How are you?)",
        })

    client, assistant = dashboard(tmp_path, monkeypatch, model)
    assistant._models["asr"]["backend"] = asr
    assistant.asr_pipe = object()
    assistant.audio_capture.mic_globally_enabled = True
    assistant._tts_backend = tts
    spoken = []
    spoken_text = []
    clarified = threading.Event()

    def speech(text, prompt, *, session, sink, on_first_audio, tts_active_event, language, **options):
        spoken.append(language)
        spoken_text.append(text)
        if tts == "pocket-tts-pytorch":
            assert options["strict_language"]
        on_first_audio()
        sink.put(("start", 24000))
        sink.put((np.zeros(240, dtype=np.float32), None))
        sink.put(("end",))
        if len(spoken) == 4:
            clarified.set()
        return time.monotonic()

    assistant._tts_module = SimpleNamespace(
        speak_stream=speech, force_cancel_playback=MagicMock(), prepare_languages=MagicMock(),
    )
    session = start(client)
    if tts == "pocket-tts-pytorch":
        assistant._tts_module.prepare_languages.assert_called_once_with("en", "de")
    with pytest.raises(ConversationModeUnavailable):
        assistant.connect_satellite("learn:intruder", learning_session=session, browser_tab=OTHER["X-Fulloch-Tab"])
    sat_id = "learn:owner"
    assistant.connect_satellite(sat_id, learning_session=session, browser_tab=OWNER["X-Fulloch-Tab"])
    assistant.set_satellite_sink(sat_id, queue.Queue())
    sat = assistant.satellites[sat_id]
    assert sat.conversation_mode
    assert turn(client, session).is_success
    assistant.route_learning_transcript(sat, "How do I say how are you in German?", time.monotonic(), 1)
    assert clarified.wait(3)
    assert spoken == languages
    transcript = client.get("/history").json()
    assert [(item["content"], item["language"]) for item in transcript[:2]] == [
        ("Meaning: Good afternoon! Listen and repeat.", "en"), ("Guten Tag!", "de"),
    ]
    assert transcript[2]["content"] == "How do I say how are you in German?"
    assert transcript[2]["input_mode"] == "voice"
    assert [(item["content"], item["language"]) for item in transcript[-2:]] == [
        ("How are you in German is", "en"), ("Wie geht es dir?", "de"),
    ]
    assert spoken_text[-2:] == ["How are you in German is", "Wie geht es dir?"]
    state = client.get("/status", headers=OWNER).json()["learning"]
    assert (state["completed"], state["task"]) == (0, "Guten Tag!")
    saved = client.get("/learn/sessions", headers=OWNER).json()
    assert saved["next_offset"] is None and len(saved["lessons"]) == 1
    lesson = saved["lessons"][0]
    assert lesson["settings"] == SETTINGS
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success
    assert client.post(f"/conversations/{lesson['id']}/load", headers=OWNER, json={"current": "archive"}).is_success
    session = client.get("/status", headers=OWNER).json()["learning"]["session"]
    assistant.connect_satellite(sat_id, learning_session=session, browser_tab=OWNER["X-Fulloch-Tab"])
    assistant.set_satellite_sink(sat_id, queue.Queue())
    assert turn(client, session, resume=True, turn_number=1).status_code == 409
    assert turn(client, session, resume=True, turn_number=2).is_success
    assert spoken == [*languages, *languages[-2:]]
    assert spoken_text[-2:] == spoken_text[2:4]
    assert client.get("/history").json() == transcript
    assert client.get("/status", headers=OWNER).json()["learning"]["turn_number"] == 2
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success


def test_pocket_tutor_keeps_both_sentences_when_next_bubble_hits_full_queue(monkeypatch):
    import core.tts_pocket as pocket

    delivered = []

    class PacedQueue(queue.Queue):
        def put(self, item, block=True, timeout=None):
            # Simulate a slow browser taking a frame only when the producer waits.
            if block and self.full():
                delivered.append(self.get_nowait())
            super().put(item, block, timeout)

    phrases = ["Meaning: Good morning!", "Listen and repeat.", "Guten Morgen!"]

    def stream(fragment, voice, model):
        yield np.array([phrases.index(fragment)], dtype=np.float32)

    monkeypatch.setattr(pocket, "_stream", stream)
    monkeypatch.setattr(pocket, "_select_job_model", lambda job: (None, job.voice_state))
    monkeypatch.setattr(pocket, "wait_for_speech_languages", lambda codes, timeout: True)
    assistant = SimpleNamespace(_tts_backend="pocket-tts-pytorch", _tts_module=pocket, voice_clone_prompt=object())
    sat = SatelliteSession(id="learn:owner", tts_sink=PacedQueue(maxsize=2))
    parts = [("Meaning: Good morning! Listen and repeat.", "en"), ("Guten Morgen!", "de")]
    assert tutor_speech(assistant, sat, parts, TtsSession())
    while not sat.tts_sink.empty():
        delivered.append(sat.tts_sink.get_nowait())
    assert [x if isinstance(x, str) else phrases[int(x[0])] for x, *_ in delivered] == [
        "start", phrases[0], phrases[1], "end", "start", phrases[2], "end",
    ]


def test_learning_disconnect_while_voice_loads_stops_playback_but_keeps_task(tmp_path, monkeypatch):
    client, assistant = dashboard(tmp_path, monkeypatch, tutor_response)
    sat_id = "learn:owner"
    assistant._tts_backend = "pocket-tts-pytorch"
    assistant._tts_module = MagicMock()
    assistant._tts_module.wait_for_speech_languages.side_effect = (
        lambda codes, timeout: assistant.disconnect_satellite(sat_id)
    )
    session = start(client)
    assistant.connect_satellite(sat_id, learning_session=session, browser_tab=OWNER["X-Fulloch-Tab"])
    assistant.set_satellite_sink(sat_id, queue.Queue(maxsize=2))
    assert turn(client, session).json()["ok"] is False
    assistant._tts_module.speak_stream.assert_not_called()
    assert turn(client, session, text="Guten Tag").json()["ok"] is True


def test_tutor_speech_waits_for_pending_language_before_strict_synthesis(tmp_path, monkeypatch):
    """A first lesson must not drop its second bubble while the target voice downloads."""
    client, assistant = dashboard(tmp_path, monkeypatch, tutor_response)
    assistant._tts_backend = "pocket-tts-pytorch"
    waited = []

    def wait(codes, timeout):
        waited.append((set(codes), timeout))
        return True

    def speech(text, prompt, *, session, sink, on_first_audio, tts_active_event, language, **options):
        on_first_audio()
        sink.put(("start", 24000))
        sink.put((np.zeros(240, dtype=np.float32), None))
        sink.put(("end",))
        return time.monotonic()

    assistant._tts_module = SimpleNamespace(
        speak_stream=speech, force_cancel_playback=MagicMock(),
        wait_for_speech_languages=wait,
    )
    sat = SatelliteSession(id="learn:owner", tts_sink=queue.Queue(maxsize=8))
    assert tutor_speech(assistant, sat,
                        [("Listen and repeat.", "en"), ("Guten Tag!", "de")],
                        TtsSession()) is True
    assert waited == [({"en", "de"}, 4.0)]


def test_wait_for_speech_languages_polls_download_and_gives_up(monkeypatch):
    """The pre-speech wait succeeds when a voice arrives and fails fast otherwise."""
    import core.tts_pocket as pocket

    monkeypatch.setattr(pocket, "_default_language", "english")
    monkeypatch.setattr(pocket, "_load_options", {})
    monkeypatch.setattr(pocket, "_language_model",
                        lambda code: {"en": "english", "de": "german"}[code])
    failures = {}
    monkeypatch.setattr(pocket, "_download_failures", failures)
    requests = []
    monkeypatch.setattr(pocket, "_request_language_download",
                        lambda language, *, enqueue=False: requests.append(language))
    polls = {"german": 0}

    def weights_cached(language):
        if language == "german":
            polls["german"] += 1
            return polls["german"] >= 3
        return True

    monkeypatch.setattr(pocket, "_weights_cached", weights_cached)

    # The default language is always ready and needs no download.
    assert pocket.wait_for_speech_languages(["en"], timeout=0.1) is True
    assert requests == []

    # A pending German voice becomes ready once its weights land.
    assert pocket.wait_for_speech_languages(["de"], timeout=2) is True
    assert polls["german"] == 3
    assert requests == ["german"] * 2  # requested while uncached, not after

    # A recently failed download will not retry inside the wait: give up at once
    # so the caller can surface the partial-speech notice instead of stalling.
    polls["german"] = 0
    failures["german"] = time.monotonic()
    started = time.monotonic()
    assert pocket.wait_for_speech_languages(["de"], timeout=5) is False
    assert time.monotonic() - started < 1

    # Never cached within the timeout: report the timeout, not a hang.
    failures.clear()
    monkeypatch.setattr(pocket, "_weights_cached", lambda language: language == "english")
    started = time.monotonic()
    assert pocket.wait_for_speech_languages(["de"], timeout=0.1) is False
    assert time.monotonic() - started < 1.5


@pytest.mark.parametrize(("backend", "expected_options"), [
    ("qwen", {}),
    ("pocket-tts-pytorch", {"strict_language": True}),
])
def test_speak_learning_replays_one_bubble_in_its_language(
    tmp_path, monkeypatch, backend, expected_options,
):
    client, assistant = dashboard(tmp_path, monkeypatch, tutor_response)
    assistant._tts_backend = backend
    spoken = []

    def speech(text, prompt, *, session, sink, on_first_audio, tts_active_event, language, **options):
        spoken.append((text, language, options))
        on_first_audio()
        sink.put(("start", 24000))
        sink.put((np.zeros(240, dtype=np.float32), None))
        sink.put(("end",))
        return time.monotonic() + 0.25

    # activate_learning() prepares voices through the backend module, so the
    # stub must exist before the session starts.
    assistant._tts_module = SimpleNamespace(
        speak_stream=speech, force_cancel_playback=MagicMock(), prepare_languages=MagicMock(),
    )
    session = start(client)
    sat_id = "learn:owner"
    assistant.connect_satellite(sat_id, learning_session=session, browser_tab=OWNER["X-Fulloch-Tab"])
    assistant.set_satellite_sink(sat_id, queue.Queue())
    sat = assistant.satellites[sat_id]
    assert assistant.speak_learning("Guten Morgen!", "de", sat_id) is True
    assert spoken == [("Guten Morgen!", "German" if backend == "qwen" else "de", expected_options)]
    # The replay registers like tutor speech so echo screening and the idle
    # timer see it, and the satellite returns to idle afterwards.
    assert sat.last_spoken_text == "guten morgen!"
    assert sat.last_turn_end > time.monotonic() + 0.1
    assert sat.active_session is None

    # Guards: non-learning satellites, unknown ids, and backends without
    # per-language synthesis never play.
    assistant.satellites["plain"] = SatelliteSession(id="plain", tts_sink=queue.Queue())
    assert assistant.speak_learning("Hello", "en", "plain") is False
    assert assistant.speak_learning("Hello", "en", "nowhere") is False
    assistant._tts_backend = "pocket-tts-onnx"
    assert assistant.speak_learning("Guten Morgen!", "de", sat_id) is False
    assert len(spoken) == 1


def test_learn_replay_endpoint_speaks_bubble_in_its_language(tmp_path, monkeypatch):
    client, assistant = dashboard(tmp_path, monkeypatch, tutor_response)
    assistant._tts_backend = "qwen"
    session = start(client)
    sat_id = "learn:owner"
    assistant.connect_satellite(sat_id, learning_session=session, browser_tab=OWNER["X-Fulloch-Tab"])
    body = {"session": session, "text": "Guten Morgen!", "language": "de"}

    # Without a connected voice stream there is no audio path to replay into.
    assert client.post("/learn/replay", headers=OWNER, json=body).status_code == 409
    assistant.set_satellite_sink(sat_id, queue.Queue())

    calls = []
    played = threading.Event()

    def record(text, language, satellite_id):
        calls.append((text, language, satellite_id))
        played.set()
        return True

    assistant.speak_learning = record
    response = client.post("/learn/replay", headers=OWNER, json=body)
    assert response.status_code == 200 and response.json()["ok"]
    assert played.wait(3)
    assert calls == [("Guten Morgen!", "de", sat_id)]

    # Another tab cannot replay this lesson, an ended/unknown session is gone,
    # and only supported languages can be replayed.
    assert client.post("/learn/replay", headers=OTHER, json=body).status_code == 409
    assert client.post("/learn/replay", headers=OWNER, json={**body, "session": "missing"}).status_code == 409
    assert client.post("/learn/replay", headers=OWNER, json={**body, "language": "xx"}).status_code == 400
    assert client.post("/learn/replay", headers=OWNER, json={**body, "language": "nl"}).status_code == 400
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).json()["ok"]
    assert client.post("/learn/replay", headers=OWNER, json=body).status_code == 409


def test_proactive_speech_during_lesson_is_saved_as_text(tmp_path, monkeypatch):
    """A lesson owns the voice; announcements must survive as readable text."""
    client, assistant = dashboard(tmp_path, monkeypatch, tutor_response)
    start(client)
    # Nothing may be spoken while the lesson owns the voice.
    assistant.speak_stream = MagicMock(side_effect=AssertionError("no speech during a lesson"))
    from core.satellite_context import current_conversation_id

    # A reminder-style announcement (no target conversation) is recorded...
    assistant.speak_proactive("Reminder: take the pasta out")
    # ...and a report for a conversation that no longer exists lands in the
    # lesson too, instead of vanishing with its conversation.
    token = current_conversation_id.set("deleted-conversation")
    try:
        assistant.speak_proactive("Deep-think report is ready")
    finally:
        current_conversation_id.reset(token)
    # emit_event=False means the caller already recorded the event itself.
    assistant.speak_proactive("Silent duplicate", emit_event=False)

    proactive = [e for e in client.get("/history").json() if e.get("source") == "proactive"]
    assert [e["content"] for e in proactive] == [
        "Reminder: take the pasta out", "Deep-think report is ready",
    ]


def test_status_reports_learning_tts_support(tmp_path, monkeypatch):
    """The dashboard notices when per-language lesson audio is impossible."""
    client, assistant = dashboard(tmp_path, monkeypatch, tutor_response)
    for backend, supported in [
        ("pocket-tts-onnx", False), ("kokoro-onnx", False),
        ("qwen", True), ("pocket-tts-pytorch", True),
    ]:
        assistant._tts_backend = backend
        status = client.get("/status", headers=OWNER).json()
        assert status["learning_tts_supported"] is supported


@pytest.mark.parametrize(("asr", "tts", "extra"), [
    ("orukeet", "pocket-tts-pytorch", {"nl"}),
    ("qwen", "qwen", {"zh", "ja", "ko", "ru"}),
    ("qwen-small", "qwen-small", {"zh", "ja", "ko", "ru"}),
    ("qwen", "pocket-tts-pytorch", {"zh", "nl"}),
    ("parakeet", "qwen", {"ru"}),
    ("cohere", "qwen", {"zh", "ja", "ko"}),
    ("cohere-nano", "qwen", {"zh", "ja", "ko"}),
    ("cohere-nano-cpu", "qwen", {"zh", "ja", "ko"}),
    ("cohere", "pocket-tts-pytorch", {"zh", "nl"}),
    ("cohere-nano", "pocket-tts-pytorch", {"zh", "nl"}),
])
def test_learning_offers_only_languages_both_backends_can_speak(tmp_path, monkeypatch, asr, tts, extra):
    client, assistant = dashboard(tmp_path, monkeypatch, tutor_response)
    assistant._models["asr"]["backend"] = asr
    assistant._tts_backend = tts
    assistant._tts_module = MagicMock()
    assistant.asr_pipe = object()
    assistant.audio_capture.mic_globally_enabled = False
    status = client.get("/status", headers=OWNER).json()
    assert status["learning_languages"] == LANGUAGES
    choices = set(status["learning_voice_languages"])
    assert choices == {"en", "de", "fr", "es", "it", "pt"} | extra
    unsupported = next(iter(LANGUAGES.keys() - choices))
    for field in ("primary", "target"):
        response = client.post("/learn/start", headers=OWNER, json={**SETTINGS, field: unsupported})
        assert response.status_code == 422
    assert client.get("/status", headers=OWNER).json()["exclusive"] is None
    target = sorted(extra)[0]
    session = start(client, primary="pt", target=target)
    if tts == "pocket-tts-pytorch":
        assistant._tts_module.prepare_languages.assert_called_once_with("pt", target)
    assert not client.get("/status", headers=OWNER).json()["learning"]["voice"]
    assistant.audio_capture.mic_globally_enabled = True
    assert client.get("/status", headers=OWNER).json()["learning"]["voice"]
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success


def test_saved_japanese_lesson_survives_switch_to_pocket_and_text_only(tmp_path, monkeypatch):
    client, assistant = dashboard(tmp_path, monkeypatch, tutor_response)
    assistant._models["asr"]["backend"] = "qwen"
    assistant._tts_backend = "qwen"
    assistant.asr_pipe = object()
    assistant.audio_capture.mic_globally_enabled = True
    session = start(client, primary="es", target="ja")
    assert turn(client, session).is_success
    status = client.get("/status", headers=OWNER).json()
    assert status["learning"]["voice"]
    assert "¡Buenos días!" in client.get("/history").json()[0]["content"]
    assert client.post("/conversations/new", headers=OWNER).is_success
    assistant._models["asr"]["backend"] = "orukeet"
    assistant._tts_backend = "pocket-tts-pytorch"
    assistant._tts_module = MagicMock()
    path = f"/conversations/{status['conversation_id']}/load"
    assert client.post(path, json={"current": "archive"}, headers=OWNER).is_success
    learning = client.get("/status", headers=OWNER).json()["learning"]
    assert not learning["voice"] and learning["task"] == "おはようございます！"
    assistant._tts_module.prepare_languages.assert_not_called()
    assert turn(client, learning["session"], text="おはよう ございます").is_success
    assert client.get("/learn/stickers?target=ja", headers=OWNER).json()["count"] == 1
    assert client.get("/learn/stickers?target=es", headers=OWNER).json()["count"] == 0
    for _ in range(3):
        assert turn(client, learning["session"], text="wrong").is_success
    assert client.post("/learn/stop", headers=OWNER, json={"session": learning["session"]}).is_success
    assistant._tts_backend = "kokoro-onnx"
    assert client.get("/status", headers=OWNER).json()["learning_voice_languages"] == []
    session = start(client, primary="ru", target="ja")
    assert turn(client, session).is_success
    guidance, task = client.get("/history").json()
    assert "Добрый день!" in guidance["content"] and task["content"] == "こんにちは！"
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success


@pytest.mark.parametrize("target", LANGUAGES)
def test_all_languages_can_finish_a_round_and_start_each_scene(target):
    # The tutor suggests no next exercise, forcing local questions, translations
    # and rotation. Use each language for guidance as well as practice.
    assistant = SimpleNamespace(llm_enabled=True, slm_model=SimpleNamespace(_fulloch_remote=True, generate=tutor_response))
    codes = list(LANGUAGES)
    primary = codes[codes.index(target) - 1]
    settings = {**SETTINGS, "primary": primary, "target": target}
    state = {"settings": settings, "task": ""}

    def respond(text):
        reply = tutor_reply(assistant, state, [], text, lambda: False)
        state["task"] = reply.practice
        assert reply.opens_task
        return reply

    reply = respond("")
    phrases = []
    for _ in range(5):
        practice = reply.practice
        row = next(row for row in PHRASEBOOK if row[target] == practice)
        assert row[primary] in reply.guidance and reply.guidance_language == primary
        phrases.append(practice)
        reply = respond(practice)
    assert len(set(phrases)) == 5 and state["task_kind"] == "question"
    assert len(learning_phrases(state)) == 5
    questions = []
    for phrase in phrases:
        assert reply.practice.endswith(("?", "？"))
        questions.append(reply.practice)
        reply = respond(phrase)
    assert len(set(questions)) == 5 and state["rounds"] == 1 and reply.practice not in phrases
    settings["level"] = "advanced"
    for scene in SCENARIOS:
        settings["scenario"] = scene
        state["task"] = ""
        opening = respond("")
        assert opening.practice.endswith(("?", "？")) and state["scenario"] == scene


@pytest.mark.parametrize(("target", "expected", "heard", "accepted"), [
    ("es", "¡Buenos días!", "buenos dias", True),
    ("it", "Un caffè, per favore.", "Un café, per favore.", True),
    ("pt", "Você está bem?", "voce esta bem", True),
    ("nl", "Hallo allemaal!", "Hallo", False),
    ("zh", "早上好！", "早 上 好", True),
    ("zh", "早上好！", "早上", False),
    ("ja", "皆さん、こんにちは！", "皆さんこんにちは", True),
    ("ja", "かぎ", "かき", False),
    ("ko", "좋은 아침이에요!", "좋은아침이에요", True),
    ("ru", "Доброе утро!", "ДОБРОЕ УТРО", True),
    ("ru", "мой", "мои", False),
])
def test_multilingual_voice_answers(target, expected, heard, accepted):
    assistant = SimpleNamespace(llm_enabled=True, slm_model=SimpleNamespace(_fulloch_remote=True, generate=tutor_response))
    state = {"settings": {**SETTINGS, "target": target}, "task": expected}
    reply = tutor_reply(assistant, state, [], heard, lambda: False, voice=True)
    assert (reply.outcome == "success") is accepted


def test_japanese_generated_phrase_and_quiz_do_not_require_spaces_or_ascii_punctuation():
    def model(**kwargs):
        assert "kana and kanji" in kwargs["system_prompt"]
        return json.dumps({"outcome": "success", "guidance": "I like tea.", "practice": practice})

    assistant = SimpleNamespace(llm_enabled=True, slm_model=SimpleNamespace(_fulloch_remote=True, generate=model))
    state = {"settings": {**SETTINGS, "target": "ja"}, "task": "おはようございます！"}
    practice = "お茶が好きです。"
    reply = tutor_reply(assistant, state, [], state["task"], lambda: False)
    assert reply.practice == practice and "I like tea." in reply.guidance
    state.update(task=practice, repeated_phrases=[row["ja"] for row in PHRASEBOOK[1:5]])
    practice = "朝は何と言いますか？"
    reply = tutor_reply(assistant, state, [], state["task"], lambda: False)
    assert reply.practice == practice
    practice = "「皆さん、こんにちは」と言いますか？"
    state.update(task=reply.practice)
    reply = tutor_reply(assistant, state, [], state["repeated_phrases"][0], lambda: False)
    assert "こんにちは" not in reply.practice


def test_model_mixes_dialogue_teaching_and_recall_and_resume_keeps_the_selected_answer(tmp_path, monkeypatch):
    # The model chooses the second phrase first, then inserts a new one
    # between recalls. Five distinct recalls still earn the same milestone.
    plans = iter([
        ("teach", "One coffee, please.", "Einen Kaffee, bitte.", ""),
        ("dialogue", "Order your coffee.", "Was möchten Sie?", "Einen Kaffee, bitte."),
        ("teach", "Thank you very much.", "Vielen Dank.", ""),
        ("complete", "Say the whole greeting.", "Guten …", "Guten Tag!"),
        ("recall", "Someone gives you the coffee.", "Was sagst du?", "Vielen Dank."),
        ("teach", "No problem.", "Kein Problem.", ""),
        ("recall", "A new visitor.", "Was sagst du?", "Nie gehört!"),
        ("teach", "See you soon.", "Bis bald.", ""),
        ("dialogue", "Say goodbye.", "Auf Wiedersehen!", "Bis bald."),
        ("teach", "I live here.", "Ich wohne hier.", ""),
    ])

    def model(**kwargs):
        schema = kwargs["response_schema"]
        assert all("exercise" in plan["required"] for plan in schema.get("anyOf", [schema]))
        exercise, guidance, practice, answer = next(plans)
        return json.dumps({"outcome": "success", "exercise": exercise, "guidance": guidance,
                           "practice": practice, "answer": answer})

    client, _ = dashboard(tmp_path, monkeypatch, model)

    def lesson():
        return client.get("/status", headers=OWNER).json()["learning"]

    session = start(client)
    assert turn(client, session).is_success
    for text in ("Guten Tag", "Einen Kaffee, bitte."):
        assert turn(client, session, text=text).is_success
    assert lesson()["task"] == "Was möchten Sie?"
    assert lesson()["repeated_phrases"][0] == "Einen Kaffee, bitte."
    assert client.get("/history").json()[-2]["content"] == "Order your coffee."
    chat = client.get("/status", headers=OWNER).json()["conversation_id"]
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success
    assert client.post(f"/conversations/{chat}/load", headers=OWNER, json={"current": "archive"}).is_success
    session = lesson()["session"]
    assert turn(client, session, text="Einen Kaffee, bitte.").is_success
    assert lesson()["task_kind"] == "repeat" and lesson()["round_recalls"] == 1
    assert turn(client, session, text="Vielen Dank.").is_success
    assert lesson()["task"] == "Guten …"
    for text in ("Guten Tag!", "Vielen Dank.", "Kein Problem."):
        assert turn(client, session, text=text).is_success
    assert lesson()["task"] == "How do you say “No problem”?"
    assert "Nie gehört!" not in lesson()["repeated_phrases"]
    for text in ("Kein Problem.", "Bis bald.", "Bis bald."):
        assert turn(client, session, text=text).is_success
    assert lesson()["rounds"] == 1 and lesson()["round_recalls"] == 0
    assert lesson()["completed"] == 10 and lesson()["task"] == "Ich wohne hier."
    assert "star-bubble" in {s["id"] for s in lesson()["unlocks"]}
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success


@pytest.mark.parametrize("cue", ["Einen Kaffee, bitte?", "Kaffee, bitte?", "Einen Tee, bitte?"])
def test_dialogue_does_not_prompt_with_the_wrong_order_or_reveal_the_answer(cue):
    def model(**kwargs):
        return json.dumps({"outcome": "success", "exercise": "dialogue", "answer": "Einen Tee, bitte.",
                           "practice": cue, "guidance": "Make your order."})

    assistant = SimpleNamespace(llm_enabled=True, slm_model=SimpleNamespace(_fulloch_remote=True, generate=model))
    state = {"settings": SETTINGS, "task": "Einen Tee, bitte.", "repeated_phrases": ["Einen Kaffee, bitte."],
             "meanings": {"Einen Tee, bitte.": "One tea, please."}}
    reply = tutor_reply(assistant, state, [], state["task"], lambda: False)
    assert reply.bubbles("de") == [("How do you say “One tea, please”?", "en")]
    assert state["repeated_phrases"][0] == "Einen Tee, bitte."


def test_dialogue_does_not_reverse_the_speakers_when_the_learner_practised_a_question():
    def model(**kwargs):
        return json.dumps({"outcome": "success", "exercise": "dialogue", "answer": "Wie heißt du?",
                           "practice": "Ich heiße Anna.", "guidance": "Now tell Anna your name."})

    assistant = SimpleNamespace(llm_enabled=True, slm_model=SimpleNamespace(_fulloch_remote=True, generate=model))
    state = {"settings": SETTINGS, "task": "Wie heißt du?", "meanings": {"Wie heißt du?": "What's your name?"}}
    reply = tutor_reply(assistant, state, [], state["task"], lambda: False)
    assert reply.bubbles("de") == [("How do you say “What's your name”?", "en")]
    assert state["repeated_phrases"] == ["Wie heißt du?"]


def test_tutor_context_tracks_active_client_and_only_includes_lesson_dialogue():
    requests = []

    def model(**kwargs):
        requests.append(kwargs)
        return json.dumps({"outcome": "clarification", "guidance": "Try a greeting.", "practice": ""})

    events = [
        {"role": "user" if n % 2 else "assistant", "source": "learn", "content": f"{n}:" + "好" * 150}
        for n in range(46)
    ]
    events.append({"role": "assistant", "source": "proactive", "content": "Reminder"})
    state = {"settings": SETTINGS, "task": "Guten Tag!"}
    assistant = SimpleNamespace(llm_enabled=True, slm_model=None)
    for size in (4096, 32768):
        assistant.active_model = SimpleNamespace(_fulloch_remote=True, generate=model, context_tokens=size)
        tutor_reply(assistant, state, events, "Help", lambda: False)
    small, large = requests
    assert 0 < len(small["history"]) < len(large["history"]) == 46
    assert small["history"][-1] == large["history"][-1]
    assert small["history"][-1]["content"] == events[-2]["content"]
    assert small["max_new_tokens"] < large["max_new_tokens"]


@pytest.mark.parametrize(("request_text", "code"), [
    ("Please explain in Korean.", "ko"), ("Объясни по-русски.", "ru"),
    ("请用中文解释。", "zh"), ("日本語で説明してください。", "ja"),
    ("Pode explicar em português?", "pt"), ("¿Puedes explicarlo en mi lengua materna?", "nl"),
])
def test_roleplay_explanations_are_separate_from_the_target_language(request_text, code):
    def model(**kwargs):
        assert f"The learner requested {LANGUAGES[code]}" in kwargs["system_prompt"]
        return json.dumps({"outcome": "success", "guidance": PHRASEBOOK[13][code], "practice": ""})

    assistant = SimpleNamespace(llm_enabled=True, slm_model=SimpleNamespace(_fulloch_remote=True, generate=model))
    state = {"settings": {**SETTINGS, "level": "intermediate", "primary": "nl"}, "task": "Wo ist der Bahnhof?"}
    reply = tutor_reply(assistant, state, [], request_text, lambda: False)
    assert not reply.opens_task and reply.bubbles("de") == [(PHRASEBOOK[13][code], code)]


def test_idle_timeout_releases_owner_and_preserves_history(tmp_path, monkeypatch):
    client, assistant = dashboard(tmp_path, monkeypatch, tutor_response)
    ended = threading.Event()
    release = assistant.release_learning

    def track_release(session):
        release(session)
        ended.set()

    assistant.release_learning = track_release
    session = start(client)
    monkeypatch.setattr("server.routes_chat.LEARNING_IDLE_SECONDS", 0.03)
    assert turn(client, session).is_success
    assert ended.wait(3)
    state = client.get("/status", headers=OTHER).json()
    assert state["exclusive"] is None
    assert state["learning"]["task"] == "Guten Tag!"
    assert turn(client, session, text="Late answer").status_code == 409


def test_conversation_blocks_other_browser_and_remote_end_is_exact(tmp_path, monkeypatch):
    client, assistant = dashboard(tmp_path, monkeypatch, tutor_response, password=True)
    assistant.satellites["voice"] = SatelliteSession(id="voice", browser_tab=OWNER["X-Fulloch-Tab"])
    assert assistant.set_satellite_conversation_mode("voice", True)[0]
    exclusive = client.get("/status", headers=OTHER).json()["exclusive"]
    assert exclusive["mode"] == "conversation" and not exclusive["own"]
    assert client.get("/status", headers=OWNER).json()["exclusive"]["own"]
    assert client.post("/chat", headers=OTHER, json={"text": "Hello"}).status_code == 409
    assert assistant.set_satellite_conversation_mode("voice", False)[0]
    assert assistant.set_satellite_conversation_mode("voice", True)[0]
    endpoint = "/exclusive/end"
    assert client.post(endpoint, headers=OTHER, json={"session": exclusive["session"]}).status_code == 409
    current = client.get("/status", headers=OTHER).json()["exclusive"]["session"]
    assert client.post(endpoint, headers=OTHER, json={"session": current}).json()["ok"]
    assert client.get("/status", headers=OTHER).json()["exclusive"] is None


@pytest.mark.parametrize(("level", "prompt_instruction", "opening_text", "explicit_help"), [
    ("intermediate", "familiar role-play", "im Café", "Can you explain in English?"),
    ("advanced", "complications, trade-offs or misunderstandings", "wir sind ausgebucht",
     "Please explain in my primary language."),
])
def test_role_play_help_uses_requested_language_without_advancing(
    tmp_path, monkeypatch, level, prompt_instruction, opening_text, explicit_help,
):
    normalized_help = explicit_help.replace("in my primary language", "in English")
    replies = {
        "Can you explain?": {"outcome": "clarification", "practice": "Was willst du trinken?"},
        normalized_help: {
            "outcome": "clarification",
            "guidance": "What would you like to drink? (« Was möchten Sie trinken? »)",
            "practice": "Was möchten Sie trinken?",
        },
        "How do I say how are you in German?": {
            "outcome": "translation", "guidance": "In German, you can say:", "practice": "Wie geht es dir?",
        },
        "Switch to travel": {"outcome": "topic_change", "practice": "Wir sind am Bahnhof. Wohin fahren Sie?"},
        "Nach Berlin.": {"outcome": "success", "practice": "Ein Ticket nach Berlin. Einfach oder hin und zurück?"},
    }

    def model(**kwargs):
        if kwargs["user_prompt"] == normalized_help:
            assert "The learner requested English" in kwargs["system_prompt"]
        else:
            assert prompt_instruction in kwargs["system_prompt"]
        return json.dumps({"guidance": "", "practice": "", **replies[kwargs["user_prompt"]]})

    client, _ = dashboard(tmp_path, monkeypatch, model)
    session = start(client, level=level)
    assert turn(client, session).is_success
    opening = client.get("/status", headers=OWNER).json()["learning"]["task"]
    assert opening_text in opening
    for text in ("Can you explain?", explicit_help, "How do I say how are you in German?"):
        assert turn(client, session, text=text).is_success
        state = client.get("/status", headers=OWNER).json()["learning"]
        assert (state["completed"], state["task"]) == (0, opening)
    transcript = client.get("/history").json()
    assert [(item["language"], item["content"]) for item in transcript if item["role"] == "assistant"] == [
        ("de", opening), ("de", "Was willst du trinken?"), ("en", "What would you like to drink?"),
        ("en", "In German, you can say:"), ("de", "Wie geht es dir?"),
    ]
    assert turn(client, session, text="Switch to travel").is_success
    state = client.get("/status", headers=OWNER).json()["learning"]
    assert (state["completed"], state["task"]) == (0, replies["Switch to travel"]["practice"])
    assert turn(client, session, text="Nach Berlin.").is_success
    assert client.get("/status", headers=OWNER).json()["learning"]["completed"] == 1
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).json()["ok"]


def test_beginner_exact_repetition_counts_even_if_model_requests_retry(tmp_path, monkeypatch):
    def model(**kwargs):
        assert kwargs["user_prompt"] == "guten tag"
        assert "The learner matched the phrase" in kwargs["system_prompt"]
        return '{"outcome":"retry","guidance":"Include the exclamation mark.", "practice":"Guten Tag!"}'

    client, _ = dashboard(tmp_path, monkeypatch, model)
    session = start(client)
    assert turn(client, session).is_success
    assert turn(client, session, text="guten tag").is_success
    state = client.get("/status", headers=OWNER).json()["learning"]
    assert (state["completed"], state["task"]) == (1, "Guten Morgen!")
    transcript = client.get("/history").json()
    assert [event["language"] for event in transcript[-2:]] == ["en", "de"]
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).json()["ok"]


@pytest.mark.parametrize(("text", "voice", "outcome"), [
    ("Hello!", False, "retry"),
    ("Hello!", True, "success"),
    ("Hello there!", True, "retry"),
])
def test_legacy_hallo_accepts_hello_only_as_a_voice_transcription(text, voice, outcome):
    def model(**kwargs):
        assert kwargs["user_prompt"] == text
        assert ("The learner matched the phrase" in kwargs["system_prompt"]) is (outcome == "success")
        return '{"outcome":"retry","guidance":"Try saying that again.", "practice":""}'

    assistant = SimpleNamespace(llm_enabled=True, slm_model=SimpleNamespace(_fulloch_remote=True, generate=model))
    state = {"settings": SETTINGS, "task": "Hallo!", "task_kind": "repeat"}
    reply = tutor_reply(assistant, state, [], text, lambda: False, voice=voice)
    assert reply.outcome == outcome
    assert reply.practice == ("Guten Tag!" if outcome == "success" else "Hallo!")


def test_beginner_does_not_assign_an_ambiguous_standalone_repetition():
    def model(**kwargs):
        assert "never an isolated Hallo or Hello" in kwargs["system_prompt"]
        return '{"outcome":"success","guidance":"Good job.", "practice":"Hallo!"}'

    assistant = SimpleNamespace(llm_enabled=True, slm_model=SimpleNamespace(_fulloch_remote=True, generate=model))
    state = {"settings": SETTINGS, "task": "Guten Tag!", "task_kind": "repeat"}
    reply = tutor_reply(assistant, state, [], "Guten Tag!", lambda: False, voice=True)
    assert reply.outcome == "success" and reply.practice == "Guten Morgen!"


@pytest.mark.parametrize(("expected", "heard", "voice", "accepted"), [
    ("À bientôt !", "a bientot", False, True),
    ("Guten Morgen!", "Guten Mrogn", True, False),
    ("Guten Morgen!", "Gutem Mrogen", True, True),
    ("Guten Morgen!", "Guten Morgn", True, True),
    ("Guten Morgen!", "Gutenn Morgen", True, True),
    ("Guten Morgen!", "Guten Morgn", False, False),
    ("Guten Morgen!", "Guten Morgen zusammen", True, False),
    ("Bis bald.", "Bis", True, False),
    ("Wie geht es dir?", "Wie geht er dir?", True, False),
])
def test_answer_tolerance_requires_a_whole_phrase(expected, heard, voice, accepted):
    model = SimpleNamespace(_fulloch_remote=True, generate=tutor_response)
    assistant = SimpleNamespace(llm_enabled=True, slm_model=model)
    state = {"settings": {**SETTINGS, "target": "fr" if expected.startswith("À") else "de"}, "task": expected}
    reply = tutor_reply(assistant, state, [], heard, lambda: False, voice=voice)
    assert (reply.outcome == "success") is accepted


def test_retries_survive_resume_reveal_without_credit_and_return_for_review(tmp_path, monkeypatch):
    client, _ = dashboard(tmp_path, monkeypatch, tutor_response)
    session = start(client)
    assert turn(client, session).is_success
    for text in ("wrong", "Explain that", "wrong"):
        assert turn(client, session, text=text).is_success
    status = client.get("/status", headers=OWNER).json()
    assert status["learning"]["fails"] == 2
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success
    path = f"/conversations/{status['conversation_id']}/load"
    assert client.post(path, json={"current": "archive"}, headers=OWNER).is_success

    def state():
        return client.get("/status", headers=OWNER).json()["learning"]

    session = state()["session"]
    assert turn(client, session, text="wrong").is_success
    reveal, answer, cue, practice = client.get("/history").json()[-4:]
    assert [m["language"] for m in (reveal, answer, cue, practice)] == ["en", "de", "en", "de"]
    assert answer["content"] == "Guten Tag!" and practice["content"] == "Guten Morgen!"
    assert "Good morning" in cue["content"]
    assert state()["completed"] == state()["fails"] == 0
    assert state()["struggled"] == ["Guten Tag!"]
    for _ in range(4):
        assert turn(client, session, text=state()["task"]).is_success
    assert state()["task_kind"] == "repeat" and len(state()["repeated_phrases"]) == 4
    fifth = state()["task"]
    for _ in range(3):
        assert turn(client, session, text="wrong").is_success
    assert state()["task_kind"] == "repeat" and state()["task"] != fifth
    assert state()["completed"] == 4
    assert turn(client, session, text=state()["task"]).is_success
    assert state()["task_kind"] == "question"
    phrases = state()["repeated_phrases"]
    assert len(set(phrases)) == 5 and fifth not in phrases
    assert phrases[0] == "Guten Morgen!"
    for _ in range(3):
        assert turn(client, session, text=state()["task"]).is_success
    assert client.get("/history").json()[-2]["content"] == phrases[0]
    assert state()["questions_answered"] == 1 and state()["completed"] == 5
    for phrase in phrases[1:]:
        assert turn(client, session, text=phrase).is_success
    assert state()["completed"] == 9 and state()["rounds"] == 1
    assert "star-bubble" not in {s["id"] for s in state()["unlocks"]}
    assert state()["task"] == fifth and state()["struggled"] == [phrases[0]]
    assert turn(client, session, text=fifth).is_success
    assert state()["task"] == phrases[0] and not state()["struggled"]
    assert "Good morning" in client.get("/history").json()[-2]["content"]
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success


def test_model_phrase_meaning_is_kept_and_overlong_exercises_are_replaced(tmp_path, monkeypatch):
    def model(**kwargs):
        if kwargs["user_prompt"] == "Guten Tag!":
            return json.dumps({"outcome": "success", "exercise": "teach", "meaning": "I like tea.",
                               "guidance": "Let's order some tea.", "practice": "Ich mag Tee."})
        return json.dumps({"outcome": "success", "guidance": "A complicated phrase.",
                           "practice": "Ich hätte gerne ein großes Glas warmes Wasser. " * 3})

    client, _ = dashboard(tmp_path, monkeypatch, model)
    session = start(client)
    assert turn(client, session).is_success
    assert turn(client, session, text="Guten Tag!").is_success
    cue, phrase = client.get("/history").json()[-2:]
    assert "I like tea." in cue["content"] and phrase["content"] == "Ich mag Tee."
    assert turn(client, session, text="Ich mag Tee.").is_success
    cue, phrase = client.get("/history").json()[-2:]
    assert "Good morning" in cue["content"] and phrase["content"] == "Guten Morgen!"
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success


@pytest.mark.parametrize("level", ["intermediate", "advanced"])
def test_roleplay_moves_on_after_three_actual_retries(tmp_path, monkeypatch, level):
    example = "Du kannst sagen: Einen Tee, bitte. Möchtest du auch Kuchen?"

    def model(**kwargs):
        if kwargs["user_prompt"] == "Help":
            return json.dumps({"outcome": "clarification", "guidance": "", "practice": "Was brauchst du?"})
        last = "already tried twice" in kwargs["system_prompt"]
        assert last == (kwargs["user_prompt"] == "third")
        practice = example if last and level == "intermediate" else "Versuche es noch einmal."
        return json.dumps({"outcome": "retry", "guidance": "", "practice": practice})

    client, _ = dashboard(tmp_path, monkeypatch, model)
    session = start(client, level=level)
    assert turn(client, session).is_success
    for text in ("first", "Help", "second", "third"):
        assert turn(client, session, text=text).is_success
    state = client.get("/status", headers=OWNER).json()["learning"]
    assert state["completed"] == state["fails"] == 0
    assert state["task"] == example if level == "intermediate" else "im Laden" in state["task"]
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success


def test_learning_asr_hints_follow_saved_round_and_stop(tmp_path, monkeypatch):
    client, assistant = dashboard(tmp_path, monkeypatch, tutor_response)
    assistant.asr_pipe = SimpleNamespace(context="Technical terms: Atticus")
    assistant._context_prompt_marker = "technical terms"
    session = start(client)
    sat_id = "learn:owner"
    assistant.connect_satellite(sat_id, learning_session=session, browser_tab=OWNER["X-Fulloch-Tab"])
    assert turn(client, session).is_success

    def capture():
        audio = queue.Queue()
        audio.put((np.zeros(10), 0, None, False, sat_id))
        audio.put(None)
        return next(stream_generator(audio, learning_context=assistant._learning_context))

    first = capture()
    assert first.auto_language and first.context == "Technical terms: Guten Tag"
    assistant.route_learning_transcript(assistant.satellites[sat_id], first.context, time.monotonic(), 1)
    assert not assistant.audio_capture.commit_capture.called
    assert turn(client, session, text="Guten Tag").is_success
    assert capture().context == "Technical terms: Guten Tag, Guten Morgen"
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success
    assert capture().context == ""
    assert assistant.asr_pipe.context == "Technical terms: Atticus"


def test_beginner_cycles_five_repetitions_then_five_questions_and_resumes(tmp_path, monkeypatch):
    first_round = ("Guten Tag!", "Guten Morgen!", "Guten Abend!", "Vielen Dank!", "Bis bald!")
    second_round = ("Schön, dich kennenzulernen.", "Ich heiße Anna.", "Ich komme aus Berlin.", "Ich wohne hier.", "Bis morgen.")
    first_question = "Wie begrüßt du einen Freund?"
    second_question = "How do you say “Good morning”?"
    third_question = "Was sagst du um acht Uhr abends?"
    fourth_question = "How do you say “Thank you very much”?"
    fifth_question = "How do you say “See you soon”?"
    second_round_question = "Ihr trefft euch zum ersten Mal?"

    def response(outcome, practice="", guidance="Try again."):
        return json.dumps({"outcome": outcome, "guidance": guidance, "practice": practice})

    replies = dict(zip(first_round, (*first_round[1:], first_question), strict=True))
    replies.update(zip(second_round, (*second_round[1:], second_round_question), strict=True))
    fail_once = True

    def model(**kwargs):
        nonlocal fail_once
        text, system = kwargs["user_prompt"], kwargs["system_prompt"]
        if text == "Travel, please":
            return response("topic_change", "Wo ist der Bahnhof?", "Let's practise travel; repeat this phrase.")
        if text == "What does that mean?":
            return response("clarification", guidance="It asks how you greet a friend.")
        if text == first_question:
            return response("success", second_question)
        if text == "Bis bald!" and fail_once:
            fail_once = False
            raise RuntimeError("Model unavailable")
        if "The current task is a question" in system:
            if text == "guten tag":
                assert 'Its intended answer is "Guten Tag!"' in system
                assert 'Available for retrieval on success: ["Guten Morgen!"' in system
                return response("success", "Sagst du Guten Morgen?")
            if text == "Guten Morgen!":
                assert 'Its intended answer is "Guten Morgen!"' in system
                return response("success", third_question)
            assert f'Its intended answer is "{text}"' in system
            if text == "Guten Abend!":
                return response("success", "Wie lautete der vierte Satz, den du gerade geübt hast?")
            if text == "Vielen Dank!":
                return response("success", "Bis bald!")  # Answer leak: use the fifth fallback question.
            assert text == "Bis bald!"
            return response("success", second_round[0])
        if text in ("Bis bald!", second_round[-1]):
            expected = first_round[0] if text == "Bis bald!" else second_round[0]
            assert f'Available for retrieval on success: ["{expected}"' in system
        return response("success", replies[text])

    client, _ = dashboard(tmp_path, monkeypatch, model)
    session = start(client)
    assert turn(client, session).is_success

    def check_state(completed, task, kind):
        state = client.get("/status", headers=OWNER).json()["learning"]
        assert (state["completed"], state["task"], state["task_kind"]) == (completed, task, kind)
        guidance, practice = client.get("/history").json()[-2:]
        if task.startswith("How do you say"):
            assert state["task_language"] == practice["language"] == "en"
        else:
            assert guidance["content"] and guidance["language"] == "en"
            assert practice["language"] == "de"
        assert practice["content"] == task
        return state

    for count, phrase in enumerate(first_round[:-1], start=1):
        assert turn(client, session, text=phrase).is_success
        check_state(count, first_round[count], "repeat")
    assert turn(client, session, text=first_round[-1]).status_code == 503
    check_state(4, first_round[-1], "repeat")
    assert turn(client, session, text=first_round[-1]).is_success
    check_state(5, first_question, "question")
    assert turn(client, session, text="What does that mean?").is_success
    check_state(5, first_question, "question")
    assert turn(client, session, text=first_question).is_success
    check_state(5, "How do you say “Good afternoon”?", "question")
    assert turn(client, session, text="guten tag").is_success
    check_state(6, second_question, "question")

    chat_id = client.get("/status", headers=OWNER).json()["conversation_id"]
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).json()["ok"]
    client, _ = dashboard(tmp_path, monkeypatch, model)
    assert client.post(f"/conversations/{chat_id}/load", json={"current": "archive"}, headers=OWNER).is_success
    session = check_state(6, second_question, "question")["session"]
    assert turn(client, session, text="Guten Morgen!").is_success
    check_state(7, third_question, "question")
    assert turn(client, session, text="Guten Abend!").is_success
    check_state(8, fourth_question, "question")
    assert turn(client, session, text="Vielen Dank!").is_success
    check_state(9, fifth_question, "question")
    assert turn(client, session, text="Bis bald!").is_success
    assert check_state(10, second_round[0], "repeat")["rounds"] == 1
    assert "star-bubble" in {s["id"] for s in client.get("/status", headers=OWNER).json()["learning"]["unlocks"]}
    guidance = client.get("/history").json()[-2]["content"]
    assert "Round 1 complete" in guidance and "Nice to meet you" in guidance
    for count, phrase in enumerate(second_round[:-1], start=1):
        assert turn(client, session, text=phrase).is_success
        check_state(10 + count, second_round[count], "repeat")
    assert turn(client, session, text=second_round[-1]).is_success
    check_state(15, second_round_question, "question")
    assert turn(client, session, text="Travel, please").is_success
    assert check_state(15, "Wo ist der Bahnhof?", "repeat")["repeated_phrases"] == []
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).json()["ok"]
