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

from core.assistant import Assistant, ConversationModeUnavailable
from core.language_learning import tutor_reply
from core.satellite import SatelliteSession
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
        config_path.write_text("experimental:\n  learn_enabled: true\n")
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


def test_learn_opt_in_and_read_only_history_when_disabled(tmp_path, monkeypatch):
    client, _ = dashboard(tmp_path, monkeypatch, tutor_response, opt_in=False)
    assert client.get("/status", headers=OWNER).json()["learn_enabled"] is False
    assert client.post("/learn/start", headers=OWNER, json=SETTINGS).status_code == 403
    assert turn(client, "inactive").status_code == 403
    assert client.get("/status", headers=OTHER).json()["exclusive"] is None

    def configure(client, enabled):
        response = client.put("/config", json={"updates": {"experimental.learn_enabled": enabled}})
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
        ("Listen and repeat.", "en"), ("Guten Tag!", "de"),
    ]
    assert transcript[2]["content"] == "How do I say how are you in German?"
    assert transcript[2]["input_mode"] == "voice"
    assert [(item["content"], item["language"]) for item in transcript[-2:]] == [
        ("How are you in German is", "en"), ("Wie geht es dir?", "de"),
    ]
    assert spoken_text[-2:] == ["How are you in German is", "Wie geht es dir?"]
    state = client.get("/status", headers=OWNER).json()["learning"]
    assert (state["completed"], state["task"]) == (0, "Guten Tag!")
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).is_success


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


def test_beginner_cycles_five_repetitions_then_three_questions_and_resumes(tmp_path, monkeypatch):
    first_round = ("Guten Tag!", "Guten Morgen!", "Guten Abend!", "Vielen Dank!", "Bis bald!")
    second_round = ("Schön, dich kennenzulernen.", "Ich heiße Anna.", "Ich komme aus Berlin.", "Ich wohne hier.", "Bis morgen.")
    first_question = "Wie begrüßt du einen Freund?"
    second_question = "Wie lautete der zweite Satz, den du gerade geübt hast?"
    third_question = "Was sagst du um acht Uhr abends?"
    second_round_question = "Was sagst du, wenn du jemanden zum ersten Mal triffst?"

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
                assert 'the next exercise is a question with the answer "Guten Morgen!"' in system
                return response("success", "Sagst du Guten Morgen?")
            if text == "Guten Morgen!":
                assert 'Its intended answer is "Guten Morgen!"' in system
                return response("success", third_question)
            assert text == "Guten Abend!" and 'Its intended answer is "Guten Abend!"' in system
            return response("success", "Wie lautete der vierte Satz, den du gerade geübt hast?")
        if text in ("Bis bald!", second_round[-1]):
            expected = first_round[0] if text == "Bis bald!" else second_round[0]
            assert f'the next exercise is a question with the answer "{expected}"' in system
        return response("success", replies[text])

    client, _ = dashboard(tmp_path, monkeypatch, model)
    session = start(client)
    assert turn(client, session).is_success

    def check_state(completed, task, kind):
        state = client.get("/status", headers=OWNER).json()["learning"]
        assert (state["completed"], state["task"], state["task_kind"]) == (completed, task, kind)
        guidance, practice = client.get("/history").json()[-2:]
        assert guidance["content"] and guidance["language"] == "en"
        assert (practice["content"], practice["language"]) == (task, "de")
        return state

    for count, phrase in enumerate(first_round[:-1], start=1):
        assert turn(client, session, text=phrase).is_success
        check_state(count, first_round[count], "repeat")
    assert turn(client, session, text=first_round[-1]).status_code == 503
    check_state(4, first_round[-1], "repeat")
    assert turn(client, session, text=first_round[-1]).is_success
    check_state(5, first_question, "question")
    for text in ("What does that mean?", first_question):
        assert turn(client, session, text=text).is_success
        check_state(5, first_question, "question")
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
    check_state(8, second_round[0], "repeat")
    for count, phrase in enumerate(second_round[:-1], start=1):
        assert turn(client, session, text=phrase).is_success
        check_state(8 + count, second_round[count], "repeat")
    assert turn(client, session, text=second_round[-1]).is_success
    check_state(13, second_round_question, "question")
    assert turn(client, session, text="Travel, please").is_success
    assert check_state(13, "Wo ist der Bahnhof?", "repeat")["repeated_phrases"] == []
    assert client.post("/learn/stop", headers=OWNER, json={"session": session}).json()["ok"]
