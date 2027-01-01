"""Regression coverage for bounded audio and browser-playback handoff queues."""

import queue
import threading
from unittest.mock import MagicMock, patch

import numpy as np

from core.asr_work_queue import AsrWorkQueue
from core.assistant import _safe_sink
from core.audio import AUDIO_QUEUE_MAX_ITEMS, AudioCapture
from core.satellite import SatelliteSession
from server.dashboard import create_app
from server.integration_api import create_integration_app
from server.lifecycle import READY, AppContext, Lifecycle


def _assistant():
    with patch("core.assistant.AudioCapture") as capture:
        capture.return_value = MagicMock()
        from core.assistant import Assistant

        return Assistant(barge_in="wakeword", wakeword="hey atticus")


def test_completed_audio_queue_is_bounded_and_drops_when_asr_is_busy():
    capture = AudioCapture(use_vad=False)
    assert capture.audio_queue.maxsize == AUDIO_QUEUE_MAX_ITEMS
    capture.audio_queue = queue.Queue(maxsize=1)
    session = SatelliteSession(id="sat-a")
    audio = np.ones(160, dtype=np.float32)

    capture.wake_candidates._enqueue(session, audio, 1.0, -30.0, False, 2.0)
    capture.wake_candidates._enqueue(session, audio * 2, 2.0, -20.0, False, 3.0)

    item = capture.audio_queue.get_nowait()
    assert item[0].tolist() == audio.tolist()
    assert capture.audio_queue.empty()


def test_tts_sink_replaces_stale_audio_with_cancel():
    output = queue.Queue(maxsize=1)
    sink = _safe_sink(output)
    sink.put((np.ones(160, dtype=np.float32), None))

    sink.put(("cancel",))

    assert output.get_nowait() == ("cancel",)


def test_audio_admission_and_targeted_flush_report_candidate_lifecycle():
    capture = AudioCapture(use_vad=False)
    capture.audio_queue = AsrWorkQueue(maxsize=2)
    dropped = []
    capture.set_asr_work_dropped_callback(lambda *args: dropped.append(args))

    assert capture._put_utterance(("old",), satellite_id="a")
    assert capture._put_utterance(("keep",), satellite_id="b")
    assert capture._put_utterance(
        ("verify",), satellite_id="c", kind="wake_verification", candidate=True
    )
    assert not capture._put_utterance(("full",), satellite_id="d")
    capture.flush("c")

    assert dropped == [
        ("a", "final", False, "evicted"),
        ("d", "final", False, "full"),
        ("c", "wake_verification", True, "flushed"),
    ]
    assert capture.asr_queue_metrics == {
        "admitted": 3,
        "dropped": 1,
        "evicted": 1,
        "peak_depth": 2,
    }
    assert capture.audio_queue.get_nowait() == ("keep",)
    assert capture.audio_queue.empty()


def test_tts_sink_backpressures_instead_of_dropping_audio():
    output = queue.Queue(maxsize=1)
    sink = _safe_sink(output)
    first = np.ones(160, dtype=np.float32)
    second = np.full(160, 2.0, dtype=np.float32)
    sink.put((first, None))

    producer = threading.Thread(target=lambda: sink.put((second, None)))
    producer.start()
    producer.join(timeout=0.05)
    assert producer.is_alive()

    np.testing.assert_array_equal(output.get_nowait()[0], first)
    producer.join(timeout=1)
    assert not producer.is_alive()
    np.testing.assert_array_equal(output.get_nowait()[0], second)


def test_satellite_tts_streams_are_serialised_across_producers():
    assistant = _assistant()
    sink = queue.Queue()
    assistant.satellites["sat-a"] = SatelliteSession(id="sat-a", tts_sink=sink)
    entered = threading.Event()
    release = threading.Event()
    calls = []

    def play_chunks(*_args, **_kwargs):
        calls.append("entered")
        entered.set()
        release.wait(timeout=1)

    assistant._tts_module = MagicMock(play_chunks=play_chunks)
    safe_sink = assistant.satellites["sat-a"].tts_sink
    first = threading.Thread(
        target=assistant.play_chunks, args=([], 16000), kwargs={"sink": safe_sink}
    )
    second = threading.Thread(
        target=assistant.play_chunks, args=([], 16000), kwargs={"sink": safe_sink}
    )

    first.start()
    assert entered.wait(timeout=1)
    second.start()
    second.join(timeout=0.05)
    assert second.is_alive()
    assert calls == ["entered"]

    release.set()
    first.join(timeout=1)
    second.join(timeout=1)
    assert calls == ["entered", "entered"]


def test_disconnect_does_not_block_on_a_full_microphone_queue_and_cancels_turn():
    assistant = _assistant()
    chunks = queue.Queue(maxsize=1)
    chunks.put(np.ones(160, dtype=np.float32))
    active = MagicMock()
    assistant.satellites["sat-a"] = SatelliteSession(
        id="sat-a", chunk_q=chunks, tts_sink=queue.Queue(maxsize=1), active_session=active
    )

    assistant.disconnect_satellite("sat-a")

    active.stop.assert_called_once()
    assert chunks.get_nowait() is None
    assert "sat-a" not in assistant.satellites


def _blocking_context():
    entered = threading.Event()
    release = threading.Event()
    assistant = MagicMock()
    assistant.get_state.return_value = "idle"
    assistant.audio_capture.mic_globally_enabled = True

    def speak(*_args, **_kwargs):
        entered.set()
        release.wait(timeout=2)

    assistant.speak_proactive.side_effect = speak
    return AppContext(lifecycle=Lifecycle(phase=READY), assistant=assistant), entered, release


def test_dashboard_limits_pending_proactive_request_threads():
    from fastapi.testclient import TestClient

    context, entered, release = _blocking_context()
    client = TestClient(create_app(context=context))
    try:
        assert client.post("/speak", json={"text": "one"}).status_code == 200
        assert entered.wait(timeout=1)
        assert client.post("/speak", json={"text": "two"}).status_code == 200
        assert client.post("/speak", json={"text": "three"}).status_code == 429
    finally:
        release.set()


def test_replay_requires_a_target_and_routes_only_to_that_satellite():
    from fastapi.testclient import TestClient

    context, entered, release = _blocking_context()
    client = TestClient(create_app(context=context))
    try:
        assert client.post('/replay', json={'text': 'hello'}).status_code == 422
        assert client.post('/replay', json={'text': 'hello', 'satellite_id': ' '}).status_code == 400
        context.assistant.speak_proactive.assert_not_called()
        response = client.post('/replay', json={'text': 'hello', 'satellite_id': 'browser-1'})
        assert response.status_code == 200
        assert entered.wait(timeout=1)
        context.assistant.speak_proactive.assert_called_once_with(
            text='hello', emit_event=False, satellite_id='browser-1'
        )
    finally:
        release.set()


def test_speak_emit_flag_controls_the_conversation_transcript():
    # The document viewer's read-aloud sends emit=false so a whole report
    # is not dumped into the chat; every other caller keeps the transcript.
    from fastapi.testclient import TestClient

    context, entered, release = _blocking_context()
    client = TestClient(create_app(context=context))
    try:
        assert client.post('/speak', json={'text': 'doc', 'emit': False}).status_code == 200
        assert entered.wait(timeout=1)
        context.assistant.speak_proactive.assert_called_once_with(
            'doc', emit_event=False, satellite_id=None
        )
    finally:
        release.set()

    context, entered, release = _blocking_context()
    client = TestClient(create_app(context=context))
    try:
        assert client.post('/speak', json={'text': 'plain'}).status_code == 200
        assert entered.wait(timeout=1)
        context.assistant.speak_proactive.assert_called_once_with(
            'plain', emit_event=True, satellite_id=None
        )
    finally:
        release.set()


def test_speak_targets_the_named_satellite_like_replay():
    # The document viewer connects a playback speaker and names it, so the
    # read-aloud reaches exactly that device instead of every satellite.
    from fastapi.testclient import TestClient

    context, entered, release = _blocking_context()
    client = TestClient(create_app(context=context))
    try:
        response = client.post(
            '/speak', json={'text': 'doc', 'emit': False, 'satellite_id': 'browser-1'}
        )
        assert response.status_code == 200
        assert entered.wait(timeout=1)
        context.assistant.speak_proactive.assert_called_once_with(
            'doc', emit_event=False, satellite_id='browser-1'
        )
    finally:
        release.set()


def test_integration_limits_pending_proactive_request_threads(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr("server.integration_api.get_credential", lambda _key: ["token"])
    context, entered, release = _blocking_context()
    client = TestClient(create_integration_app(context))
    headers = {"Authorization": "Bearer token"}
    try:
        assert client.post("/speak", headers=headers, json={"text": "one"}).status_code == 200
        assert entered.wait(timeout=1)
        assert client.post("/speak", headers=headers, json={"text": "two"}).status_code == 200
        assert client.post("/speak", headers=headers, json={"text": "three"}).status_code == 429
    finally:
        release.set()
