"""Client flush and per-satellite VAD recorder behavior."""

import queue
import threading
import time

import numpy as np
import pytest

from core.audio import AudioCapture
from core.satellite import SatelliteSession
from core.wakeword import WakewordResult


@pytest.mark.parametrize("accepted", [True, False])
def test_hard_endpoint_queues_final_before_delayed_wake_verdict(accepted):
    """The full endpoint is authoritative even when early verification is late."""
    capture = AudioCapture(use_vad=False, min_utterance_ms=100)
    capture._use_vad_enabled = True
    capture.vad_min_speech_samples = 100
    capture._build_endpointer = lambda: _ScriptedEndpointer(
        [
            {"speech_started": True},
            {"endpointed": True, "last_speech_samples": 4000},
        ]
    )

    class Backend:
        def reset(self, satellite_id):
            assert satellite_id == "sat-a"

    capture.set_wakeword_backend(Backend())

    class VerdictAfterEndpoint(queue.Queue):
        reads = 0

        def get(self, *args, **kwargs):
            self.reads += 1
            if self.reads == 3:
                assert not session.kws_candidate
                assert session.kws_pending_final is None
                assert capture.audio_queue.qsize() == 1
                capture.resolve_wakeword_candidate(session, 7, accepted)
                self.put(None)
            return super().get(*args, **kwargs)

    session = SatelliteSession(id="sat-a", chunk_q=VerdictAfterEndpoint())
    session.kws_candidate = True
    session.kws_capture_id = 7
    chunk = np.full(2000, 0.25, dtype=np.float32)
    session.chunk_q.put(chunk)
    session.chunk_q.put(chunk)

    capture.satellite_recorder_thread(session)

    assert not session.kws_candidate
    assert session.kws_pending_final is None
    assert "sat-a" not in capture._live_endpointers
    final = capture.audio_queue.get_nowait()
    np.testing.assert_array_equal(final[0], np.concatenate([chunk, chunk]))
    assert final[3] is False
    assert final[7] is True
    assert final[10:13] == (False, 7, 1)
    assert isinstance(final[13], float)
    assert capture.audio_queue.empty()


class TestServerVadHook:
    """Forward-compat hook for the Phase 5 satellite-v2 protocol: a client
    that does its own VAD (`server_vad=False`) sends already-endpointed
    audio, so the recorder shouldn't run RMS/VAD endpointing over it. It may
    still stream several chunks per utterance, though, so unlike a naive
    "every chunk is an utterance" reading, the recorder accumulates chunks
    and only pushes them as one utterance when the client's `audio.flush`
    message arrives (relayed as the `FLUSH` sentinel on `chunk_q`) — matching
    the satellite-v2 message table's separate `audio.frame`/`audio.flush`
    types.
    """

    def test_server_vad_false_accumulates_until_flush(self):
        from core.audio import FLUSH, AudioCapture

        ac = AudioCapture(use_vad=False)
        chunk_q: "queue.Queue" = queue.Queue()
        session = SatelliteSession(id="sat-a", chunk_q=chunk_q, server_vad=False)

        import numpy as np

        chunk1 = np.ones(160, dtype=np.float32) * 0.1
        chunk2 = np.ones(160, dtype=np.float32) * 0.2
        chunk_q.put(chunk1)
        chunk_q.put(chunk2)
        chunk_q.put(FLUSH)
        chunk_q.put(None)

        ac.satellite_recorder_thread(session)

        pushed = ac.audio_queue.get_nowait()
        assert ac.audio_queue.empty()  # exactly one utterance, not two
        buf, _onset, _dbfs, _provisional, satellite_id, _endpoint_t = pushed[:6]
        assert len(buf) == len(chunk1) + len(chunk2)  # both chunks concatenated
        assert satellite_id == "sat-a"

    def test_server_vad_false_flush_with_no_audio_pushes_nothing(self):
        from core.audio import FLUSH, AudioCapture

        ac = AudioCapture(use_vad=False)
        chunk_q: "queue.Queue" = queue.Queue()
        session = SatelliteSession(id="sat-a", chunk_q=chunk_q, server_vad=False)
        chunk_q.put(FLUSH)
        chunk_q.put(None)

        ac.satellite_recorder_thread(session)

        assert ac.audio_queue.empty()

    def test_server_vad_false_second_utterance_after_flush_is_independent(self):
        from core.audio import FLUSH, AudioCapture

        ac = AudioCapture(use_vad=False)
        chunk_q: "queue.Queue" = queue.Queue()
        session = SatelliteSession(id="sat-a", chunk_q=chunk_q, server_vad=False)

        import numpy as np

        first = np.ones(160, dtype=np.float32) * 0.1
        second = np.ones(320, dtype=np.float32) * 0.2
        chunk_q.put(first)
        chunk_q.put(FLUSH)
        chunk_q.put(second)
        chunk_q.put(FLUSH)
        chunk_q.put(None)

        ac.satellite_recorder_thread(session)

        pushed = [ac.audio_queue.get_nowait(), ac.audio_queue.get_nowait()]
        assert ac.audio_queue.empty()
        assert len(pushed[0][0]) == len(first)
        assert len(pushed[1][0]) == len(second)

    def test_server_vad_false_still_honours_mic_gates(self):
        from core.audio import FLUSH, AudioCapture

        ac = AudioCapture(use_vad=False)
        ac.mic_globally_enabled = False
        chunk_q: "queue.Queue" = queue.Queue()
        session = SatelliteSession(id="sat-a", chunk_q=chunk_q, server_vad=False)

        import numpy as np

        chunk_q.put(np.ones(320, dtype=np.float32) * 0.1)
        chunk_q.put(FLUSH)
        chunk_q.put(None)

        ac.satellite_recorder_thread(session)

        assert ac.audio_queue.empty()

    def test_server_vad_true_is_the_default_and_unchanged(self):
        s = SatelliteSession(id="x", chunk_q=queue.Queue())
        assert s.server_vad is True


class _ScriptedEndpointer:
    """Duck-typed stand-in for `core.vad.VadEndpointer` (A0).

    Each `process()` call pops the next scripted state dict and applies it
    over the current attributes (unset keys carry over), like `FakeIterator`
    in `tests/test_audio_vad.py` but at the endpointer level rather than the
    raw `VADIterator` level — the recorder only ever touches the endpointer's
    public attributes, never the iterator underneath.
    """

    def __init__(self, script):
        self._script = list(script)
        self.processed = []
        self.speech_started = False
        self.soft_endpointed = False
        self.endpointed = False
        self.last_speech_samples = 0
        self.speech_onset = None
        self.voiced_rms = None
        self.reset_calls = 0

    def process(self, samples) -> None:
        self.processed.append(samples.copy())
        if not self._script:
            return
        state = self._script.pop(0)
        self.speech_started = state.get("speech_started", self.speech_started)
        self.soft_endpointed = state.get("soft_endpointed", self.soft_endpointed)
        self.endpointed = state.get("endpointed", self.endpointed)
        self.last_speech_samples = state.get("last_speech_samples", self.last_speech_samples)
        if self.speech_started and self.speech_onset is None:
            self.speech_onset = time.monotonic()

    def reset(self) -> None:
        self.reset_calls += 1
        self.speech_started = False
        self.soft_endpointed = False
        self.endpointed = False
        self.last_speech_samples = 0
        self.speech_onset = None
        self.voiced_rms = None


class TestVadEndpointing:
    """A0: the recorder's VAD path (`AudioCapture.satellite_recorder_thread`),
    driven by a scripted `_ScriptedEndpointer` in place of real Silero so the
    windowing/state transitions matter, not the model. `_build_endpointer` is
    monkeypatched per test rather than loading real Silero.
    """

    @pytest.mark.parametrize("manual_window", [True, False])
    def test_speech_onset_is_reported_only_during_manual_listening(self, manual_window):
        ac = AudioCapture(use_vad=False, min_utterance_ms=100)
        ac._use_vad_enabled = True
        ac.vad_min_speech_samples = 100
        ac._build_endpointer = lambda: _ScriptedEndpointer([
            {"speech_started": True}, {"speech_started": True},
        ])
        session = SatelliteSession(id="sat-a", chunk_q=queue.Queue(), control_sink=queue.Queue())
        session.manual_listen_deadline = time.monotonic() + 10 if manual_window else 0
        session.chunk_q.put(np.full(2000, 0.25, dtype=np.float32))
        session.chunk_q.put(np.full(2000, 0.25, dtype=np.float32))
        session.chunk_q.put(None)
        ac.satellite_recorder_thread(session)
        events = list(session.control_sink.queue)
        assert events == ([{"type": "satellite.manual_speech_started"}] if manual_window else [])

    def test_soft_endpoint_emits_one_provisional_per_pause_then_final(self):
        ac = AudioCapture(use_vad=False, min_utterance_ms=100, max_utterance_ms=10000)
        ac._use_vad_enabled = True
        ac.vad_min_speech_samples = 100  # low floor so the scripted span passes
        script = [
            {"speech_started": True},
            {"soft_endpointed": True},  # pause -> one provisional
            {},  # still paused -> debounced, no second provisional
            {"endpointed": True, "last_speech_samples": 5000},  # hard endpoint
        ]
        ac._build_endpointer = lambda: _ScriptedEndpointer(script)

        chunk_q: "queue.Queue" = queue.Queue()
        session = SatelliteSession(id="sat-a", chunk_q=chunk_q)
        chunk = np.zeros(2000, dtype=np.float32)
        for _ in range(4):
            chunk_q.put(chunk)
        chunk_q.put(None)

        ac.satellite_recorder_thread(session)

        results = []
        while not ac.audio_queue.empty():
            results.append(ac.audio_queue.get_nowait())

        assert [r[3] for r in results] == [True, False]  # one provisional, one final
        assert results[0][4] == results[1][4] == "sat-a"
        assert results[0][12] == results[1][12] == 1

    def test_committed_provisional_does_not_rearm_before_hard_endpoint(self):
        ac = AudioCapture(use_vad=False, min_utterance_ms=100, max_utterance_ms=10000)
        ac._use_vad_enabled = True
        ac.vad_min_speech_samples = 100
        script = [
            {"speech_started": True, "soft_endpointed": True},
            {"soft_endpointed": False},  # residue/resumed speech re-arms the debounce
            {"soft_endpointed": True},  # but the already committed turn must not repeat
            {"endpointed": True, "last_speech_samples": 5000},
        ]
        ac._build_endpointer = lambda: _ScriptedEndpointer(script)

        chunk_q: "queue.Queue" = queue.Queue()
        session = SatelliteSession(
            id="sat-a",
            chunk_q=chunk_q,
            provisional_committed_onset=time.monotonic(),
        )
        chunk = np.zeros(2000, dtype=np.float32)
        for _ in range(len(script)):
            chunk_q.put(chunk)
        chunk_q.put(None)

        ac.satellite_recorder_thread(session)

        results = []
        while not ac.audio_queue.empty():
            results.append(ac.audio_queue.get_nowait())

        assert [result[3] for result in results] == [False]  # authoritative endpoint only

    def test_committed_capture_resets_at_endpoint_and_next_soft_probe_is_immediate(self):
        ac = AudioCapture(use_vad=False, min_utterance_ms=100, max_utterance_ms=10000)
        ac._use_vad_enabled = True
        ac.vad_min_speech_samples = 100
        ac._build_endpointer = lambda: _ScriptedEndpointer([
            {"speech_started": True, "soft_endpointed": True},
            {"soft_endpointed": False},
            {"soft_endpointed": True},
            {"endpointed": True, "last_speech_samples": 5000},
            {"speech_started": True, "soft_endpointed": True},
            {"endpointed": True, "last_speech_samples": 5000},
        ])

        class CommitAfterFirstProbe(queue.Queue):
            reads = 0

            def get(self, *args, **kwargs):
                self.reads += 1
                if self.reads == 2:
                    first = ac.audio_queue.get_nowait()
                    assert first[3] and first[12] == 1
                    ac.commit_capture(session, first[12])
                return super().get(*args, **kwargs)

        session = SatelliteSession(id="sat-a", chunk_q=CommitAfterFirstProbe())
        for _ in range(6):
            session.chunk_q.put(np.zeros(2000, dtype=np.float32))
        session.chunk_q.put(None)
        ac.satellite_recorder_thread(session)
        new_soft = ac.audio_queue.get_nowait()
        new_final = ac.audio_queue.get_nowait()
        assert new_soft[3] is True and new_final[3] is False
        assert new_soft[12] == new_final[12] == 2
        assert ac.audio_queue.empty()
        assert session.vad_endpointer.reset_calls == 2

    def test_live_frames_stop_for_committed_capture_but_next_capture_starts(self):
        ac = AudioCapture(use_vad=False, min_utterance_ms=100, max_utterance_ms=10000)
        ac._use_vad_enabled = True
        ac.vad_min_speech_samples = 100
        ac._build_endpointer = lambda: _ScriptedEndpointer([
            {"speech_started": True}, {}, {"soft_endpointed": False},
            {"endpointed": True, "last_speech_samples": 5000},
            {"speech_started": True},
            {"endpointed": True, "last_speech_samples": 5000},
        ])

        class Worker:
            starts = []
            frames = []
            finals = []
            retired = []

            def start(self, _sid, _pcm, *, capture_id):
                self.starts.append(capture_id)

            def feed_frame(self, _sid, _pcm, *, capture_id):
                self.frames.append(capture_id)

            def finish(self, item):
                self.finals.append(item[12])
                return True

            def discard_capture(self, _sid, capture_id):
                self.retired.append(capture_id)

            def discard(self, _sid):
                pass

        class CommitAfterLivePartial(queue.Queue):
            reads = 0

            def get(self, *args, **kwargs):
                self.reads += 1
                if self.reads == 3:
                    ac.commit_capture(session, session.audio_capture_id)
                return super().get(*args, **kwargs)

        worker = Worker()
        ac.set_live_asr_backend(worker)
        session = SatelliteSession(id="sat-a", chunk_q=CommitAfterLivePartial())
        for _ in range(6):
            session.chunk_q.put(np.zeros(2000, dtype=np.float32))
        session.chunk_q.put(None)
        ac.satellite_recorder_thread(session)
        assert worker.starts == [1, 2]
        assert worker.frames == [1, 2]
        assert worker.finals == [2]
        assert worker.retired == [1]

    def test_live_asr_only_receives_vad_confirmed_speech(self):
        ac = AudioCapture(use_vad=False, min_utterance_ms=100, max_utterance_ms=10000)
        ac._use_vad_enabled = True
        ac.vad_min_speech_samples = 100
        ac._build_endpointer = lambda: _ScriptedEndpointer(
            [{}, {"speech_started": True}, {"endpointed": True, "last_speech_samples": 5000}]
        )

        class LiveWorker:
            def __init__(self):
                self.starts = []
                self.frames = []
                self.finals = []

            def start(self, satellite_id, pcm, *, capture_id=None):
                self.starts.append((satellite_id, pcm.copy()))

            def feed_frame(self, satellite_id, pcm, *, capture_id=None):
                self.frames.append((satellite_id, pcm.copy()))

            def finish(self, item):
                self.finals.append(item)
                return True

            def discard(self, _satellite_id):
                pass

        worker = LiveWorker()
        ac.set_live_asr_backend(worker)
        chunk_q: "queue.Queue" = queue.Queue()
        session = SatelliteSession(id="sat-a", chunk_q=chunk_q)
        chunk = np.ones(2000, dtype=np.float32) * 0.1
        for _ in range(3):
            chunk_q.put(chunk)
        chunk_q.put(None)

        ac.satellite_recorder_thread(session)

        assert len(worker.starts) == 1
        assert len(worker.frames) == 1
        assert len(worker.finals) == 1

    @pytest.mark.parametrize("use_vad", [True, False])
    def test_live_asr_waits_for_an_idle_wakeword_match(self, use_vad):
        ac = AudioCapture(use_vad=False, min_utterance_ms=100, max_utterance_ms=10000)
        ac._use_vad_enabled = use_vad
        ac.vad_min_speech_samples = 100
        ac.silence_chunks_needed = 1
        ac._build_endpointer = lambda: _ScriptedEndpointer(
            [{"speech_started": True}, {}, {"endpointed": True, "last_speech_samples": 5000}]
        ) if use_vad else None

        class WakewordBackend:
            def feed_pcm(self, _satellite_id, _pcm):
                return WakewordResult(False, 0.0)

            def reset(self, _satellite_id):
                pass

        class LiveWorker:
            def __init__(self):
                self.starts = []
                self.frames = []
                self.finals = []

            def start(self, satellite_id, pcm, *, capture_id=None):
                self.starts.append((satellite_id, pcm.copy()))

            def feed_frame(self, satellite_id, pcm, *, capture_id=None):
                self.frames.append((satellite_id, pcm.copy()))

            def finish(self, item):
                self.finals.append(item)
                return True

            def discard(self, _satellite_id):
                pass

        worker = LiveWorker()
        ac.set_live_asr_backend(worker)
        ac.set_wakeword_backend(WakewordBackend())
        session = SatelliteSession(id="sat-a", chunk_q=queue.Queue())
        chunk = np.ones(2000, dtype=np.float32) * 0.1
        session.chunk_q.put(chunk)
        session.chunk_q.put(chunk)
        session.chunk_q.put(np.zeros_like(chunk))
        session.chunk_q.put(None)

        ac.satellite_recorder_thread(session)

        assert worker.starts == []
        assert worker.frames == []
        assert worker.finals == []

    def test_stereo_utterance_selects_one_best_channel_after_endpointing(self):
        ac = AudioCapture(use_vad=False, min_utterance_ms=100, max_utterance_ms=10000)
        ac._use_vad_enabled = True
        ac.vad_min_speech_samples = 100
        endpointer = _ScriptedEndpointer(
            [
                {"speech_started": True},
                {"endpointed": True, "last_speech_samples": 5000},
            ]
        )
        ac._build_endpointer = lambda: endpointer
        chunk_q: "queue.Queue" = queue.Queue()
        session = SatelliteSession(id="sat-a", chunk_q=chunk_q)
        chunk = np.column_stack(
            (np.full(2000, 0.1, dtype=np.float32), np.full(2000, 0.5, dtype=np.float32))
        )
        chunk_q.put(chunk)
        chunk_q.put(chunk)
        chunk_q.put(None)

        ac.satellite_recorder_thread(session)

        buf, *_ = ac.audio_queue.get_nowait()
        assert buf.shape == (4000,)
        assert np.allclose(buf, 0.5)
        assert np.allclose(endpointer.processed[0], 0.5)

    def test_wakeword_receives_preroll_and_each_speech_chunk_once(self):
        received = []

        class Backend:
            def feed_pcm(self, _satellite_id, samples):
                received.append(samples.copy())
                return WakewordResult(False, 0.0)

            def reset(self, _satellite_id):
                pass

        ac = AudioCapture(use_vad=False)
        ac._use_vad_enabled = True
        ac._build_endpointer = lambda: _ScriptedEndpointer([{}, {"speech_started": True}, {}, {}])
        ac.set_wakeword_backend(Backend())
        session = SatelliteSession(id="sat-a", chunk_q=queue.Queue())
        chunks = [np.full(3200, value, dtype=np.float32) for value in (0, 0.1, 0.2, 0.3)]
        for chunk in chunks:
            session.chunk_q.put(chunk)
        session.chunk_q.put(None)
        ac.satellite_recorder_thread(session)

        np.testing.assert_array_equal(np.concatenate(received), np.concatenate(chunks))

    @pytest.mark.parametrize("candidate,verify", [(True, True), (True, False), (False, True)])
    def test_short_voiced_name_reaches_final_asr_only_for_verification(self, candidate, verify):
        ac = AudioCapture(use_vad=False)
        ac._use_vad_enabled = True
        ac._build_endpointer = lambda: _ScriptedEndpointer([
            {"speech_started": True}, {"endpointed": True, "last_speech_samples": 3008},
        ])
        session = SatelliteSession(id="sat-a", chunk_q=queue.Queue())
        if candidate:
            class Backend:
                def reset(self, _satellite_id):
                    pass

            ac.set_wakeword_backend(Backend())
            ac.wake_candidates.verify_asr_wakeword = verify
            session.kws_candidate = True
        for _ in range(2):
            session.chunk_q.put(np.full(4800, 0.1, dtype=np.float32))
        session.chunk_q.put(None)
        ac.satellite_recorder_thread(session)

        if candidate and verify:
            final = ac.audio_queue.get_nowait()
            assert final[7] and not final[3] and not final[10]
        assert ac.audio_queue.empty()

    def test_wakeword_match_discards_pre_wake_room_audio(self):
        class Endpointer:
            def __init__(self):
                self.speech_started = False
                self.soft_endpointed = False
                self.endpointed = False
                self.last_speech_samples = 0
                self.speech_onset = None
                self.voiced_rms = None

            def process(self, samples) -> None:
                self.speech_started = True
                self.last_speech_samples = len(samples)
                self.endpointed = samples[0] == 9.0

            def reset(self) -> None:
                self.speech_started = False
                self.soft_endpointed = False
                self.endpointed = False
                self.last_speech_samples = 0

        class WakewordBackend:
            def feed_pcm(self, _satellite_id, samples):
                return WakewordResult(samples[0] == 7.0, 0.9)

            def reset(self, _satellite_id) -> None:
                pass

        ac = AudioCapture(use_vad=False, min_utterance_ms=100, max_utterance_ms=10000)
        ac._use_vad_enabled = True
        ac.vad_min_speech_samples = 100
        ac._build_endpointer = Endpointer
        ac.set_wakeword_backend(WakewordBackend())
        session = SatelliteSession(id="sat-a", chunk_q=queue.Queue())
        detected = threading.Event()
        ac.set_wakeword_detected_callback(lambda _id: detected.set())
        recorder = threading.Thread(target=ac.satellite_recorder_thread, args=(session,))
        recorder.start()
        for value in range(1, 8):
            session.chunk_q.put(np.full(3200, value, dtype=np.float32))
        assert detected.wait(timeout=1)
        ac.resolve_wakeword_candidate(session, session.kws_capture_id, True)
        for value in range(8, 10):
            session.chunk_q.put(np.full(3200, value, dtype=np.float32))
        session.chunk_q.put(None)
        recorder.join(timeout=1)
        assert not recorder.is_alive()

        verification, *_ = ac.audio_queue.get_nowait()
        buf, *_ = ac.audio_queue.get_nowait()
        assert verification.size == 20000
        # The one-second pre-roll keeps chunks 3-7; chunks 1-2 precede the
        # wakeword and must never reach ASR with the command.
        assert buf[0] == 3.0
        assert buf[-1] == 9.0

    def test_hard_endpoint_keeps_its_vad_onset_when_tts_starts_after_soft_probe(self):
        ac = AudioCapture(use_vad=False, min_utterance_ms=100, max_utterance_ms=10000)
        ac._use_vad_enabled = True
        ac.vad_min_speech_samples = 100
        # The old RMS fallback would immediately finalise its accumulated buffer
        # after TTS began, but assign a new onset to that duplicate utterance.
        ac.tts_max_utterance_samples = 1000
        script = [
            {"speech_started": True},
            {"soft_endpointed": True},
            {"endpointed": True, "last_speech_samples": 5000},
        ]
        chunk_q: "queue.Queue" = queue.Queue()
        session = SatelliteSession(id="sat-a", chunk_q=chunk_q)

        class TtsStartingEndpointer(_ScriptedEndpointer):
            def process(self, samples) -> None:
                super().process(samples)
                if self.soft_endpointed:
                    session.tts_active.set()

        ac._build_endpointer = lambda: TtsStartingEndpointer(script)
        chunk = np.zeros(2000, dtype=np.float32)
        for _ in range(3):
            chunk_q.put(chunk)
        chunk_q.put(None)

        ac.satellite_recorder_thread(session)

        results = []
        while not ac.audio_queue.empty():
            results.append(ac.audio_queue.get_nowait())

        assert [r[3] for r in results] == [True, False]
        assert results[0][1] == results[1][1]

    def test_soft_endpoint_probes_short_wake_phrase_below_normal_minimum(self):
        ac = AudioCapture(use_vad=False, min_utterance_ms=1500, max_utterance_ms=10000)
        ac._use_vad_enabled = True
        script = [
            {"speech_started": True},
            {"soft_endpointed": True},
        ]
        ac._build_endpointer = lambda: _ScriptedEndpointer(script)

        chunk_q: "queue.Queue" = queue.Queue()
        session = SatelliteSession(id="sat-a", chunk_q=chunk_q)
        # 500ms: enough for a short wake probe, below the normal 1.5s floor.
        chunk = np.zeros(4000, dtype=np.float32)
        chunk_q.put(chunk)
        chunk_q.put(chunk)
        chunk_q.put(None)

        ac.satellite_recorder_thread(session)

        result = ac.audio_queue.get_nowait()
        assert result[0].size == 8000
        assert result[3] is True
        assert result[4] == "sat-a"
        assert ac.audio_queue.empty()

    def test_speech_onset_emits_one_wake_only_probe_without_a_pause(self):
        ac = AudioCapture(use_vad=False, min_utterance_ms=1500, max_utterance_ms=10000)
        ac._use_vad_enabled = True
        ac._build_endpointer = lambda: _ScriptedEndpointer([{"speech_started": True}, {}])

        chunk_q: "queue.Queue" = queue.Queue()
        session = SatelliteSession(id="sat-a", chunk_q=chunk_q)
        # Start the probe clock in the past to test the recorder decision without
        # sleeping for the production 600 ms delay.
        session.early_wake_probe_started_at = time.monotonic() - ac.early_wake_probe_seconds
        chunk_q.put(np.zeros(2000, dtype=np.float32))
        chunk_q.put(None)

        ac.satellite_recorder_thread(session)

        result = ac.audio_queue.get_nowait()
        assert result[3] is True
        assert result[6] is True
        assert session.early_wake_probe_emitted is True
        assert ac.audio_queue.empty()

    def test_endpointer_reset_after_hard_endpoint_prevents_stale_duplicate(self):
        ac = AudioCapture(use_vad=False, min_utterance_ms=100, max_utterance_ms=10000)
        ac._use_vad_enabled = True
        ac.vad_min_speech_samples = 100
        script = [
            {"speech_started": True},
            {"endpointed": True, "last_speech_samples": 5000},  # commits + resets
            {},  # post-reset: speech_started is False again, nothing to commit
        ]
        ac._build_endpointer = lambda: _ScriptedEndpointer(script)

        chunk_q: "queue.Queue" = queue.Queue()
        session = SatelliteSession(id="sat-a", chunk_q=chunk_q)
        chunk = np.zeros(2000, dtype=np.float32)
        for _ in range(3):
            chunk_q.put(chunk)
        chunk_q.put(None)

        ac.satellite_recorder_thread(session)

        results = []
        while not ac.audio_queue.empty():
            results.append(ac.audio_queue.get_nowait())

        assert len(results) == 1  # not a second, stale commit from leftover state
        assert session.vad_endpointer.reset_calls == 1
        assert session.early_wake_probe_emitted is False
        assert session.early_wake_probe_started_at == 0.0

    def test_two_satellites_get_independent_endpointer_instances(self):
        ac = AudioCapture(use_vad=False)
        ac._use_vad_enabled = True
        built = []

        def fake_build():
            ep = _ScriptedEndpointer([])
            built.append(ep)
            return ep

        ac._build_endpointer = fake_build

        session_a = SatelliteSession(id="sat-a", chunk_q=queue.Queue())
        session_b = SatelliteSession(id="sat-b", chunk_q=queue.Queue())
        session_a.chunk_q.put(None)
        session_b.chunk_q.put(None)

        ac.satellite_recorder_thread(session_a)
        assert "sat-a" not in ac._live_endpointers  # cleaned up on thread exit
        ac.satellite_recorder_thread(session_b)
        assert "sat-b" not in ac._live_endpointers

        assert len(built) == 2
        assert session_a.vad_endpointer is not session_b.vad_endpointer

    def test_concurrent_satellites_endpoint_independently(self):
        # Two satellites, each with a distinct scripted pause pattern, run on
        # real threads at once — a shared endpointer (the pre-A0 singleton
        # design) would corrupt one satellite's state machine with the
        # other's window sequence. `_build_endpointer` is keyed off the
        # calling thread's name (set to the satellite id below) so each
        # thread gets its own script deterministically despite the race.
        ac = AudioCapture(use_vad=False, min_utterance_ms=100, max_utterance_ms=10000)
        ac._use_vad_enabled = True
        ac.vad_min_speech_samples = 100

        scripts_by_thread = {
            "sat-a": [
                {"speech_started": True},
                {"endpointed": True, "last_speech_samples": 5000},
            ],
            "sat-b": [
                {"speech_started": True},
                {"soft_endpointed": True},
            ],
        }
        ac._build_endpointer = lambda: _ScriptedEndpointer(
            scripts_by_thread[threading.current_thread().name]
        )

        session_a = SatelliteSession(id="sat-a", chunk_q=queue.Queue())
        session_b = SatelliteSession(id="sat-b", chunk_q=queue.Queue())
        chunk = np.zeros(2000, dtype=np.float32)
        for session in (session_a, session_b):
            session.chunk_q.put(chunk)
            session.chunk_q.put(chunk)
            session.chunk_q.put(None)

        t_a = threading.Thread(target=ac.satellite_recorder_thread, args=(session_a,), name="sat-a")
        t_b = threading.Thread(target=ac.satellite_recorder_thread, args=(session_b,), name="sat-b")
        t_a.start()
        t_b.start()
        t_a.join(timeout=2)
        t_b.join(timeout=2)

        by_sat: dict = {}
        while not ac.audio_queue.empty():
            buf, onset, db, provisional, sid, endpoint_t = ac.audio_queue.get_nowait()[:6]
            by_sat.setdefault(sid, []).append(provisional)

        assert by_sat["sat-a"] == [False]  # hard endpoint only
        assert by_sat["sat-b"] == [True]  # still paused mid-utterance, provisional only
        assert session_a.vad_endpointer is not session_b.vad_endpointer
