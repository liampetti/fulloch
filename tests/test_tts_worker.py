"""Regression test for the shared TTS worker surviving a mid-stream barge-in.

`core/tts.py` runs every generation on a single long-lived worker thread.
A barge-in cancels the in-flight job mid-stream; if the consumer walked away
from its bounded output queue, the worker would wedge on its next
`queue.put(...)` (most insidiously the final `None` sentinel in its
`finally`) and — since that one worker serves all future speech — the
assistant would go permanently mute after the first barge-in.

The tests stub the model and use the real worker, playback consumer, and
satellite queue.
"""

import queue
import sys
import threading
import time
import types


def _fake_torch():
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bfloat16"
    torch.set_float32_matmul_precision = lambda *a, **k: None
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    return torch


def _fake_qwen():
    qwen = types.ModuleType("qwen_tts")

    class _FakeModel:
        @classmethod
        def from_pretrained(cls, *a, **k):
            return cls()

        def enable_streaming_optimizations(self, *a, **k):
            pass

        def create_voice_clone_prompt(self, *a, **k):
            return object()

        def stream_generate_voice_clone(self, text, voice_clone_prompt=None, **kw):
            # Overridden per-test via `tts.model.stream_generate_voice_clone`.
            yield (b"chunk", 16000)

    qwen.Qwen3TTSModel = _FakeModel
    return qwen


def _import_tts():
    """Import `core.tts` with torch / qwen_tts faked so no GPU model loads.

    torch and qwen_tts are faked only for the duration of the import, then
    the originals are restored so the rest of the suite keeps the real
    modules.
    """
    # Other tests (e.g. test_assistant_ack) install a lightweight `core.tts`
    # stub into sys.modules that lacks the worker. Drop it so we load the
    # real module with `_worker_loop`.
    existing = sys.modules.get("core.tts")
    if existing is not None and not hasattr(existing, "_worker_loop"):
        del sys.modules["core.tts"]

    saved = {name: sys.modules.get(name) for name in ("torch", "qwen_tts")}
    sys.modules["torch"] = _fake_torch()
    sys.modules["qwen_tts"] = _fake_qwen()
    try:
        import core.tts as tts  # noqa: E402
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod

    # The model load is deferred behind load_tts() now — call it so the
    # module-global `model` is populated with the fake before the worker runs.
    tts.load_tts()
    return tts


def test_generation_leaves_language_selection_to_qwen():
    tts = _import_tts()
    calls = []

    def fake_gen(text, voice_clone_prompt=None, **kwargs):
        calls.append((text, kwargs))
        yield (b"chunk", 16000)

    tts.model.stream_generate_voice_clone = fake_gen
    tts.synthesize("Bonjour tout le monde", object())

    assert calls
    assert "language" not in calls[0][1]


def test_repeated_barge_ins_keep_worker_alive():
    """Interrupt a full output queue and verify each subsequent job runs."""
    tts = _import_tts()
    for attempt in range(3):
        generated = []
        queue_filled = threading.Event()
        resume_playback = threading.Event()
        session = tts.TtsSession()

        def fake_gen(text, generated=generated, queue_filled=queue_filled, **_kwargs):
            if text != "long":
                yield ("next", 16000)
                return
            for i in range(50):
                generated.append(i)
                # Playback has taken the first chunk and is held in the
                # callback; the next five chunks fill the bounded queue.
                if i == 6:
                    queue_filled.set()
                yield ([0.0], 16000)

        tts.model.stream_generate_voice_clone = fake_gen
        sink = queue.Queue()
        playback = threading.Thread(
            target=tts.speak_stream,
            args=("long", object()),
            kwargs={"session": session, "sink": sink, "on_first_audio": resume_playback.wait},
            daemon=True,
        )
        playback.start()
        try:
            assert queue_filled.wait(5.0)
            session.stop()
        finally:
            resume_playback.set()
        playback.join(timeout=5.0)
        assert not playback.is_alive(), f"playback hung on barge-in #{attempt}"
        assert sink.get_nowait() == ("cancel",)
        assert sink.empty()
        assert 7 <= len(generated) < 50

        result = queue.Queue()
        next_job = threading.Thread(
            target=lambda result=result: result.put(tts.synthesize("next", object())),
            daemon=True,
        )
        next_job.start()
        assert result.get(timeout=5.0) == (["next"], 16000)


def test_speak_stream_returns_estimated_playback_end():
    """speak_stream must return playback-start + audio-duration, not just
    "now" — generation finishing doesn't mean the audio has actually finished
    playing on the browser. Regression coverage
    for the follow-up-window bug: arming the window at generation-finish
    time let it silently expire while a long reply was still playing."""
    tts = _import_tts()
    sample_rate = 16000

    def fake_gen(text, voice_clone_prompt=None, **kw):
        # 3 chunks of 1 second each of audio at 16kHz.
        for _ in range(3):
            yield ([0.0] * sample_rate, sample_rate)

    tts.model.stream_generate_voice_clone = fake_gen
    sink: "queue.Queue" = queue.Queue()
    t_before = time.monotonic()
    playback_end = tts.speak_stream("hello", object(), session=tts.TtsSession(), sink=sink)
    t_after = time.monotonic()

    # 3 seconds of audio; generation itself (a python loop over lists) takes
    # a negligible fraction of that, so the estimate must land close to 3s
    # in the future — nowhere near "now" (which is what generation-finish
    # time would give).
    assert playback_end >= t_before + 2.9
    assert playback_end <= t_after + 3.1


def test_speak_stream_sends_cancel_not_end_on_barge_in():
    """Regression coverage for the "Always Listen doesn't stop playback" bug:
    a barge-in used to leave "end" as the final message, which the client
    treats as a no-op — already-scheduled audio just kept playing. Mid-stream
    cancellation must now emit "cancel" instead, so the client actually stops
    it."""
    tts = _import_tts()

    def fake_gen(text, voice_clone_prompt=None, **kw):
        for _ in range(50):
            yield ([0.0] * 100, 16000)

    tts.model.stream_generate_voice_clone = fake_gen
    sink: "queue.Queue" = queue.Queue()
    session = tts.TtsSession()
    # Cancel between receiving the first synthesized chunk and sending it to
    # the satellite. The repeated-barge-in test covers a full worker queue.
    t = threading.Thread(
        target=tts.speak_stream,
        args=("hello", object()),
        kwargs={"session": session, "on_first_audio": session.stop, "sink": sink},
        daemon=True,
    )
    t.start()
    t.join(timeout=5.0)
    assert not t.is_alive(), "speak_stream did not wind down after cancel"

    kinds = []
    while True:
        try:
            kinds.append(sink.get_nowait()[0])
        except queue.Empty:
            break
    assert "cancel" in kinds
    assert "end" not in kinds
