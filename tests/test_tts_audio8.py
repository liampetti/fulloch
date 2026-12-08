"""Contract tests for the experimental Audio8 TTS adapter."""

import importlib
import queue
import sys
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import core.tts_audio8 as tts  # noqa: E402


def test_load_tts_uses_cuda_bfloat16(monkeypatch):
    calls = {}

    class Model:
        def eval(self):
            return self

        def to(self, device):
            assert device == "cuda"
            return self

    class Processor:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls["processor"] = (model_id, kwargs)
            return cls()

    class AutoModel:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls["model"] = (model_id, kwargs)
            return Model()

    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoModel=AutoModel, AutoProcessor=Processor)
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True), bfloat16="bf16"),
    )

    tts.load_tts()

    assert calls["processor"] == (
        "Edge0/Audio8-TTS-Realistic-Air",
        {"trust_remote_code": True, "revision": None},
    )
    assert calls["model"] == (
        "Edge0/Audio8-TTS-Realistic-Air",
        {"trust_remote_code": True, "dtype": "bf16", "revision": None},
    )


def test_audio8_stream_decodes_and_chunks_pcm(monkeypatch):
    calls = {}

    class Tensor:
        def __init__(self, values):
            self.values = np.asarray(values, dtype=np.float32)

        def to(self, _device):
            return self

        def __getitem__(self, item):
            return Tensor(self.values[item])

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    class Processor:
        def __call__(self, **kwargs):
            calls["processor"] = kwargs
            return {"input_ids": Tensor([1])}

    class Model:
        device = "cuda"

        def generate(self, **kwargs):
            calls["generate"] = kwargs
            return SimpleNamespace(codes="codes")

        def decode_audio(self, codes):
            assert codes == "codes"
            return Tensor([[0.1, 0.2, 0.3]]), [3]

    monkeypatch.setattr(tts, "_processor", Processor())
    monkeypatch.setattr(tts, "_model", Model())
    monkeypatch.setattr(tts, "_torch", SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setattr(tts, "_CHUNK_SAMPLES", 2)

    chunks = list(tts._stream("Hello", (Path("voice.wav"), "Reference text.")))

    assert calls["processor"]["reference_audio"] == ["voice.wav"]
    assert calls["processor"]["reference_text"] == ["Reference text."]
    assert calls["generate"]["max_new_tokens"] == 1024
    np.testing.assert_allclose(chunks[0], [0.1, 0.2])
    np.testing.assert_allclose(chunks[1], [0.3])


def test_audio8_fragments_are_bounded_without_dropping_text(monkeypatch):
    monkeypatch.setattr(tts, "_MAX_SYNTHESIS_CHARS", 20)
    text = "First sentence. " + "longword " * 15 + "End. " + "中" * 55
    fragments = list(tts._synthesis_fragments(text))

    assert fragments[0] == "First sentence."
    assert all(0 < len(fragment) <= 20 for fragment in fragments)
    assert "".join("".join(fragments).split()) == "".join(text.split())


def test_audio8_cancellation_stops_generation_and_skips_decode(monkeypatch):
    session = tts.TtsSession()

    class Model:
        device = "cuda"

        def generate(self, **kwargs):
            criterion = kwargs["stopping_criteria"][0]
            assert not criterion(None, None)
            session.stop()
            assert criterion(None, None)
            return SimpleNamespace(codes="partial")

        def decode_audio(self, _codes):
            raise AssertionError("Cancelled audio must not be decoded")

    monkeypatch.setattr(tts, "_processor", lambda **_kwargs: {})
    monkeypatch.setattr(tts, "_model", Model())
    monkeypatch.setattr(tts, "_torch", SimpleNamespace(inference_mode=nullcontext))
    assert list(tts._stream("Hello", (Path("voice.wav"), "Reference"), session)) == []


@pytest.mark.parametrize("backend", ["tts_audio8", "tts_pocket_onnx", "tts_pocket"])
def test_worker_survives_abandoned_playback_with_full_output_queue(backend, monkeypatch):
    module = importlib.import_module(f"core.{backend}")
    chunk = np.zeros(1, dtype=np.float32)
    queue_filled = threading.Event()

    def stream(text, *_args):
        if text == "First":
            for index in range(12):
                if index == 9:
                    queue_filled.set()
                yield chunk
        else:
            yield chunk

    monkeypatch.setattr(module, "_stream", stream)
    voice = Path("voice.wav")
    if backend == "tts_pocket":
        monkeypatch.setattr(module, "_select_job_model", lambda job: (None, job.voice_state))

    def fail_playback():
        assert queue_filled.wait(5.0)
        raise RuntimeError("playback failed")

    class BrokenSink:
        def put(self, _item):
            fail_playback()

    session = module.TtsSession()
    with pytest.raises(RuntimeError, match="playback failed"):
        if backend == "tts_pocket":
            module.speak_stream("First", voice, session=session, sink=BrokenSink())
        else:
            module.speak_stream("First", voice, session=session, on_first_audio=fail_playback)
    assert not session.active

    result = queue.Queue()
    threading.Thread(
        target=lambda: result.put(module.synthesize("Second", voice)), daemon=True,
    ).start()
    chunks, rate = result.get(timeout=5.0)
    assert len(chunks) == 1 and chunks[0] is chunk
    assert rate == module.SAMPLE_RATE
