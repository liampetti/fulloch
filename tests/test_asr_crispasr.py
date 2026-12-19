"""CrispASR GGUF ASR adapter contract tests (no native runtime/model required)."""

from queue import Queue
from unittest.mock import Mock

import numpy as np
import pytest

import core.asr_crispasr as asr  # noqa: E402
from core.asr import AsrInput, stream_generator
from core.asr_crispasr import CrispASRPipelineWrapper  # noqa: E402
from core.backends import ASR, get_loader, get_module, get_spec


class _Worker:
    def __init__(self):
        self.calls = []

    def call(self, command, **payload):
        self.calls.append((command, payload))
        return "hey atticus turn on the kitchen lights"


def test_pipeline_transcribes_with_context_and_tracks_duration():
    worker = _Worker()
    pipe = CrispASRPipelineWrapper(worker, language="English")
    pipe.context = "Technical terms: Atticus"

    out = pipe(np.zeros(16000, dtype=np.float32))

    assert out == [{"text": "hey atticus turn on the kitchen lights"}]
    command, payload = worker.calls[0]
    assert command == "transcribe"
    assert payload["language"] == "English"
    assert payload["context"] == "Technical terms: Atticus"
    assert payload["audio"].dtype == np.float32
    assert pipe.last_transcribe_seconds is not None


@pytest.mark.parametrize("backend", ["cohere", "cohere-nano", "cohere-nano-cpu"])
def test_cohere_loader_and_queued_turns(monkeypatch, backend):
    worker = _Worker()
    factory = Mock(return_value=worker)
    monkeypatch.setattr(asr, "CrispASRWorker", factory)
    pipe = get_loader(ASR, backend)(language="French", lib_dir="runtime", num_threads=2)
    factory.assert_called_once_with(
        model_path=get_spec(ASR, backend).default_model, backend="cohere_v2", lib_dir="runtime", num_threads=2,
        **({"cpu_only": True} if backend == "cohere-nano-cpu" else {}),
    )
    assert get_module(ASR, backend).stream_generator is stream_generator
    assert not pipe.supports_context_hint
    pcm = np.linspace(-0.5, 0.5, 16000)
    queue = Queue()
    queue.put((pcm, 0, None, False, "kitchen", None, False, True))
    queue.put((pcm, 0, None, False, "learn:lesson"))
    queue.put((pcm, 0))
    queue.put(None)
    turns = stream_generator(queue, verification_context="Atticus", learning_context=lambda _: "Bonjour")
    assert len(list(pipe(turns))) == 3
    assert [payload["language"] for _, payload in worker.calls] == ["fr", "auto", "fr"]
    for _, payload in worker.calls:
        assert payload["context"] == ""
        assert payload["audio"].dtype == np.float32
        np.testing.assert_array_equal(payload["audio"], np.pad(pcm.astype(np.float32), 1600))


@pytest.mark.parametrize(("language", "samples", "expected"), [
    (None, 16000, "en"), ("auto", 63999, "en"), (None, 64000, "auto"),
    ("zh-CN", 16000, "zh"), ("pt_BR", 80000, "pt"), ("Japanese", 80000, "ja"),
])
def test_cohere_language_and_custom_path(monkeypatch, language, samples, expected):
    factory = Mock(return_value=_Worker())
    monkeypatch.setattr(asr, "CrispASRWorker", factory)
    pipe = asr.load_cohere_nano_asr_model("custom.gguf", language=language)
    assert factory.call_args.kwargs["model_path"] == "custom.gguf"
    pipe(np.zeros(samples))
    assert pipe.worker.calls[0][1]["language"] == expected


def test_cohere_rejects_unsupported_language_before_load():
    with pytest.raises(ValueError, match="asr_language"):
        asr.load_cohere_asr_model(language="Russian")


def test_assistant_uses_registered_cohere_loader_without_prompt_bias(monkeypatch):
    from core import assistant

    monkeypatch.setattr(assistant, "AudioCapture", Mock())
    factory = Mock(return_value=_Worker())
    monkeypatch.setattr(asr, "CrispASRWorker", factory)
    host = assistant.Assistant(
        wakeword="hey atticus", asr_context_terms=["lights on"],
        models={"asr": {"backend": "cohere-nano"}, "llm": {"backend": "none"}},
    )
    # Stop at the next domain; only exercise the ASR part of model startup.
    def load_module(domain, backend):
        if domain == "tts":
            raise RuntimeError("reached TTS")
        return get_module(domain, backend)

    monkeypatch.setattr(assistant, "get_module", load_module)
    with pytest.raises(RuntimeError, match="reached TTS"):
        host._load_models()
    assert factory.call_args.kwargs["backend"] == "cohere_v2"
    assert host.asr_stream_generator is stream_generator
    assert host.asr_pipe.context == host._asr_verification_context == ""
    assert not host._is_context_echo("lights on")


def test_qwen_wake_verification_unwraps_queued_audio():
    pipe = CrispASRPipelineWrapper(_Worker(), language="English")
    pipe(AsrInput(np.zeros(16000), "Atticus"))
    assert pipe.worker.calls[0][1]["context"] == "Atticus"


@pytest.mark.parametrize("bundled", [True, False])
def test_cohere_nano_cpu_uses_cpu_runtime(monkeypatch, tmp_path, bundled):
    runtime = tmp_path / "crispasr-python"
    if bundled:
        runtime.mkdir()
    factory = Mock(return_value=_Worker())
    monkeypatch.setattr(asr, "CPU_LIB_DIR", str(runtime))
    monkeypatch.setattr(asr, "CrispASRWorker", factory)
    get_loader(ASR, "cohere-nano-cpu")()
    assert factory.call_args.kwargs["lib_dir"] == (str(runtime) if bundled else "./data/models/crispasr-python")
    assert factory.call_args.kwargs["cpu_only"] is True


@pytest.mark.parametrize("backend", ["qwen-gguf", "cohere", "cohere-nano", "cohere-nano-cpu"])
def test_pipeline_restarts_dead_worker_once(monkeypatch, backend):
    class DeadWorker:
        alive = False

        def __init__(self):
            self.closed = False

        def call(self, *args, **kwargs):
            raise RuntimeError("worker exited")

        def close(self):
            self.closed = True

    class ReplacementWorker:
        alive = True

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.calls = []

        def call(self, command, **payload):
            self.calls.append((command, payload))
            return "recovered"

    dead = DeadWorker()
    created = []

    def make_worker(**kwargs):
        instance = ReplacementWorker(**kwargs)
        created.append(instance)
        return instance

    monkeypatch.setattr(asr, "CrispASRWorker", Mock(return_value=dead))
    pipe = get_loader(ASR, backend)("model.gguf", lib_dir="runtime")
    monkeypatch.setattr(asr, "CrispASRWorker", make_worker)

    assert pipe(np.zeros(8, dtype=np.float32)) == [{"text": "recovered"}]
    assert dead.closed is True
    assert created[0].calls[0][0] == "transcribe"
    assert created[0].kwargs["backend"] == ("qwen3" if backend == "qwen-gguf" else "cohere_v2")
    assert created[0].kwargs.get("cpu_only", False) == (backend == "cohere-nano-cpu")
