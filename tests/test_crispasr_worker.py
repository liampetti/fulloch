"""CrispASR worker process isolation tests."""

import base64
import json
from unittest.mock import Mock

import core.crispasr_worker as worker  # noqa: E402


class _Connection:
    def __init__(self):
        self.messages = [("ready", None)]

    def recv(self):
        return self.messages.pop(0)

    def send(self, message):
        self.messages.append((True, message[0]))

    def close(self):
        pass

    def poll(self, _timeout):
        return bool(self.messages)


class _Listener:
    connection = _Connection()

    def __init__(self, address, family, authkey):
        self.address = address
        self._listener = self
        self._socket = self

    def settimeout(self, _timeout):
        pass

    def accept(self):
        return self.connection

    def close(self):
        pass


class _Process:
    def __init__(self, args, cwd, env, **kwargs):
        self.args = args
        self.cwd = cwd
        self.env = env

    def poll(self):
        return 0


class _LiveProcess:
    def poll(self):
        return None


class _StreamConnection:
    def __init__(self):
        self.sent = []
        self.messages = [("stream", "one"), ("stream", "two"), ("done", None)]

    def send(self, message):
        self.sent.append(message)

    def recv(self):
        return self.messages.pop(0)

    def poll(self, _timeout):
        return bool(self.messages)


class _BrokenStreamConnection(_StreamConnection):
    def recv(self):
        raise EOFError


def test_worker_uses_module_subprocess_not_multiprocessing_spawn(monkeypatch, tmp_path):
    runtime = tmp_path / "runtime" / "crispasr"
    runtime.mkdir(parents=True)
    (runtime / "__init__.py").touch()
    created = {}

    def popen(*args, **kwargs):
        created["process"] = _Process(*args, **kwargs)
        return created["process"]

    monkeypatch.setattr(worker, "Listener", _Listener)
    monkeypatch.setattr(worker.subprocess, "Popen", popen)
    cuda_lib = tmp_path / "site-packages" / "nvidia" / "cuda_runtime" / "lib"
    cuda_lib.mkdir(parents=True)
    monkeypatch.setattr(worker.site, "getsitepackages", lambda: [str(cuda_lib.parents[2])])

    instance = worker.CrispASRWorker(model_path="model.gguf", lib_dir=runtime.parent, backend="qwen3")

    assert created["process"].args[1:3] == ["-m", "core.crispasr_worker"]
    assert "--worker" in created["process"].args
    assert str(cuda_lib) in created["process"].env["LD_LIBRARY_PATH"]
    assert created["process"].env["GGML_CUDA_DISABLE_GRAPHS"] == "1"
    instance.close()


def test_cpu_only_worker_disables_gpu_in_environment_and_session(monkeypatch, tmp_path):
    runtime = tmp_path / "runtime" / "crispasr"
    runtime.mkdir(parents=True)
    (runtime / "__init__.py").touch()
    monkeypatch.setattr(_Listener, "connection", _Connection())
    monkeypatch.setattr(worker, "Listener", _Listener)
    monkeypatch.setattr(worker.subprocess, "Popen", _Process)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    instance = worker.CrispASRWorker(
        model_path="model.gguf", lib_dir=runtime.parent, backend="cohere_v2", cpu_only=True,
    )
    process = instance._process
    assert process.env["CUDA_VISIBLE_DEVICES"] == ""
    encoded = next(arg for arg in process.args if arg.startswith("--settings="))
    settings = json.loads(base64.urlsafe_b64decode(encoded.split("=", 1)[1]))
    instance.close()
    binding = Mock()
    monkeypatch.setitem(worker.sys.modules, "crispasr", binding)
    monkeypatch.syspath_prepend(settings["lib_dir"])
    connection = Mock()
    connection.recv.return_value = ("close", {})
    worker._run(connection, settings)
    assert binding.Session.call_args.kwargs["use_gpu"] is False


def test_direct_tts_worker_requests_streaming_session(monkeypatch, tmp_path):
    runtime = tmp_path / "runtime" / "crispasr"
    runtime.mkdir(parents=True)
    (runtime / "__init__.py").touch()
    created = {}

    def popen(*args, **kwargs):
        created["process"] = _Process(*args, **kwargs)
        return created["process"]

    _Listener.connection = _Connection()
    monkeypatch.setattr(worker, "Listener", _Listener)
    monkeypatch.setattr(worker.subprocess, "Popen", popen)

    instance = worker.CrispASRWorker(
        model_path="model.gguf", lib_dir=runtime.parent, direct_tts=True
    )

    settings_arg = next(arg for arg in created["process"].args if arg.startswith("--settings="))
    settings = json.loads(base64.urlsafe_b64decode(settings_arg.split("=", 1)[1]).decode())
    assert settings["direct_tts"] is True
    instance.close()


def test_worker_stream_yields_each_pcm_chunk():
    instance = object.__new__(worker.CrispASRWorker)
    instance._process = _LiveProcess()
    instance._connection = _StreamConnection()

    assert list(instance.stream("synthesize_stream", text="hello")) == ["one", "two"]
    assert instance._connection.sent == [("synthesize_stream", {"text": "hello"})]
    instance._process = None  # Deliberately partial test double; don't run normal cleanup.


def test_worker_stream_marks_connection_broken_on_eof():
    instance = object.__new__(worker.CrispASRWorker)
    instance._process = _LiveProcess()
    instance._connection = _BrokenStreamConnection()
    instance._broken = False

    try:
        list(instance.stream("synthesize_stream", text="hello"))
    except RuntimeError as exc:
        assert "exited unexpectedly" in str(exc)
    else:
        raise AssertionError("EOF must fail the stream")
    assert instance.alive is False
    instance._process = None  # Deliberately partial test double; don't run normal cleanup.


def test_worker_timeout_marks_worker_broken_and_closes(monkeypatch):
    class NoResponseConnection(_StreamConnection):
        def poll(self, _timeout):
            return False

    instance = object.__new__(worker.CrispASRWorker)
    instance._process = _LiveProcess()
    instance._connection = NoResponseConnection()
    instance._broken = False
    closed = []
    monkeypatch.setattr(instance, "close", lambda: closed.append(True))

    try:
        instance.call("transcribe")
    except TimeoutError:
        pass
    else:
        raise AssertionError("a silent worker must time out")
    assert instance._broken is True
    assert closed == [True]
