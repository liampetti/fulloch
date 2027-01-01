"""Native llama-server MTP launch configuration."""


import re

import pytest

from core import backends, slm  # noqa: E402


def test_mtp_server_command_enables_native_speculation(monkeypatch):
    monkeypatch.setattr(slm, "_local_server_binary", lambda: "/opt/llama-cpp/llama-server")

    command = slm._local_server_command("model.gguf", 12288, 4, 512, mtp=True)

    assert command[:3] == ["/opt/llama-cpp/llama-server", "--model", "model.gguf"]
    assert command[command.index("--spec-type") + 1] == "draft-mtp"
    assert command[command.index("--spec-draft-n-max") + 1] == str(slm.MTP_DRAFT_TOKENS)
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--no-mmproj")] == "--no-mmproj"
    assert command[command.index("--parallel") + 1] == "1"
    assert command[command.index("--ctx-size") + 1] == "12288"


def test_server_command_uses_configured_port_and_loopback_only(monkeypatch):
    monkeypatch.setattr(slm, "_local_server_binary", lambda: "/opt/llama-cpp/llama-server")
    monkeypatch.setenv("FULLOCH_LOCAL_LLM_PORT", "9911")

    command = slm._local_server_command("model.gguf", 12288, 4, 512)

    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--port") + 1] == "9911"
    assert "0.0.0.0" not in command


def test_server_command_can_load_the_vision_projector_on_cpu(monkeypatch):
    monkeypatch.setattr(slm, "_local_server_binary", lambda: "/opt/llama-cpp/llama-server")
    command = slm._local_server_command(
        "model.gguf", 12288, 4, 512, vision_projector="projector.gguf", vision_on_cpu=True,
    )
    assert command[command.index("--mmproj") + 1] == "projector.gguf"
    assert "--no-mmproj-offload" in command
    assert "--no-mmproj" not in command


def test_two_slot_server_command_doubles_total_context(monkeypatch):
    monkeypatch.setattr(slm, "_local_server_binary", lambda: "/opt/llama-cpp/llama-server")

    command = slm._local_server_command("model.gguf", 24576, 4, 512, server_slots=2)

    assert command[command.index("--parallel") + 1] == "2"
    assert command[command.index("--ctx-size") + 1] == "49152"


def test_server_command_rejects_unknown_slot_count(monkeypatch):
    monkeypatch.setattr(slm, "_local_server_binary", lambda: "/opt/llama-cpp/llama-server")

    with pytest.raises(ValueError, match="server_slots"):
        slm._local_server_command("model.gguf", 12288, 4, 512, server_slots=3)


def test_mtp_server_command_can_disable_flash_attention(monkeypatch):
    monkeypatch.setattr(slm, "_local_server_binary", lambda: "/opt/llama-cpp/llama-server")

    command = slm._local_server_command("model.gguf", 18432, 4, 512, mtp=True, flash_attn=False, kv_cache_type="q4_0")

    assert command[command.index("--flash-attn") + 1] == "off"
    assert "--cache-type-k" not in command
    assert "--cache-type-v" not in command


def test_server_command_uses_quantized_cache_without_mtp_by_default(monkeypatch):
    monkeypatch.setattr(slm, "_local_server_binary", lambda: "/opt/llama-cpp/llama-server")

    command = slm._local_server_command("model.gguf", 12288, 4, 512)

    assert "--spec-type" not in command
    assert command[command.index("--flash-attn") + 1] == "on"
    assert command[command.index("--cache-type-k") + 1] == "q8_0"
    assert command[command.index("--cache-type-v") + 1] == "q8_0"


@pytest.mark.parametrize("size", [0, 512, 1024, 2048])
def test_server_command_sets_prompt_cache_mib(monkeypatch, size):
    monkeypatch.setattr(slm, "_local_server_binary", lambda: "/opt/llama-cpp/llama-server")
    command = slm._local_server_command("model.gguf", 12288, 4, 512, prompt_cache_mib=size)
    assert command[command.index("--cache-ram") + 1] == str(size)


def test_server_command_defaults_prompt_cache_to_one_gib(monkeypatch):
    monkeypatch.setattr(slm, "_local_server_binary", lambda: "/opt/llama-cpp/llama-server")
    command = slm._local_server_command("model.gguf", 12288, 4, 512)
    assert command[command.index("--cache-ram") + 1] == "1024"


@pytest.mark.parametrize("size", [-1, True, 1.5, "1024", None, 2**31])
def test_server_command_rejects_invalid_prompt_cache(monkeypatch, size):
    monkeypatch.setattr(slm, "_local_server_binary", lambda: "/opt/llama-cpp/llama-server")
    with pytest.raises(ValueError, match="prompt_cache_mib"):
        slm._local_server_command("model.gguf", 12288, 4, 512, prompt_cache_mib=size)


@pytest.mark.parametrize(("config", "expected_cache_type"), [
    *[
        ({"backend": "local", "local_model": model}, "q8_0")
        for model in ("qwen", "gemma", "ornith", "qwen27b", "qwen4")
    ],
    ({"backend": "local", "local_model": "custom", "model": "custom.gguf"}, "q8_0"),
    ({}, "q8_0"),
    ({"q8_kv_cache": True}, "q8_0"),
    ({"q8_kv_cache": False}, None),
    ({"q8_kv_cache": True, "kv_cache_type": "q4_0"}, "q4_0"),
    ({"kv_cache_type": "f16"}, None),
    ({"flash_attn": False}, None),
])
def test_local_gguf_load_uses_default_context_and_configured_kv_cache(monkeypatch, config, expected_cache_type):
    monkeypatch.setattr(slm, "_local_server_binary", lambda: "/opt/llama-cpp/llama-server")
    commands = []

    def stop_after_launch(command, *_args):
        commands.append(command)
        raise AssertionError("test launch")

    monkeypatch.setattr(slm, "_start_local_server", stop_after_launch)
    llm = backends.resolve_models({"llm": config})["llm"]
    with pytest.raises(AssertionError, match="test launch"):
        slm.load_slm(model_path=llm["model"], n_ctx=llm["n_context"], prompt_cache_mib=2048, **llm["opts"])

    command, = commands
    assert command[command.index("--ctx-size") + 1] == "16384"
    if expected_cache_type is None:
        assert command[command.index("--flash-attn") + 1] == "off"
        assert "--cache-type-k" not in command
        assert "--cache-type-v" not in command
    else:
        assert command[command.index("--flash-attn") + 1] == "on"
        assert command[command.index("--cache-type-k") + 1] == expected_cache_type
        assert command[command.index("--cache-type-v") + 1] == expected_cache_type
    assert command[command.index("--cache-ram") + 1] == "2048"


def test_mtp_server_requires_native_binary(monkeypatch):
    monkeypatch.setattr(slm, "_local_server_binary", lambda: "")

    with pytest.raises(RuntimeError, match="Local GGUF models require llama-server"):
        slm._local_server_command("model.gguf", 12288, 4, 512)


def test_standard_server_command_omits_mtp_flags(monkeypatch):
    monkeypatch.setattr(slm, "_local_server_binary", lambda: "/opt/llama-cpp/llama-server")

    command = slm._local_server_command("gemma.gguf", 10240, 4, 512)

    assert "--spec-type" not in command
    assert "--spec-draft-n-max" not in command


def test_server_failure_detail_classifies_cuda_memory_fault(monkeypatch, tmp_path):
    log = tmp_path / "llama-server.log"
    log.write_text("CUDA error: an illegal memory access was encountered\n")
    monkeypatch.setattr(slm, "SERVER_LOG_PATH", log)

    detail = slm._server_failure_detail(1)

    assert "GPU memory fault" in detail
    assert str(log) in detail


def test_server_failure_detail_does_not_guess_oom_for_unknown_process_exit(monkeypatch, tmp_path):
    log = tmp_path / "llama-server.log"
    log.write_text("worker exited without a diagnostic\n")
    monkeypatch.setattr(slm, "SERVER_LOG_PATH", log)

    detail = slm._server_failure_detail(-9)

    assert "exited with code -9" in detail
    assert "out of memory" not in detail.lower()
    assert "GPU memory fault" not in detail


def test_memory_emergency_recovers_via_backoff_retry_after_repeated_emergencies(monkeypatch):
    from core import llm_openai, memory_guard

    threads = []
    sleeps = []
    stopped = []
    cancelled = []
    pressure = {"overloaded": False}

    class Process:
        pid = 42
        returncode = None

        def poll(self):
            return self.returncode

    class Thread:
        def __init__(self, *, target, **_kwargs):
            self.target = target

        def start(self):
            threads.append(self.target)

    class Client:
        pass

    client = Client()
    monkeypatch.setattr(llm_openai, "load_openai", lambda **_kwargs: (None, client))
    monkeypatch.setattr(slm, "_local_server_command", lambda *args, **kwargs: ["server"])
    monkeypatch.setattr(slm, "_start_local_server", lambda *args, **kwargs: Process())
    monkeypatch.setattr(slm, "_stop_local_server", lambda process: stopped.append(process))
    monkeypatch.setattr(slm, "_capture_local_server_failure", lambda *args: None)
    monkeypatch.setattr(slm.threading, "Thread", Thread)
    monkeypatch.setattr(slm.atexit, "register", lambda _func: None)
    monkeypatch.setattr(slm.time, "sleep", sleeps.append)

    def _snapshot():
        if pressure["overloaded"]:
            # available < 512 MiB -> overloaded() True
            return memory_guard.MemorySnapshot(None, None, 0, None)
        return memory_guard.MemorySnapshot(None, None, None, None)

    monkeypatch.setattr(memory_guard, "snapshot", _snapshot)
    slm._load_local_slm("model", 1024, 4, 512, False, False, 1, None, False)
    client._fulloch_on_memory_emergency = lambda: cancelled.append(True)

    client._fulloch_memory_emergency("memory pressure")
    assert client._fulloch_backend_state == "RECOVERING"
    threads[-1]()
    assert sleeps == [300]
    assert cancelled == [True]
    assert len(stopped) == 2  # safety stop followed by the normal recovery cleanup
    assert client._fulloch_backend_state == "READY"
    assert not client._fulloch_memory_cooldown

    # A second emergency while memory stays under pressure: the post-cooldown
    # re-check fails, so the backend goes FAILED — but the failed recovery now
    # schedules a delayed retry instead of latching the cooldown forever.
    pressure["overloaded"] = True
    client._fulloch_memory_emergency("memory pressure again")
    threads[-1]()
    assert client._fulloch_backend_state == "FAILED"
    assert client._fulloch_memory_cooldown
    assert sleeps == [300, 300]
    count = len(threads)
    client._fulloch_restart_local_server("request failed")
    assert len(threads) == count  # request-triggered restarts stay blocked while cooling down

    # The retry backoff expires with memory cleared: the cooldown flag drops
    # and the server recovers on its own — no container restart needed.
    pressure["overloaded"] = False
    threads[-1]()
    assert sleeps[-1] == slm.MEMORY_RETRY_BACKOFF_SECONDS
    assert not client._fulloch_memory_cooldown
    assert client._fulloch_backend_state == "RECOVERING"
    threads[-1]()
    assert client._fulloch_backend_state == "READY"
    assert not client._fulloch_memory_cooldown
    assert sleeps == [300, 300, slm.MEMORY_RETRY_BACKOFF_SECONDS]


def test_memory_retry_defers_while_system_still_overloaded(monkeypatch):
    from core import llm_openai, memory_guard

    threads = []
    sleeps = []
    checks = {"n": 0}

    class Process:
        pid = 42
        returncode = None

        def poll(self):
            return self.returncode

    class Thread:
        def __init__(self, *, target, **_kwargs):
            self.target = target

        def start(self):
            threads.append(self.target)

    class Client:
        pass

    client = Client()
    monkeypatch.setattr(llm_openai, "load_openai", lambda **_kwargs: (None, client))
    monkeypatch.setattr(slm, "_local_server_command", lambda *args, **kwargs: ["server"])
    monkeypatch.setattr(slm, "_start_local_server", lambda *args, **kwargs: Process())
    monkeypatch.setattr(slm, "_stop_local_server", lambda process: None)
    monkeypatch.setattr(slm, "_capture_local_server_failure", lambda *args: None)
    monkeypatch.setattr(slm.threading, "Thread", Thread)
    monkeypatch.setattr(slm.atexit, "register", lambda _func: None)
    monkeypatch.setattr(slm.time, "sleep", sleeps.append)

    def _snapshot():
        # The first three memory checks (the recovery's post-cooldown re-check
        # plus two retry attempts) see pressure; the third retry attempt finds
        # it cleared.
        checks["n"] += 1
        if checks["n"] <= 3:
            return memory_guard.MemorySnapshot(None, None, 0, None)  # available < 512 MiB
        return memory_guard.MemorySnapshot(None, None, None, None)

    monkeypatch.setattr(memory_guard, "snapshot", _snapshot)
    slm._load_local_slm("model", 1024, 4, 512, False, False, 1, None, False)

    client._fulloch_memory_emergency("memory pressure")
    threads[-1]()  # recovery: cooldown expires, memory still overloaded -> FAILED
    assert client._fulloch_backend_state == "FAILED"
    assert client._fulloch_memory_cooldown
    retry = threads[-1]

    # The retry defers on each overloaded check with a doubling backoff, then
    # restarts the server as soon as memory clears — all within one thread.
    retry()
    assert sleeps == [300, slm.MEMORY_RETRY_BACKOFF_SECONDS,
                      2 * slm.MEMORY_RETRY_BACKOFF_SECONDS,
                      4 * slm.MEMORY_RETRY_BACKOFF_SECONDS]
    assert not client._fulloch_memory_cooldown
    assert client._fulloch_backend_state == "RECOVERING"
    threads[-1]()
    assert client._fulloch_backend_state == "READY"


def test_failure_capture_is_timestamped_and_appended(monkeypatch, tmp_path):
    events = tmp_path / "llama-server-events.log"
    server_log = tmp_path / "llama-server.log"
    server_log.write_text("stalled decode\n")
    monkeypatch.setattr(slm, "SERVER_EVENT_LOG_PATH", events)
    monkeypatch.setattr(slm, "SERVER_LOG_PATH", server_log)
    monkeypatch.setattr(slm.subprocess, "run", lambda *args, **kwargs: type("Run", (), {"stdout": "ok"})())

    class _Process:
        pid = 42
        _fulloch_generation = 7
        _fulloch_build = "llama-server-test-build"
        args = ["llama-server", "--host", "127.0.0.1"]

        @staticmethod
        def poll():
            return None

    slm._capture_local_server_failure("deadline exceeded", _Process(), True)
    slm._capture_local_server_failure("deadline exceeded", _Process(), True)

    text = events.read_text()
    assert text.count("local llama-server recovery") == 2
    assert "reason: deadline exceeded" in text
    assert "pid: 42; generation: 7" in text
    assert "build: llama-server-test-build" in text
    assert "host_memory:" in text and "cgroup_memory:" in text
    assert "llama-server log tail:\nstalled decode" in text


def test_request_failure_is_persisted_before_recovery(monkeypatch, tmp_path):
    events = tmp_path / "llama-server-events.log"
    server_log = tmp_path / "llama-server.log"
    server_log.write_text("connection dropped\n")
    monkeypatch.setattr(slm, "SERVER_EVENT_LOG_PATH", events)
    monkeypatch.setattr(slm, "SERVER_LOG_PATH", server_log)

    class _Process:
        pid = 42

        @staticmethod
        def poll():
            return None

    slm._record_local_server_request_failure("APIConnectionError: reset", _Process(), True)

    text = events.read_text()
    assert "local llama-server request failure" in text
    assert "reason: APIConnectionError: reset" in text
    assert "llama-server log tail:\nconnection dropped" in text
    snapshots = list(tmp_path.glob("llama-server-failure-*.log"))
    assert len(snapshots) == 1
    # The snapshot name carries the recorded UTC timestamp; check its shape
    # rather than a fixed year so the test survives New Year.
    assert re.search(r"\d{4}-\d{2}-\d{2}T", snapshots[0].name)
    assert snapshots[0].read_text().strip() == text.strip()


def test_failure_diagnostics_are_not_persisted_without_opt_in(monkeypatch, tmp_path):
    events = tmp_path / "llama-server-events.log"
    monkeypatch.setattr(slm, "SERVER_EVENT_LOG_PATH", events)

    class _Process:
        pid = 42

        @staticmethod
        def poll():
            return None

    slm._capture_local_server_failure("deadline exceeded", _Process(), False)
    slm._record_local_server_request_failure("APIConnectionError: reset", _Process(), False)

    assert not events.exists()


def test_diagnostic_log_rotation_keeps_five_archives(monkeypatch, tmp_path):
    log = tmp_path / "llama-server.log"
    monkeypatch.setattr(slm, "DIAGNOSTIC_LOG_MAX_BYTES", 1)
    for index in range(1, 6):
        (tmp_path / f"llama-server.log.{index}").write_text(f"old-{index}")
    log.write_text("2026-08-12T12:00:00Z ERROR current failure\n")

    slm._rotate_diagnostic_log(log)

    assert not log.exists()
    assert (tmp_path / "llama-server.log.1").read_text().endswith("ERROR current failure\n")
    assert (tmp_path / "llama-server.log.2").read_text() == "old-1"
    assert (tmp_path / "llama-server.log.5").read_text() == "old-4"
    assert not (tmp_path / "llama-server.log.6").exists()


def test_wait_for_local_server_retries_connection_reset(monkeypatch):
    class Process:
        returncode = None

        def poll(self):
            return None

    attempts = 0

    def open_health(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionResetError("connection reset by peer")

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        return Response()

    monkeypatch.setattr(slm, "urlopen", open_health)
    monkeypatch.setattr(slm.time, "sleep", lambda _seconds: None)

    slm._wait_for_local_server(Process(), 8081)

    assert attempts == 2


def test_server_command_raises_thread_priority_for_shared_machines(monkeypatch):
    # Fulloch shares its VM cores with the app, so inference runs at "high"
    # rather than VoiceAssistant's realtime 3.
    monkeypatch.setattr(slm, "_local_server_binary", lambda: "/opt/llama-cpp/llama-server")

    command = slm._local_server_command("model.gguf", 12288, 4, 512)

    assert command[command.index("--prio") + 1] == str(slm.SERVER_PRIO)
    assert command[command.index("--prio-batch") + 1] == str(slm.SERVER_PRIO_BATCH)
    assert slm.SERVER_PRIO == 2 and slm.SERVER_PRIO_BATCH == 2


def test_server_command_rejects_out_of_range_priorities(monkeypatch):
    monkeypatch.setattr(slm, "_local_server_binary", lambda: "/opt/llama-cpp/llama-server")

    with pytest.raises(ValueError, match="server_prio"):
        slm._local_server_command("model.gguf", 12288, 4, 512, server_prio=4)
    with pytest.raises(ValueError, match="server_prio"):
        slm._local_server_command("model.gguf", 12288, 4, 512, server_prio=-2)
    # --prio-batch has no "low" level in llama.cpp.
    with pytest.raises(ValueError, match="server_prio_batch"):
        slm._local_server_command("model.gguf", 12288, 4, 512, server_prio_batch=-1)


def test_mtp_command_samples_drafts_probabilistically(monkeypatch):
    monkeypatch.setattr(slm, "_local_server_binary", lambda: "/opt/llama-cpp/llama-server")

    command = slm._local_server_command("model.gguf", 12288, 4, 512, mtp=True)

    assert command[command.index("--spec-draft-sampling") + 1] == "probabilistic"
