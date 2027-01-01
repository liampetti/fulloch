"""Local GGUF language models served by the bundled llama-server."""

import atexit
import logging
import os
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional
from urllib.error import URLError
from urllib.request import urlopen

import torch

from . import memory_guard
from .llm_cache_config import (
    DEFAULT_LOCAL_CONTEXT,
    DEFAULT_LOCAL_KV_CACHE_TYPE,
    DEFAULT_PROMPT_CACHE_MIB,
    validate_kv_cache_type,
    validate_prompt_cache_mib,
)
from .telemetry import event as telemetry_event
from .turn_stats import TurnStats

logger = logging.getLogger(__name__)

MODEL_PATH = "./data/models/qwen3.5-9b-mtp/Qwen3.5-9B-UD-Q4_K_XL.gguf"
GRAMMAR_FILE = "./data/models/grammars/agent.gbnf"
LOCAL_SERVER_HOST = "127.0.0.1"
LOCAL_SERVER_PORT = 8081
MTP_DRAFT_TOKENS = 3
N_CONTEXT = DEFAULT_LOCAL_CONTEXT
N_THREADS = 4
N_BATCH = 512
# llama.cpp thread priorities: scheduling the server's compute ahead of
# ordinary processes cuts interactive latency on a shared machine.
# VoiceAssistant's blueprint runs realtime (3); Fulloch shares its VM cores
# with the app (TTS, audio capture), so "high" keeps inference responsive
# without starving the rest of the stack. --prio-batch has no "low" level.
SERVER_PRIO = 2
SERVER_PRIO_BATCH = 2
# Fulloch serializes foreground local LLM calls under Assistant._turn_lock. A
# deliberate-thinking background worker can opt into a second fixed slot.
N_PARALLEL = 1
SERVER_LOG_PATH = Path("./data/logs/llama-server.log")
SERVER_EVENT_LOG_PATH = Path("./data/logs/llama-server-events.log")
DIAGNOSTIC_LOG_MAX_BYTES = 10 * 1024 * 1024
DIAGNOSTIC_LOG_BACKUP_COUNT = 5
MEMORY_COOLDOWN_SECONDS = 300
# A memory-safety recovery that could not restart the server (memory still
# under pressure when the cooldown expired) is retried on a growing backoff
# instead of staying down forever; every retry re-checks live memory first,
# so a retried restart can never re-trigger the OOM loop it recovers from.
MEMORY_RETRY_BACKOFF_SECONDS = 600
MEMORY_RETRY_MAX_BACKOFF_SECONDS = 3600


class ContextExhaustedError(RuntimeError):
    """The assembled prompt cannot fit the local model's context window."""


class RemoteUnreachable(RuntimeError):
    """An OpenAI-compatible endpoint could not be reached or used."""


def _local_server_binary() -> str:
    """Find the bundled server, allowing native installs to override its path."""
    configured = os.environ.get("FULLOCH_LLAMA_SERVER", "")
    if configured:
        return configured
    for binary in ("/opt/llama-cpp/llama-server", "build/llama-cpp/llama-server", ".cache/llama-cpp/llama-server"):
        if os.path.isfile(binary):
            return binary
    return shutil.which("llama-server") or ""


def _local_server_port() -> int:
    # Honor the deprecated MTP-specific port as a fallback.
    return int(os.environ.get("FULLOCH_LOCAL_LLM_PORT", os.environ.get("FULLOCH_MTP_PORT", LOCAL_SERVER_PORT)))


def _local_server_command(
    model_path: str,
    n_ctx: int,
    n_threads: int,
    n_batch: int,
    *,
    server_slots: int = N_PARALLEL,
    mtp: bool = False,
    flash_attn: bool = True,
    prompt_cache_mib: int = DEFAULT_PROMPT_CACHE_MIB,
    kv_cache_type: str = DEFAULT_LOCAL_KV_CACHE_TYPE,
    vision_projector: str | None = None,
    vision_on_cpu: bool = False,
    server_prio: int = SERVER_PRIO,
    server_prio_batch: int = SERVER_PRIO_BATCH,
) -> list[str]:
    """Build the bundled llama-server command for a local GGUF backend."""
    binary = _local_server_binary()
    if not binary:
        raise RuntimeError(
            "Local GGUF models require llama-server. Use the GPU container, run "
            "scripts/build_llama_server.sh, or set FULLOCH_LLAMA_SERVER to a compatible binary."
        )
    if server_slots not in (1, 2):
        raise ValueError("server_slots must be 1 or 2")
    if not -1 <= server_prio <= 3:
        raise ValueError("server_prio must be between -1 and 3")
    if not 0 <= server_prio_batch <= 3:
        raise ValueError("server_prio_batch must be between 0 and 3")
    validate_prompt_cache_mib(prompt_cache_mib)
    validate_kv_cache_type(kv_cache_type)
    total_context = n_ctx * server_slots
    command = [
        binary,
        "--model",
        model_path,
        "--host",
        LOCAL_SERVER_HOST,
        "--port",
        str(_local_server_port()),
        "--ctx-size",
        str(total_context),
        "--threads",
        str(n_threads),
        "--prio",
        str(server_prio),
        "--prio-batch",
        str(server_prio_batch),
        "--batch-size",
        str(n_batch),
        "--ubatch-size",
        str(n_batch),
        "--parallel",
        str(server_slots),
        "--n-gpu-layers",
        "-1" if torch.cuda.is_available() else "0",
        "--flash-attn",
        "on" if flash_attn else "off",
        "--cache-ram",
        str(prompt_cache_mib),
    ]
    # A quantized V cache requires Flash Attention. An explicit opt-out uses f16.
    if flash_attn and kv_cache_type != "f16":
        command.extend(("--cache-type-k", kv_cache_type, "--cache-type-v", kv_cache_type))
    if mtp:
        # Probabilistic draft sampling (VoiceAssistant's tuning): the draft is
        # sampled and the target verifies by rejection sampling, which accepts
        # more candidates than greedy argmax drafting at no extra model cost.
        command.extend((
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(MTP_DRAFT_TOKENS),
            "--spec-draft-sampling", "probabilistic",
        ))
    if vision_projector:
        command.extend(("--mmproj", vision_projector))
        if vision_on_cpu:
            command.append("--no-mmproj-offload")
    else:
        command.append("--no-mmproj")
    return command


def _server_log_tail(limit: int = 6000) -> str:
    """Return enough of llama-server's own log to explain a failed startup."""
    try:
        with SERVER_LOG_PATH.open("rb") as log:
            log.seek(0, os.SEEK_END)
            log.seek(max(0, log.tell() - limit))
            return log.read().decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def _rotate_diagnostic_log(path: Path) -> None:
    """Rotate a full diagnostic log, preserving five timestamped archives."""
    try:
        if not path.exists() or path.stat().st_size < DIAGNOSTIC_LOG_MAX_BYTES:
            return
        oldest = path.with_name(f"{path.name}.{DIAGNOSTIC_LOG_BACKUP_COUNT}")
        oldest.unlink(missing_ok=True)
        for index in range(DIAGNOSTIC_LOG_BACKUP_COUNT - 1, 0, -1):
            source = path.with_name(f"{path.name}.{index}")
            if source.exists():
                source.replace(path.with_name(f"{path.name}.{index + 1}"))
        path.replace(path.with_name(f"{path.name}.1"))
    except OSError as exc:
        # Diagnostics must never prevent the model server from starting.
        logger.warning("Could not rotate llama-server diagnostic log %s: %s", path, exc)


def _server_failure_detail(returncode: int | None = None) -> str:
    """Classify CUDA failures while retaining the server-log location."""
    tail = _server_log_tail()
    low = tail.lower()
    if "out of memory" in low or "cudaerrormemoryallocation" in low or "cudamalloc" in low:
        summary = "CUDA out of memory"
    elif "illegal memory access" in low or "xid" in low or "mmu fault" in low:
        summary = "CUDA illegal memory access / GPU memory fault"
    elif returncode is not None:
        summary = f"llama-server exited with code {returncode}"
    else:
        summary = "llama-server stopped"
    if tail:
        last_line = next((line.strip() for line in reversed(tail.splitlines()) if line.strip()), "")
        if last_line:
            summary += f" ({last_line[:400]})"
    return f"{summary}. See {SERVER_LOG_PATH}."


def _wait_for_local_server(process: subprocess.Popen, port: int, timeout: float = 120.0) -> None:
    """Wait for model load without exposing the loopback server outside the app."""
    deadline = time.monotonic() + timeout
    health_url = f"http://{LOCAL_SERVER_HOST}:{port}/health"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(_server_failure_detail(process.returncode))
        try:
            with urlopen(health_url, timeout=1):
                return
        except (URLError, TimeoutError, OSError):
            # A server that is still binding, or has just exited, can reset the
            # loopback connection before urllib wraps it in a URLError.
            time.sleep(0.1)
    process.terminate()
    raise RuntimeError("Timed out loading the local model in llama-server")


def _stop_local_server(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()


def _capture_local_server_failure(
    reason: str, process: subprocess.Popen, persistent_logging_enabled: bool
) -> None:
    """Persist diagnostics before killing a stuck local inference process."""
    if not persistent_logging_enabled:
        return
    SERVER_EVENT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _rotate_diagnostic_log(SERVER_EVENT_LOG_PATH)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    try:
        gpu = subprocess.run(
            ["nvidia-smi"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=5
        ).stdout.strip()
    except Exception as exc:  # noqa: BLE001 - diagnostics must not block recovery
        gpu = f"nvidia-smi unavailable: {type(exc).__name__}: {exc}"
    try:
        process_info = subprocess.run(
            ["ps", "-o", "pid,ppid,stat,etime,%cpu,%mem,command", "-p", str(process.pid)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=5,
        ).stdout.strip()
    except Exception as exc:  # noqa: BLE001 - diagnostics must not block recovery
        process_info = f"process inspection unavailable: {type(exc).__name__}: {exc}"
    try:
        cgroup_root = Path("/sys/fs/cgroup")
        cgroup = "\n".join(
            f"{name}: {(cgroup_root / name).read_text().strip()}"
            for name in ("memory.max", "memory.current", "memory.events", "memory.events.local")
            if (cgroup_root / name).is_file()
        ) or "cgroup memory counters unavailable"
    except OSError as exc:
        cgroup = f"cgroup memory counters unavailable: {type(exc).__name__}: {exc}"
    try:
        host_memory = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(process.pid)],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=5,
        ).stdout.strip()
        host_memory = f"RSS_KB: {host_memory}" if host_memory else "RSS unavailable (process exited)"
    except Exception as exc:  # noqa: BLE001 - diagnostics must not block recovery
        host_memory = f"RSS unavailable: {type(exc).__name__}: {exc}"
    with SERVER_EVENT_LOG_PATH.open("a", encoding="utf-8") as event_log:
        deployment = {
            key: os.environ.get(key, "unavailable")
            for key in ("FULLOCH_VERSION", "FULLOCH_BUILD", "FULLOCH_DEPLOYMENT")
        }
        event_log.write(
            f"\n--- {timestamp} local llama-server recovery ---\n"
            f"reason: {reason}\n"
            f"pid: {process.pid}; generation: {getattr(process, '_fulloch_generation', 'unknown')}; "
            f"returncode: {process.poll()}\n"
            f"build: {getattr(process, '_fulloch_build', _local_server_binary()) or 'unknown'}\n"
            f"deployment: {deployment}\n"
            f"command: {getattr(process, 'args', 'unknown')}\n"
            f"process:\n{process_info}\n"
            f"host_memory:\n{host_memory}\n"
            f"cgroup_memory:\n{cgroup}\n"
            f"gpu:\n{gpu}\n"
            f"llama-server log tail:\n{_server_log_tail()}\n"
        )


def _record_local_server_request_failure(
    reason: str, process: subprocess.Popen, persistent_logging_enabled: bool
) -> None:
    """Persist the request failure before asynchronous recovery can be interrupted."""
    if not persistent_logging_enabled:
        return
    SERVER_EVENT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _rotate_diagnostic_log(SERVER_EVENT_LOG_PATH)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    detail = (
        f"--- {timestamp} local llama-server request failure ---\n"
        f"reason: {reason}\n"
        f"pid: {process.pid}; returncode: {process.poll()}\n"
        f"llama-server log tail:\n{_server_log_tail()}\n"
    )
    with SERVER_EVENT_LOG_PATH.open("a", encoding="utf-8") as event_log:
        event_log.write("\n" + detail)
    snapshot_name = f"llama-server-failure-{timestamp.replace(':', '-').replace('+', '_')}.log"
    try:
        (SERVER_EVENT_LOG_PATH.parent / snapshot_name).write_text(detail, encoding="utf-8")
    except OSError as exc:
        logger.warning("Could not write llama-server failure snapshot: %s", exc)


def _start_local_server(
    command: list[str], port: int, persistent_logging_enabled: bool, generation: int = 1,
) -> subprocess.Popen:
    """Launch a server while retaining all prior server output in one log."""
    if not persistent_logging_enabled:
        process = subprocess.Popen(command)
        process._fulloch_generation = generation
        try:
            _wait_for_local_server(process, port)
        except Exception:
            _stop_local_server(process)
            raise
        return process
    SERVER_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _rotate_diagnostic_log(SERVER_LOG_PATH)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    with SERVER_LOG_PATH.open("a", encoding="utf-8") as server_log:
        server_log.write(
            f"\n--- {timestamp} llama-server starting ---\n"
            f"pid: pending; generation: {generation}\n"
            f"build: {command[0] if command else 'unknown'}\n"
            f"command: {command}\n"
        )
        server_log.flush()
        process = subprocess.Popen(command, stdout=server_log, stderr=subprocess.STDOUT)
        process._fulloch_generation = generation
        process._fulloch_build = command[0] if command else "unknown"
        server_log.write(f"pid: {process.pid}; generation: {generation}\n")
        server_log.flush()
    telemetry_event(
        "local_inference_process_started", pid=process.pid, process_generation=generation,
        build=process._fulloch_build, bind_host=LOCAL_SERVER_HOST, port=port,
    )
    try:
        _wait_for_local_server(process, port)
    except Exception:
        _stop_local_server(process)
        raise
    return process


def _load_local_slm(
    model_path: str,
    n_ctx: int,
    n_threads: int,
    n_batch: int,
    mtp: bool,
    flash_attn: bool,
    server_slots: int,
    generation_timeout: float | None,
    persistent_logging_enabled: bool,
    prompt_cache_mib: int = DEFAULT_PROMPT_CACHE_MIB,
    *,
    kv_cache_type: str = DEFAULT_LOCAL_KV_CACHE_TYPE,
    vision_projector: str | None = None,
    vision_on_cpu: bool = False,
):
    """Start llama-server and return its OpenAI-compatible client."""
    from .llm_openai import load_openai

    port = _local_server_port()
    command = _local_server_command(
        model_path,
        n_ctx,
        n_threads,
        n_batch,
        server_slots=server_slots,
        mtp=mtp,
        flash_attn=flash_attn,
        prompt_cache_mib=prompt_cache_mib,
        kv_cache_type=kv_cache_type,
        vision_projector=vision_projector,
        vision_on_cpu=vision_on_cpu,
    )
    mode = "MTP speculative decoding" if mtp else "standard decoding"
    logger.info(
        "Loading %s with native llama-server (%s; %d slot%s, %d context tokens per slot, %d total)...",
        model_path,
        mode,
        server_slots,
        "" if server_slots == 1 else "s",
        n_ctx,
        n_ctx * server_slots,
    )
    try:
        process = _start_local_server(command, port, persistent_logging_enabled)
    except RuntimeError:
        if not vision_projector:
            raise
        logger.exception("Could not start llama-server with vision; retrying in text-only mode")
        command = _local_server_command(
            model_path, n_ctx, n_threads, n_batch, server_slots=server_slots, mtp=mtp,
            flash_attn=flash_attn, prompt_cache_mib=prompt_cache_mib, kv_cache_type=kv_cache_type,
        )
        vision_projector = None
        process = _start_local_server(command, port, persistent_logging_enabled)
    grammar, client = load_openai(
        model="default",
        base_url=f"http://{LOCAL_SERVER_HOST}:{port}/v1",
        generation_timeout=generation_timeout,
        bundled=True,
    )
    client.image_input = bool(vision_projector)
    client._fulloch_local_server = True
    client._fulloch_local_process = process
    client._fulloch_process_generation = 1
    client._fulloch_backend_state = "READY"
    # Per-slot context, not the aggregate llama-server reservation for parallel
    # slots; an individual request cannot spend another slot's KV cache.
    client.context_tokens = n_ctx
    restart_lock = threading.Lock()
    restart_in_progress = threading.Event()
    client._fulloch_memory_cooldown = False
    memory_recoveries = 0

    def memory_emergency(reason: str, *, expected_process=None) -> None:
        """Stop the model immediately; never replay interrupted research."""
        restart(reason, expected_process=expected_process, memory_emergency=True)

    def restart(reason: str, *, expected_process=None, memory_emergency=False) -> None:
        """Recycle a failed server without holding the caller through model load."""
        nonlocal memory_recoveries
        current = client._fulloch_local_process
        if not memory_emergency and current.poll() is not None:
            memory_emergency = (current.returncode == -9 or
                                "out of memory" in _server_failure_detail(current.returncode).lower())
        with restart_lock:
            if expected_process is not None and expected_process is not client._fulloch_local_process:
                return
            if client._fulloch_memory_cooldown:
                logger.warning("Local llama-server recovery blocked by memory protection")
                return
            if restart_in_progress.is_set():
                logger.warning("Local llama-server recovery already in progress")
                return
            restart_in_progress.set()
            client._fulloch_backend_state = "RECOVERING"
            client._fulloch_memory_cooldown = memory_emergency
            if memory_emergency:
                memory_recoveries += 1
            recovery_number = memory_recoveries

        def recover() -> None:
            try:
                current = client._fulloch_local_process
                client._fulloch_backend_state = "RECOVERING"
                if memory_emergency:
                    logger.error("Memory safety stop: %s; cooling down for %d seconds", reason, MEMORY_COOLDOWN_SECONDS)
                    callback = getattr(client, "_fulloch_on_memory_emergency", None)
                    if callback is not None:
                        try:
                            callback()
                        except Exception:  # noqa: BLE001 - stopping the model takes priority
                            logger.exception("Could not cancel research after memory safety stop")
                    _stop_local_server(current)
                    if recovery_number > 1:
                        # Repeated emergencies are no longer a permanent
                        # refusal: the post-cooldown memory re-check below
                        # decides, and a failed recovery schedules a delayed
                        # retry (schedule_memory_retry) instead of latching
                        # the backend down for the life of the process.
                        logger.error(
                            "Memory emergency recovery #%d; relying on the post-cooldown memory re-check",
                            recovery_number,
                        )
                    time.sleep(MEMORY_COOLDOWN_SECONDS)
                    if memory_guard.snapshot().overloaded():
                        raise RuntimeError("Memory pressure persists after cooldown; retrying on backoff")
                telemetry_event(
                    "local_inference_recovery_started", pid=getattr(current, "pid", None),
                    process_generation=client._fulloch_process_generation,
                    reason=str(reason)[:120],
                )
                _capture_local_server_failure(reason, current, persistent_logging_enabled)
                _stop_local_server(current)
                next_generation = client._fulloch_process_generation + 1
                client._fulloch_local_process = _start_local_server(
                    command, port, persistent_logging_enabled, generation=next_generation,
                )
                client._fulloch_process_generation += 1
                client._fulloch_backend_state = "READY"
                client._fulloch_memory_cooldown = False
                telemetry_event(
                    "local_inference_process_ready",
                    pid=getattr(client._fulloch_local_process, "pid", None),
                    process_generation=client._fulloch_process_generation,
                )
                logger.warning("Restarted local llama-server after request failure")
            except Exception:
                client._fulloch_backend_state = "FAILED"
                logger.exception("Could not restart local llama-server")
                if memory_emergency:
                    schedule_memory_retry(reason)
            finally:
                restart_in_progress.clear()

        threading.Thread(target=recover, daemon=True, name="llama-server-recovery").start()

    def schedule_memory_retry(reason: str) -> None:
        """Keep retrying a memory-safety recovery that could not complete.

        The previous policy latched `_fulloch_memory_cooldown` (and refused
        repeated emergencies) forever after a failed recovery, turning a
        transient memory crunch into a permanently FAILED backend that only
        a container restart could clear. Instead: wait on a growing backoff
        and re-check live memory before every attempt, so the server is only
        restarted once the system is no longer under pressure.
        """

        def retry_later() -> None:
            backoff = MEMORY_RETRY_BACKOFF_SECONDS
            while True:
                time.sleep(backoff)
                try:
                    if client._fulloch_backend_state != "FAILED":
                        return  # recovered through another path (e.g. a request-triggered restart)
                    if restart_in_progress.is_set():
                        logger.info("Memory retry skipped: another recovery is already in progress")
                        return
                    if memory_guard.snapshot().overloaded():
                        next_backoff = min(backoff * 2, MEMORY_RETRY_MAX_BACKOFF_SECONDS)
                        logger.warning(
                            "Memory retry deferred: system still under pressure; retrying in %d seconds",
                            next_backoff,
                        )
                        backoff = next_backoff
                        continue
                    logger.info("Memory pressure cleared; retrying local llama-server recovery")
                    client._fulloch_memory_cooldown = False
                    restart(f"{reason} (memory retry)", expected_process=client._fulloch_local_process)
                    return
                except Exception:  # noqa: BLE001 - a lost retry means a permanently down backend
                    logger.exception("Memory retry attempt failed; will retry again on backoff")
                    backoff = min(backoff * 2, MEMORY_RETRY_MAX_BACKOFF_SECONDS)

        threading.Thread(
            target=retry_later, daemon=True, name="llama-server-memory-retry"
        ).start()

    def stop_current() -> None:
        _stop_local_server(client._fulloch_local_process)

    client._fulloch_restart_local_server = restart
    client._fulloch_memory_emergency = memory_emergency
    client._fulloch_record_local_server_failure = lambda reason: _record_local_server_request_failure(
        reason, client._fulloch_local_process, persistent_logging_enabled
    )
    atexit.register(stop_current)

    def watch_process() -> None:
        """Recover an exited child independently of foreground requests."""
        observed_generation = client._fulloch_process_generation
        attempted_generation = None
        while True:
            time.sleep(0.25)
            current = client._fulloch_local_process
            generation = client._fulloch_process_generation
            if generation != observed_generation:
                observed_generation = generation
            if current.poll() is None:
                continue
            # A request-triggered restart can replace the process between the
            # poll and this check. Never let an old watcher restart its successor.
            if current is not client._fulloch_local_process:
                continue
            if attempted_generation == generation:
                continue
            attempted_generation = generation
            client._fulloch_backend_state = "FAILED"
            telemetry_event(
                "local_inference_process_exited", pid=getattr(current, "pid", None),
                process_generation=generation, exit_code=current.returncode,
            )
            reason = f"llama-server process exited with code {current.returncode}"
            # SIGKILL is not necessarily OOM, but retrying it immediately is
            # unsafe when the kernel may have killed a memory-heavy child.
            if current.returncode == -9 or "out of memory" in _server_failure_detail(current.returncode).lower():
                memory_emergency(reason, expected_process=current)
            else:
                restart(reason, expected_process=current)

    def watch_memory() -> None:
        previous = memory_guard.snapshot()
        if previous.limit is None:
            logger.warning("No cgroup memory limit detected; VM-wide memory checks are best effort")
        else:
            logger.info("Detected system RAM limit: %.2f GiB", previous.limit / memory_guard.GIB)
        consecutive = 0
        while True:
            time.sleep(1)
            current = memory_guard.snapshot()
            killed = (current.oom_kills is not None and previous.oom_kills is not None
                      and current.oom_kills > previous.oom_kills)
            consecutive = consecutive + 1 if current.overloaded() else 0
            previous = current
            if (killed or consecutive >= 2) and not restart_in_progress.is_set() and not client._fulloch_memory_cooldown:
                consecutive = 0
                memory_emergency("system RAM pressure or cgroup OOM", expected_process=client._fulloch_local_process)

    threading.Thread(
        target=watch_process, daemon=True, name="llama-server-exit-watcher",
    ).start()
    threading.Thread(target=watch_memory, daemon=True, name="memory-safety-watcher").start()
    logger.info("Local llama-server ready (%s; %d slot%s)", mode, server_slots, "" if server_slots == 1 else "s")
    return grammar, client


def load_slm(
    model_path: str = MODEL_PATH,
    grammar_path: str = GRAMMAR_FILE,
    n_ctx: int = N_CONTEXT,
    n_threads: int = N_THREADS,
    n_batch: int = N_BATCH,
    mtp: bool = False,
    flash_attn: bool | None = None,
    server_slots: int = N_PARALLEL,
    generation_timeout: float | None = None,
    persistent_logging_enabled: bool = False,
    prompt_cache_mib: int = DEFAULT_PROMPT_CACHE_MIB,
    *,
    kv_cache_type: str | None = None,
    q8_kv_cache: bool | None = None,
    model_file: str | None = None,
    vision_projector: str | None = None,
    vision_on_cpu: bool = False,
):
    """Load a local GGUF through the bundled llama-server."""
    del grammar_path  # The shared OpenAI client selects the grammar for constrained requests.
    if model_file:
        # Split GGUF bundles are installed as a directory. llama-server opens
        # the first shard by name and discovers the remaining shards beside it.
        model_path = str(Path(model_path) / model_file)
    if kv_cache_type is None:
        if q8_kv_cache is not None:
            kv_cache_type = "q8_0" if q8_kv_cache else "f16"
        else:
            kv_cache_type = DEFAULT_LOCAL_KV_CACHE_TYPE
    if flash_attn is None:
        flash_attn = kv_cache_type != "f16"
    return _load_local_slm(
        model_path,
        n_ctx,
        n_threads,
        n_batch,
        mtp,
        flash_attn,
        server_slots,
        generation_timeout,
        persistent_logging_enabled,
        prompt_cache_mib,
        kv_cache_type=kv_cache_type,
        vision_projector=vision_projector,
        vision_on_cpu=vision_on_cpu,
    )


def generate_slm(
    slm_model,
    user_prompt: Optional[str] = None,
    grammar=None,
    system_prompt: Optional[str] = None,
    max_new_tokens: int = N_CONTEXT,
    temperature: float = 0.7,
    cancel_check: Optional[Callable[[], bool]] = None,
    history: Optional[list] = None,
    thinking_mode: bool = False,
    stats: Optional[TurnStats] = None,
    read_timeout: float | None = None,
    generation_timeout: float | None = None,
    recover_on_failure: bool = True,
    output_policy: str = "conversation",
    diagnostics: dict | None = None,
    response_schema: dict | None = None,
    failure_capture: Callable[[dict], None] | None = None,
    request_admission: Callable[[], float | None] | None = None,
) -> str:
    """Generate through the shared OpenAI-compatible LLM client."""
    if getattr(slm_model, "_fulloch_remote", False) is not True:
        raise TypeError("SLM models must be loaded through an OpenAI-compatible client")
    return slm_model.generate(
        user_prompt=user_prompt,
        grammar=grammar,
        system_prompt=system_prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        cancel_check=cancel_check,
        history=history,
        thinking_mode=thinking_mode,
        stats=stats,
        read_timeout=read_timeout,
        generation_timeout=generation_timeout,
        recover_on_failure=recover_on_failure,
        output_policy=output_policy,
        diagnostics=diagnostics,
        response_schema=response_schema,
        failure_capture=failure_capture,
        request_admission=request_admission,
    )
