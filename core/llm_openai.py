"""OpenAI-compatible remote LLM backend with structured-output repair and fallback."""

import hashlib
import json
import logging
import os
import subprocess
import time
from typing import Callable, Optional

import httpx

from utils.prompts import JSON_REPAIR_USER_PROMPT, LLM_CONNECTION_USER_PROMPT

from .bootstrap import agent_grammar_path
from .slm import ContextExhaustedError, RemoteUnreachable
from .tool_call_markup import convert_tool_call_markup, has_tool_call_markup
from .url_utils import normalize_url

logger = logging.getLogger(__name__)

# Marker object used as the "grammar" for the remote backend: the agent loop
# passes host.grammar (truthy) to request the constrained agent-JSON shape; for
# the remote path its *presence* (not contents) switches on JSON mode.
AGENT_JSON_SENTINEL = object()

_gbnf_text: Optional[str] = None
_gbnf_load_failed = False


def _load_gbnf() -> Optional[str]:
    """Read the local agent grammar once and cache it.

    llama.cpp-family servers (llama-server, Unsloth Studio, LM Studio) accept a
    raw GBNF string per-request via a `grammar` field on `/v1/chat/completions`
    — an undocumented llama.cpp extension, not part of the OpenAI spec — which
    gives the remote path the same hard action/reply-shape enforcement as the
    local GBNF path instead of the looser json_object + repair fallback.
    Servers that don't recognise the field ignore it. Returns None if the file
    can't be read, so the caller degrades to response_format=json_object.
    """
    global _gbnf_text, _gbnf_load_failed
    if _gbnf_text is not None or _gbnf_load_failed:
        return _gbnf_text
    path = agent_grammar_path()
    try:
        _gbnf_text = path.read_text(encoding="utf-8")
        # A loose copy without an image bundle may still contain the old rule.
        _gbnf_text = _gbnf_text.replace(
            '\nactions-array ::= "[" ws (action ("," ws action){0,2})? "]" ws\n',
            '\nactions-array ::= "[" ws action ("," ws action){0,2} "]" ws\n',
        )
    except OSError as e:
        logger.warning("Could not read %s for grammar passthrough: %s", path, e)
        _gbnf_load_failed = True
    return _gbnf_text

DEFAULT_BASE_URL = "http://localhost:8888/v1"  # 8080 would clash with SearXNG
# Sent when models.llm.model is unset. Single-model servers (llama-server, a
# one-model LM Studio/Ollama) ignore the field and serve whatever they've
# loaded; only multi-model endpoints (api.openai.com, vLLM with several) need a
# real name.
DEFAULT_MODEL = "default"
DEFAULT_CONNECT_TIMEOUT = 0.4  # seconds — fail fast when the endpoint is down
DEFAULT_READ_TIMEOUT = 30.0  # seconds — enough for queued local inference without a minute of dead air
DEFAULT_GENERATION_TIMEOUT = 90.0  # seconds — bounds a server that continues streaming forever

# Hard output ceilings for the remote path. The local llama.cpp backend is bound
# by the GBNF grammar (it stops at a short JSON emission), so callers pass a huge
# max_new_tokens default (N_CONTEXT) that never bites there. The remote path has
# NO grammar — only response_format=json_object — so that same default is a
# licence to ramble: a "summarise the news" turn was seen generating 8000+ tokens
# (~2 min @ 65 t/s). Disabling reasoning (enable_thinking, below) stops the
# *reasoning* block but not answer length; that's this lever. We clamp every
# remote call to a sane ceiling: a spoken reply
# (or agent JSON) never needs more than ~1k tokens; deep_think (thinking_mode)
# gets a roomier, still-bounded budget since the user explicitly asked for depth.
REMOTE_REPLY_MAX_TOKENS = 1024
REMOTE_THINK_MAX_TOKENS = 8192
# Fallback only; research uses the configured per-call context when available.
REMOTE_RESEARCH_MAX_TOKENS = 8192
# A tier declared `capability: capable` fronts a larger model that produces
# longer answers than the compact defaults assume; the 1k reply cap would cut
# a research-shaped answer mid-sentence. Same clamp principle, bigger budget.
REMOTE_REPLY_MAX_TOKENS_CAPABLE = 4096
REMOTE_THINK_MAX_TOKENS_CAPABLE = 16384

# Capable-tier timeout defaults, applied only when the tier declares itself
# capable AND config pinned nothing (see Assistant._load_language_models).
# The compact defaults are sized for a 9B's quick replies: a larger model
# writing a 4k-token answer needs longer between-read waits and a longer
# hard bound, or the compact timeouts would cut it off mid-answer.
CAPABLE_DEFAULT_READ_TIMEOUT = 60.0
CAPABLE_DEFAULT_GENERATION_TIMEOUT = 240.0


def _is_context_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        s in msg
        for s in (
            "context length",
            "context window",
            "maximum context",
            "context size has been exceeded",
            "too long",
            "reduce the length",
        )
    )


class OpenAIClient:
    """Thin wrapper over the OpenAI SDK pointed at any compatible endpoint."""

    _fulloch_remote = True
    research_output_ceiling = REMOTE_RESEARCH_MAX_TOKENS

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        read_timeout: float = DEFAULT_READ_TIMEOUT,
        generation_timeout: float = DEFAULT_GENERATION_TIMEOUT,
    ):

        self.model = model
        self.base_url = base_url
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._generation_timeout = generation_timeout
        self.image_input = False
        self._client = self._build_client(api_key)

    def _recover_local_server(self, reason: str, *, only_if_dead: bool = False) -> bool:
        """Restart the bundled server after a failed local request, if available."""
        restart = getattr(self, "_fulloch_restart_local_server", None)
        if restart is None:
            return False
        if only_if_dead:
            process = getattr(self, "_fulloch_local_process", None)
            if process is None or process.poll() is None:
                return False
        record_failure = getattr(self, "_fulloch_record_local_server_failure", None)
        if record_failure is not None:
            try:
                record_failure(reason)
            except Exception:  # noqa: BLE001 - diagnostics must not block recovery
                logger.exception("Could not record local llama-server request failure")
        try:
            restart(reason)
        except Exception:  # noqa: BLE001 - preserve the caller's useful fallback
            logger.exception("Local llama-server recovery failed")
        return True

    def _build_client(self, api_key: str):
        from openai import OpenAI
        timeout = httpx.Timeout(self._read_timeout, connect=self._connect_timeout)
        return OpenAI(
            base_url=self.base_url,
            api_key=api_key or "not-needed",
            timeout=timeout,
            max_retries=0,
        )

    def set_model(self, model: str) -> None:
        """Swap the model used for subsequent requests.

        The model is a per-request string (see `generate`'s `model=self.model`),
        not baked into the connection, so this is a cheap live swap — no new
        client, no reconnect. Callers serialise it against in-flight turns.
        """
        self.model = model
        self.__dict__.pop("_research_token_counts", None)
        self.__dict__.pop("_research_tokenizer_unavailable", None)

    def set_api_key(self, api_key: str) -> None:
        """Swap the API key live — rebuilds the SDK client in-place, no restart needed."""
        self._client = self._build_client(api_key)

    def ping(self) -> tuple[bool, str]:
        """Lightweight reachability probe using this client's own auth + timeout.

        Returns (ok, error). Reuses the configured client so the base_url, API
        key and (fast-fail) connect timeout match the real runtime path — a down
        endpoint, a bad URL, or a non-existent model all come back as ok=False
        with a human-readable error the dashboard can surface. Called off the hot
        path (startup probe), so the one 1-token completion's cost is irrelevant.
        """
        try:
            self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": LLM_CONNECTION_USER_PROMPT}],
                max_tokens=1,
                timeout=httpx.Timeout(min(10, self._read_timeout), connect=min(2, self._connect_timeout)),
            )
            return True, ""
        except Exception as e:  # noqa: BLE001 — any failure means "not usable as configured"
            return False, type(e).__name__

    def health_check(self) -> tuple[bool, str]:
        """Idle background check. Avoid generating tokens on healthy servers."""
        try:
            if getattr(self, "_fulloch_local_server", False):
                response = httpx.get(self.base_url.removesuffix("/v1") + "/health", timeout=3)
                response.raise_for_status()
            else:
                listing = self._client.models.list(timeout=httpx.Timeout(5, connect=min(2, self._connect_timeout)))
                models = getattr(listing, "data", None)
                if not models or (self.model != DEFAULT_MODEL and not any(getattr(m, "id", None) == self.model for m in models)):
                    # Aliases and single-model servers need not advertise the
                    # configured name. Confirm by inference before failing over.
                    return self.ping()
            return True, ""
        except Exception as exc:
            if not getattr(self, "_fulloch_local_server", False) and getattr(exc, "status_code", 0) in (
                400, 401, 403, 404, 405, 501,
            ):
                return self.ping()
            return False, type(exc).__name__

    def probe_context_tokens(self) -> int | None:
        """Best-effort context window from the server's own ``/props`` endpoint.

        llama.cpp serves ``default_generation_settings.n_ctx`` at ``/props``
        (outside the OpenAI ``/v1`` prefix), authenticated with the same key
        as completions — an endpoint that 401s on every route needs the key
        here too. Any failure (unreachable server, no /props, unexpected
        shape) returns None so the caller falls back to its conservative
        default. Called once per remote tier at startup, off the hot path.
        """
        try:
            root = self.base_url.rstrip("/").removesuffix("/v1")
            api_key = getattr(self._client, "api_key", None)
            headers = (
                {"Authorization": f"Bearer {api_key}"}
                if api_key and api_key != "not-needed" else {}
            )
            response = httpx.get(
                f"{root}/props", headers=headers,
                timeout=httpx.Timeout(5, connect=min(2, self._connect_timeout)),
            )
            response.raise_for_status()
            n_ctx = (response.json().get("default_generation_settings") or {}).get("n_ctx")
            if isinstance(n_ctx, bool):
                return None
            n_ctx = int(n_ctx)
            return n_ctx if n_ctx > 0 else None
        except Exception as exc:  # noqa: BLE001 - detection must never block tier loading
            logger.debug("Context-window probe failed for %s: %s", self.base_url, exc)
            return None

    def _messages(self, system_prompt, history, user_prompt):
        messages = [{"role": "system", "content": system_prompt}]
        if history:
            messages.extend(history)
        if user_prompt is not None:
            messages.append({"role": "user", "content": user_prompt})
        return messages

    def count_message_tokens(self, messages: list, *, thinking_mode: bool = False) -> int:
        """Count prompt tokens via the server's chat template.

        llama.cpp exposes a ``/v1/chat/completions`` request with
        ``max_tokens=1`` and reads back ``usage.prompt_tokens``, which is the
        authoritative count for the exact chat template the server will apply
        (including the reasoning switch). Unsupported or unavailable endpoints
        raise so the budget's conservative estimator remains the fallback.

        Keep this established SDK completion probe unless a replacement is
        reviewed against agentic budget admission. It performs full prompt
        prefill plus up to one output token; the budget's bounded in-memory
        cache avoids repeats while entries remain cached. It uses its own timeout
        and does not inherit generate()'s application-level recovery handling.
        """
        if not messages:
            raise ValueError("No messages to count")
        client = self._client.with_options(timeout=10.0, max_retries=0)
        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=1,
            temperature=0.0,
            extra_body={"chat_template_kwargs": {"enable_thinking": bool(thinking_mode)}},
        )
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        if not isinstance(prompt_tokens, int) or prompt_tokens <= 0:
            raise ValueError("Server did not report prompt token usage")
        return prompt_tokens

    def count_research_tokens(self, system_prompt: str, user_prompt: str) -> int:
        """Tokenize locally without generating or prefilling a KV-cache slot."""
        if not getattr(self, "_fulloch_local_server", False):
            raise ValueError("No matching local tokenizer endpoint")
        if getattr(self, "_research_tokenizer_unavailable", False):
            raise ValueError("Tokenizer endpoint unavailable")
        key = hashlib.sha256(json.dumps(
            [self.model, system_prompt, user_prompt], ensure_ascii=False,
        ).encode("utf-8")).hexdigest()
        cache = self.__dict__.setdefault("_research_token_counts", {})
        if key in cache:
            return cache[key]
        root = str(self.base_url).rstrip("/")
        if root.endswith("/v1"):
            root = root[:-3]
        try:
            template = httpx.post(
                root + "/apply-template",
                json={"messages": self._messages(system_prompt, [], user_prompt),
                      "add_generation_prompt": True, "chat_template_kwargs": {"enable_thinking": False}},
                timeout=2.0,
            )
            template.raise_for_status()
            prompt = template.json()["prompt"]
            if not isinstance(prompt, str):
                raise ValueError("Invalid template response")
            tokens = httpx.post(root + "/tokenize", json={"content": prompt, "add_special": False}, timeout=2.0)
            tokens.raise_for_status()
            token_ids = tokens.json()["tokens"]
            if not isinstance(token_ids, list) or any(
                not isinstance(token, int) or isinstance(token, bool) or token < 0 for token in token_ids
            ):
                raise ValueError("Invalid token IDs")
            count = len(token_ids)
            if count <= 0:
                raise ValueError("Empty tokenizer response")
        except Exception:
            self._research_tokenizer_unavailable = True
            raise
        if len(cache) >= 128:
            cache.pop(next(iter(cache)))
        cache[key] = count
        return count

    def server_gpu_memory_metrics(self) -> dict:
        """Bounded NVIDIA driver measurement for the actual local server PID.

        llama-server's Prometheus endpoint does not expose CUDA allocator
        counters. Driver process memory includes model and KV allocations;
        unavailable drivers/permissions simply leave this diagnostic absent.
        """
        if not getattr(self, "_fulloch_local_server", False):
            return {}
        process = getattr(self, "_fulloch_local_process", None)
        pid = getattr(process, "pid", None)
        if not isinstance(pid, int) or process.poll() is not None:
            return {}
        try:
            response = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=1.0, check=True,
            )
            values = []
            for line in response.stdout.splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) == 2 and parts[0] == str(pid):
                    value = int(parts[1])
                    if value >= 0:
                        values.append(value * 1024 * 1024)
            return {"gpu_allocated_bytes": sum(values)} if values else {}
        except (OSError, subprocess.SubprocessError, ValueError):
            return {}

    def generate(
        self,
        user_prompt: Optional[str] = None,
        grammar=None,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        cancel_check: Optional[Callable[[], bool]] = None,
        history: Optional[list] = None,
        thinking_mode: bool = False,
        stats=None,
        read_timeout: float | None = None,
        generation_timeout: float | None = None,
        recover_on_failure: bool = True,
        output_policy: str = "conversation",
        diagnostics: dict | None = None,
        response_schema: dict | None = None,
        failure_capture: Callable[[dict], None] | None = None,
        request_admission: Callable[[], float | None] | None = None,
        image_url: str | None = None,
    ) -> str:
        from openai import APIConnectionError, APITimeoutError, BadRequestError

        messages = self._messages(system_prompt, history, user_prompt)
        if image_url is not None:
            if not self.image_input or user_prompt is None:
                raise ValueError("Image input is not enabled for this model")
            messages[-1]["content"] = [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]
        json_mode = grammar is not None or response_schema is not None

        # Clamp to the remote ceiling (see REMOTE_*_MAX_TOKENS): no grammar bounds
        # generation here, so the caller's N_CONTEXT-sized default would otherwise
        # let a single answer run to thousands of tokens. A caller asking for less
        # (e.g. the 256-token web summariser) is honoured.
        if output_policy not in {"conversation", "research"}:
            raise ValueError("Unknown output policy")
        context = getattr(self, "context_tokens", None)
        research_ceiling = (
            context if isinstance(context, int) and not isinstance(context, bool) and context > 0
            else REMOTE_RESEARCH_MAX_TOKENS
        )
        # A declared capable tier gets its own ceilings instead of inheriting
        # the compact model's (the label travels from the cascade as
        # `_fulloch_capability`; never inferred from model names).
        capable = getattr(self, "_fulloch_capability", None) == "capable"
        # Research callers fit input, output and headroom to this configured
        # window. Do not silently reinstate an 8K output cap on larger windows.
        if output_policy == "research":
            ceiling = research_ceiling
        elif thinking_mode:
            ceiling = REMOTE_THINK_MAX_TOKENS_CAPABLE if capable else REMOTE_THINK_MAX_TOKENS
        else:
            ceiling = REMOTE_REPLY_MAX_TOKENS_CAPABLE if capable else REMOTE_REPLY_MAX_TOKENS
        requested_limit = max_new_tokens
        max_new_tokens = min(max_new_tokens, ceiling)

        t_call = time.monotonic()
        request_generation_timeout = generation_timeout or self._generation_timeout
        from .model_cascade import failover_deadline

        budget = failover_deadline.get()
        if budget is not None:
            limit, candidates = budget
            remaining = limit - t_call
            if remaining <= 0:
                raise RemoteUnreachable("Failover time budget exhausted")
            request_generation_timeout = min(request_generation_timeout, remaining)
            read_timeout = min(read_timeout or self._read_timeout, remaining / candidates)
        deadline = t_call + request_generation_timeout
        ttft = None
        out_tokens = 0
        full_text = ""
        usage = None
        stream = None
        finish_reason = None
        termination = "completed"
        error_category = None
        reported_model = None
        server_build = None
        restarted = False
        transport_requests = []
        if diagnostics is None:
            diagnostics = {}
        try:
            kwargs = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_new_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
                # Disable Qwen3 reasoning via the chat template's documented kwarg
                # rather than a /no_think string in the prompt. The text switch
                # collided with server-side reasoning control (e.g. llama-server's
                # --reasoning-budget 0): the model emitted a stray </think> mid-JSON
                # and looped, breaking the emission. chat_template_kwargs renders
                # the template with thinking off cleanly (no prompt pollution).
                # Servers that don't recognise it ignore the extra field.
                "extra_body": {"chat_template_kwargs": {"enable_thinking": thinking_mode}},
            }
            if json_mode:
                gbnf = _load_gbnf() if response_schema is None else None
                if response_schema is not None:
                    kwargs["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {"name": "research_stage", "strict": False, "schema": response_schema},
                    }
                elif gbnf:
                    # A real grammar is strictly tighter than json_object mode —
                    # and llama-server silently drops a custom grammar in favour
                    # of a trivial schema-derived one whenever response_format
                    # is also present (see common/chat.cpp), so send grammar
                    # alone, never both.
                    kwargs["extra_body"]["grammar"] = gbnf
                else:
                    kwargs["response_format"] = {"type": "json_object"}
            client = self._client
            if read_timeout is not None:
                client = client.with_options(
                    timeout=httpx.Timeout(read_timeout, connect=min(read_timeout, self._connect_timeout))
                )
            try:
                transport_requests.append({"kind": "generation", "state": "dispatched"})
                stream = client.chat.completions.create(**kwargs)
            except BadRequestError as exc:
                transport_requests[-1].update(state="rejected", status_code=exc.status_code,
                                              elapsed_ms=round((time.monotonic() - t_call) * 1000))
                if response_schema is None or _is_context_error(exc):
                    raise
                # Some OpenAI-compatible servers do not implement JSON Schema;
                # make one bounded retry with their common JSON-object mode.
                remaining = request_admission() if request_admission is not None else None
                if remaining is not None:
                    retry_timeout = min(remaining, read_timeout if read_timeout is not None else self._read_timeout)
                    client = client.with_options(
                        timeout=httpx.Timeout(retry_timeout, connect=min(retry_timeout, self._connect_timeout))
                    )
                kwargs["response_format"] = {"type": "json_object"}
                transport_requests.append({"kind": "schema_compatibility", "state": "dispatched"})
                stream = client.chat.completions.create(**kwargs)
            try:
                for chunk in stream:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"LLM generation exceeded the {request_generation_timeout:.0f}s deadline"
                        )
                    if cancel_check is not None and cancel_check():
                        logger.info("Remote LLM generation cancelled")
                        termination = "cancelled"
                        break
                    if getattr(chunk, "usage", None):
                        usage = chunk.usage
                    reported_model = getattr(chunk, "model", None) or reported_model
                    server_build = getattr(chunk, "system_fingerprint", None) or server_build
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    finish_reason = getattr(chunk.choices[0], "finish_reason", None) or finish_reason
                    content = getattr(delta, "content", None)
                    if content:
                        if ttft is None:
                            ttft = time.monotonic() - t_call
                        out_tokens += 1
                        full_text += content
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
        except (APIConnectionError, APITimeoutError) as e:
            termination = "timed_out" if isinstance(e, APITimeoutError) else "failed"
            error_category = type(e).__name__
            local_restarted = recover_on_failure and self._recover_local_server(
                f"{type(e).__name__}: {e}", only_if_dead=isinstance(e, APITimeoutError),
            )
            restarted = bool(local_restarted)
            if local_restarted:
                raise RemoteUnreachable(f"Local llama-server failed and was restarted: {type(e).__name__}: {e}") from e
            # No usable response → degrade. (A read timeout *after* partial
            # content falls through below and returns what we have.)
            if not full_text:
                raise RemoteUnreachable(f"{type(e).__name__}: {e}") from e
        except TimeoutError as e:
            termination, error_category = "timed_out", type(e).__name__
            if recover_on_failure and self._recover_local_server(str(e), only_if_dead=True):
                restarted = True
                raise RemoteUnreachable(f"Local llama-server timed out and was restarted: {e}") from e
            raise RemoteUnreachable(str(e)) from e
        except BadRequestError as e:
            termination, error_category = "failed", type(e).__name__
            if _is_context_error(e):
                raise ContextExhaustedError(str(e)) from e
            raise
        except Exception as e:
            termination, error_category = "failed", type(e).__name__
            # Any *other* failure mid-stream: the server closed the connection
            # after the 200 (the httpcore "receive_response_body.failed
            # GeneratorExit" symptom), sent a malformed/error SSE chunk, or the
            # SDK raised on decode. The narrow catches above only cover
            # connect/timeout/bad-request, so without this such a failure crashed
            # the whole turn with an opaque error and the user heard nothing.
            # Degrade like an unreachable endpoint: keep any partial text, else
            # raise RemoteUnreachable so the agent loop speaks its fallback. Log
            # the concrete type so the cause is visible next time.
            if _is_context_error(e):
                raise ContextExhaustedError(str(e)) from e
            if getattr(e, "status_code", 0) == 503 and "loading model" in str(e).casefold():
                # llama-server deliberately answers 503 while a model is being
                # loaded. This is an admission state, not evidence that a
                # healthy process should be restarted again.
                raise RemoteUnreachable("Local llama-server is still loading the model") from e
            logger.warning("LLM stream failed mid-response: %s", type(e).__name__)
            if recover_on_failure and self._recover_local_server(f"{type(e).__name__}: {e}"):
                restarted = True
                raise RemoteUnreachable(f"Local llama-server failed and was restarted: {type(e).__name__}: {e}") from e
            if not full_text:
                raise RemoteUnreachable(f"{type(e).__name__}: {e}") from e
        finally:
            if termination == "completed":
                termination = "truncated" if finish_reason == "length" else "empty" if not full_text.strip() else "completed"
            if diagnostics is not None:
                details = getattr(usage, "completion_tokens_details", None)
                diagnostics.update({
                    "requested_output_tokens": requested_limit,
                    "effective_output_tokens": max_new_tokens,
                    "output_policy": output_policy, "thinking_mode": thinking_mode,
                    "finish_reason": finish_reason, "termination": termination,
                    "error_category": error_category, "visible_chars": len(full_text),
                    "elapsed_ms": round((time.monotonic() - t_call) * 1000),
                    "ttft_ms": round(ttft * 1000) if ttft is not None else None,
                    "prompt_tokens": getattr(usage, "prompt_tokens", None),
                    "completion_tokens": getattr(usage, "completion_tokens", None),
                    "reasoning_tokens": getattr(details, "reasoning_tokens", None),
                    "model": self.model, "reported_model": str(reported_model)[:200] if reported_model else None,
                    "server_build": str(server_build)[:200] if server_build else None,
                    "local_build": str(getattr(getattr(self, "_fulloch_local_process", None),
                                               "_fulloch_build", ""))[:200] or None,
                    "context_tokens": getattr(self, "context_tokens", None),
                    "read_timeout_seconds": read_timeout if read_timeout is not None else self._read_timeout,
                    "generation_timeout_seconds": request_generation_timeout,
                    "recovery_allowed": recover_on_failure, "restarted": restarted,
                    "transport_requests": transport_requests,
                })
                if transport_requests:
                    transport_requests[-1].update({
                        key: diagnostics[key] for key in ("termination", "finish_reason", "elapsed_ms",
                                                         "prompt_tokens", "completion_tokens", "error_category")
                    })
            if output_policy == "research" and failure_capture is not None and full_text:
                invalid_json = False
                if json_mode:
                    try:
                        json.loads(full_text)
                    except ValueError:
                        invalid_json = True
                if termination != "completed" or invalid_json:
                    # Explicit diagnostic consumers own review/redaction and storage.
                    # Never send prompt/history/auth or hidden reasoning to the sink.
                    try:
                        failure_capture({"diagnostics": dict(diagnostics), "emission": full_text[:8192],
                                         "capture_clipped": len(full_text) > 8192})
                    except Exception:  # Diagnostics must not interfere with work/recovery.
                        logger.warning("Controlled research emission capture failed")

        if stats is not None:
            stats.llm_calls += 1
            stats.llm_gen_seconds += time.monotonic() - t_call
            if ttft is not None and stats.llm_ttft is None:
                stats.llm_ttft = ttft
            if usage is not None:
                stats.llm_output_tokens += getattr(usage, "completion_tokens", 0) or out_tokens
                stats.llm_prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            else:
                stats.llm_output_tokens += out_tokens

        # Research retries belong to the worker, which admits and charges each
        # fresh request. Never close or repair its emission in the transport;
        # even syntactically valid JSON at a length/timeout boundary is incomplete.
        if output_policy == "research" and termination != "completed":
            full_text = ""
        if json_mode and full_text and output_policy != "research":
            full_text = self._ensure_json(
                full_text,
                messages,
                max_new_tokens,
                cancel_check=cancel_check,
                deadline=deadline,
                recover_on_failure=recover_on_failure,
                diagnostics=diagnostics,
                stats=stats,
            )

        return full_text

    @staticmethod
    def _close_truncated_json(text: str) -> Optional[str]:
        """Try to close a truncated JSON object by appending the missing brackets.

        Walks the string tracking both brace/bracket depth and string state, then
        appends the closing chars in reverse order. Returns the closed string if
        it parses, else None. Handles the common max_tokens cut-off case where the
        model simply ran out of budget mid-object.
        """
        stack = []
        in_str = False
        escape = False
        for c in text:
            if in_str:
                if escape:
                    escape = False
                elif c == "\\":
                    escape = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c in "{[":
                stack.append("}" if c == "{" else "]")
            elif c in "}]" and stack and stack[-1] == c:
                stack.pop()
        if not stack:
            return None  # already balanced — let normal json.loads handle it
        closed = text + "".join(reversed(stack))
        try:
            json.loads(closed)
            return closed
        except Exception:
            return None

    def _ensure_json(
        self,
        text: str,
        messages: list,
        max_new_tokens: int,
        *,
        cancel_check: Optional[Callable[[], bool]] = None,
        deadline: Optional[float] = None,
        recover_on_failure: bool = True,
        diagnostics: dict | None = None,
        stats=None,
    ) -> str:
        """Validate the JSON; cheap local close attempt, then one repair round-trip.

        The agent loop already tolerates an unparseable emission, so a failed
        repair degrades to its generic retry rather than crashing.
        """
        try:
            json.loads(text)
            return text
        except Exception:
            pass
        # Fast path: try closing a truncated object (missing closing braces from a
        # max_tokens cut-off) before paying for an LLM repair round-trip.
        closed = self._close_truncated_json(text)
        if closed is not None:
            logger.debug("Remote JSON was truncated; closed locally")
            return closed
        # Tool-call markup drift: models trained on XML function calling can
        # emit their native syntax (<tool_call><function=name>…) instead of the
        # JSON action object. Markup-only emissions have no '{', so they would
        # hit the prose skip below and be spoken verbatim. Salvage locally —
        # free and instant; anything unconvertible still earns a repair
        # round-trip (the model can see its own markup and re-issue JSON).
        markup = has_tool_call_markup(text)
        if markup:
            converted = convert_tool_call_markup(text)
            if converted is not None:
                logger.info(
                    "Remote output was tool-call markup; converted locally to %d action(s)",
                    len(converted["actions"]),
                )
                return json.dumps(converted)
            logger.warning(
                "Remote output contains unconvertible tool-call markup; attempting JSON repair"
            )
        # Only *malformed JSON* (an object that's wrapped or truncated) is worth a
        # repair round-trip. Plain prose with no object delimiter isn't an attempt
        # at JSON — the repair just returns prose again (a wasted ~seconds-long
        # call), and the agent loop recovers prose as a spoken reply anyway. So
        # skip the repair unless there's a `{` to fix or markup to re-issue.
        if "{" not in text and not markup:
            logger.debug("Remote output is prose, not JSON; skipping repair round-trip")
            return text
        if cancel_check is not None and cancel_check():
            logger.info("Skipping JSON repair for cancelled LLM generation")
            return text
        remaining = (deadline - time.monotonic()) if deadline is not None else self._generation_timeout
        if remaining <= 0:
            error = TimeoutError("LLM generation deadline elapsed before JSON repair")
            if recover_on_failure and self._recover_local_server(str(error), only_if_dead=True):
                raise RemoteUnreachable(f"Local llama-server timed out and was restarted: {error}") from error
            raise RemoteUnreachable(str(error)) from error
        logger.debug("Remote JSON invalid; attempting one repair")
        started = time.monotonic()
        event = {"kind": "client_format_repair", "state": "dispatched", "termination": "failed"}
        if diagnostics is not None:
            diagnostics.setdefault("transport_requests", []).append(event)
        resp = None
        try:
            from openai import APIConnectionError, APITimeoutError

            repair = messages + [
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": JSON_REPAIR_USER_PROMPT,
                },
            ]
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=repair,
                temperature=0.0,
                max_tokens=max_new_tokens,
                response_format={"type": "json_object"},
                timeout=min(self._read_timeout, remaining),
            )
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("LLM generation deadline elapsed during JSON repair")
            if cancel_check is not None and cancel_check():
                logger.info("Discarding JSON repair result for cancelled LLM generation")
                return text
            fixed = resp.choices[0].message.content or text
            json.loads(fixed)
            event["termination"] = "completed"
            return fixed
        except (APIConnectionError, APITimeoutError) as e:
            event.update(error_category=type(e).__name__, termination="timed_out" if isinstance(e, APITimeoutError) else "failed")
            if recover_on_failure and self._recover_local_server(
                f"JSON repair {type(e).__name__}: {e}", only_if_dead=isinstance(e, APITimeoutError),
            ):
                event["restarted"] = True
                raise RemoteUnreachable(
                    f"Local llama-server failed and was restarted during JSON repair: {type(e).__name__}: {e}"
                ) from e
            raise RemoteUnreachable(f"{type(e).__name__}: {e}") from e
        except TimeoutError as e:
            event.update(error_category=type(e).__name__, termination="timed_out")
            if recover_on_failure and self._recover_local_server(str(e), only_if_dead=True):
                event["restarted"] = True
                raise RemoteUnreachable(f"Local llama-server timed out and was restarted: {e}") from e
            raise RemoteUnreachable(str(e)) from e
        except Exception as e:
            event["error_category"] = type(e).__name__
            # A 5xx from the local server is a server failure even though the
            # original streaming response completed. Preserve diagnostics and
            # recycle it just like a stream disconnect; malformed repair output
            # itself remains a normal parse failure for the agent loop to handle.
            status_code = getattr(e, "status_code", 0)
            if status_code >= 500:
                if recover_on_failure and self._recover_local_server(f"JSON repair {type(e).__name__}: {e}"):
                    event["restarted"] = True
                    raise RemoteUnreachable(
                        f"Local llama-server failed and was restarted during JSON repair: {type(e).__name__}: {e}"
                    ) from e
            return text  # let the agent loop's parse-failure path handle it
        finally:
            repair_usage = getattr(resp, "usage", None)
            event.update({
                "elapsed_ms": round((time.monotonic() - started) * 1000),
                "finish_reason": getattr(resp.choices[0], "finish_reason", None) if resp else None,
                "prompt_tokens": getattr(repair_usage, "prompt_tokens", None),
                "completion_tokens": getattr(repair_usage, "completion_tokens", None),
                "recovery_allowed": recover_on_failure,
            })
            if stats is not None:
                stats.llm_calls += 1
                stats.llm_gen_seconds += time.monotonic() - started
                stats.llm_prompt_tokens += getattr(repair_usage, "prompt_tokens", 0) or 0
                stats.llm_output_tokens += getattr(repair_usage, "completion_tokens", 0) or 0


def _resolve_api_key(explicit: str = "") -> str:
    return (
        explicit
        or os.environ.get("LLM_API_KEY", "")
        or os.environ.get("OPENAI_API_KEY", "")
        or "not-needed"
    )


def load_openai(
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,  # accepted but ignored — key comes from credentials.json
    connect_timeout=None,
    read_timeout=None,
    vision: bool = True,
    endpoint_id: str | None = None,
    bundled: bool = False,
    **opts,
):
    """Build the remote client. Returns (AGENT_JSON_SENTINEL, OpenAIClient).

    The sentinel stands in for the local GBNF grammar so the agent loop's
    `grammar=host.grammar` call still signals "constrain to agent JSON".
    """
    # model is optional — blank falls back to DEFAULT_MODEL, which single-model
    # servers ignore (only multi-model endpoints need a real name).
    model = model or DEFAULT_MODEL
    # Normalise: add a scheme if missing, drop a trailing slash (which would
    # otherwise produce "…//chat/completions").
    base_url = normalize_url(base_url or DEFAULT_BASE_URL)
    if bundled:
        key = "not-needed"
    elif endpoint_id:
        from server.credentials_store import endpoint_key

        key = endpoint_key(endpoint_id, base_url) or "not-needed"
    else:
        key = _resolve_api_key()
    client = OpenAIClient(
        model=model,
        base_url=base_url,
        api_key=key,
        connect_timeout=float(connect_timeout) if connect_timeout else DEFAULT_CONNECT_TIMEOUT,
        read_timeout=float(read_timeout) if read_timeout else DEFAULT_READ_TIMEOUT,
        generation_timeout=(
            float(opts["generation_timeout"])
            if opts.get("generation_timeout") is not None
            else DEFAULT_GENERATION_TIMEOUT
        ),
    )
    client.image_input = vision
    client._priority_id = endpoint_id
    logger.info("Remote LLM backend: %s @ %s", model, base_url)
    return AGENT_JSON_SENTINEL, client


def test_connection(
    base_url: str,
    model: str,
    api_key: str = "",
    connect_timeout: float = 2.0,
    read_timeout: float = 10.0,
) -> dict:
    """Probe an endpoint with a 1-token completion. Returns {ok, error}.

    Used by the wizard's 'Test connection' button (a deliberate pre-flight,
    unlike the runtime call-and-catch). A slightly looser connect timeout here
    since the user is actively waiting. A blank api_key falls back to the env
    key (LLM_API_KEY / OPENAI_API_KEY) so the test mirrors runtime.
    """
    try:
        from openai import OpenAI

        client = OpenAI(
            base_url=base_url,
            api_key=_resolve_api_key(api_key),
            timeout=httpx.Timeout(read_timeout, connect=connect_timeout),
            max_retries=0,
        )
        client.chat.completions.create(
            model=model or DEFAULT_MODEL,
            messages=[{"role": "user", "content": LLM_CONNECTION_USER_PROMPT}],
            max_tokens=1,
        )
        return {"ok": True, "error": None}
    except Exception as e:  # noqa: BLE001
        # Some providers echo the invalid API key in their error message.
        return {"ok": False, "error": f"{type(e).__name__}: {e}".replace(_resolve_api_key(api_key), "***")}


def list_models(
    base_url: str, api_key: str = "", connect_timeout: float = 2.0, read_timeout: float = 10.0
) -> dict:
    """List the models an OpenAI-compatible endpoint advertises (`GET /v1/models`).

    Returns {ok, models (sorted ids), error}. Lets the UI offer a picker after a
    successful test connection instead of free-text entry. Not every server
    implements the endpoint — a failure degrades to {ok: False} and the caller
    falls back to manual entry.
    """
    try:
        from openai import OpenAI

        client = OpenAI(
            base_url=normalize_url(base_url),
            api_key=api_key or "not-needed",
            timeout=httpx.Timeout(read_timeout, connect=connect_timeout),
            max_retries=0,
        )
        resp = client.models.list()
        ids = sorted({m.id for m in resp.data if getattr(m, "id", None)})
        return {"ok": True, "models": ids, "error": None}
    except Exception as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"
        return {"ok": False, "models": [], "error": error.replace(api_key, "***") if api_key else error}
