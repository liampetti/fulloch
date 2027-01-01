"""OpenAI-compatible remote LLM backend and graceful degradation."""

import json
import sys
import types

import pytest

pytest.importorskip("openai")
pytest.importorskip("httpx")
import httpx  # noqa: E402

from core import llm_openai  # noqa: E402
from core.slm import ContextExhaustedError, RemoteUnreachable, generate_slm  # noqa: E402
from core.turn_stats import TurnStats  # noqa: E402

# --- fakes ------------------------------------------------------------------


def _chunk(content=None, usage=None):
    choices = (
        [types.SimpleNamespace(delta=types.SimpleNamespace(content=content))]
        if content is not None
        else []
    )
    return types.SimpleNamespace(choices=choices, usage=usage)


class _FakeCompletions:
    def __init__(self, behavior):
        self.behavior = behavior
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return self.behavior(kwargs)


def _make_client(behavior):
    c = llm_openai.OpenAIClient(model="m", base_url="http://x/v1", api_key="k")
    comp = _FakeCompletions(behavior)
    c._client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=comp))
    return c, comp


# --- generate ---------------------------------------------------------------


def test_streams_and_records_stats():
    usage = types.SimpleNamespace(completion_tokens=2, prompt_tokens=5)
    c, _ = _make_client(lambda k: iter([_chunk("Hel"), _chunk("lo"), _chunk(None, usage=usage)]))
    stats = TurnStats()
    out = c.generate(user_prompt="hi", system_prompt="sys", stats=stats)
    assert out == "Hello"
    assert stats.llm_calls == 1
    assert stats.llm_output_tokens == 2
    assert stats.llm_prompt_tokens == 5
    assert stats.llm_ttft is not None


def test_json_mode_sends_gbnf_grammar():
    # The real agent.gbnf ships in the repo, so json_mode should send it
    # verbatim as a llama.cpp-extension `grammar` field rather than
    # response_format — llama-server silently drops a custom grammar whenever
    # response_format is also present (see core/llm_openai.py's generate()).
    c, comp = _make_client(lambda k: iter([_chunk('{"reply":"hi"}')]))
    out = c.generate(user_prompt="hi", grammar=llm_openai.AGENT_JSON_SENTINEL)
    assert out == '{"reply":"hi"}'
    assert "response_format" not in comp.last_kwargs
    grammar = comp.last_kwargs["extra_body"]["grammar"]
    assert 'actions-array ::= "[" ws action ("," ws action){0,2} "]" ws' in grammar
    assert 'args ::= "[" ws (arg-value ("," ws arg-value)*)? "]" ws' in grammar


def test_legacy_seeded_grammar_rejects_empty_plans_without_rewriting_the_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FULLOCH_SEED_DIR", str(tmp_path / "missing-seed"))
    path = tmp_path / "data" / "models" / "grammars" / "agent.gbnf"
    path.parent.mkdir(parents=True)
    old_rule = 'actions-array ::= "[" ws (action ("," ws action){0,2})? "]" ws'
    original = f"root ::= actions-array\n{old_rule}\n"
    path.write_text(original)
    monkeypatch.setattr(llm_openai, "_gbnf_text", None)
    monkeypatch.setattr(llm_openai, "_gbnf_load_failed", False)
    grammar = llm_openai._load_gbnf()
    assert 'actions-array ::= "[" ws action ("," ws action){0,2} "]" ws' in grammar
    assert path.read_text() == original


def test_json_mode_uses_image_grammar_instead_of_stale_volume_copy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seed = tmp_path / "seed"
    monkeypatch.setenv("FULLOCH_SEED_DIR", str(seed))
    monkeypatch.setattr(llm_openai, "_gbnf_text", None)
    monkeypatch.setattr(llm_openai, "_gbnf_load_failed", False)
    bundled = seed / "grammars" / "agent.gbnf"
    bundled.parent.mkdir(parents=True)
    bundled.write_text('root ::= "bundled"\n')
    volume = tmp_path / "data" / "models" / "grammars" / "agent.gbnf"
    volume.parent.mkdir(parents=True)
    volume.write_text('root ::= "old"\n')

    client, completions = _make_client(lambda k: iter([_chunk('{"reply":"hi"}')]))
    client.generate(user_prompt="hi", grammar=llm_openai.AGENT_JSON_SENTINEL)

    assert completions.last_kwargs["extra_body"]["grammar"] == bundled.read_text()
    assert volume.read_text() == 'root ::= "old"\n'


def test_response_schema_uses_schema_mode_without_changing_agent_grammar():
    c, comp = _make_client(lambda _kwargs: iter([_chunk('{"actions":[]}')]))
    schema = {"type": "object", "properties": {"actions": {"type": "array"}},
              "required": ["actions"], "additionalProperties": False}
    out = c.generate(user_prompt="plan", response_schema=schema, output_policy="research")
    assert out == '{"actions":[]}'
    assert comp.last_kwargs["response_format"]["type"] == "json_schema"
    assert comp.last_kwargs["response_format"]["json_schema"]["schema"] == schema
    assert "grammar" not in comp.last_kwargs["extra_body"]


@pytest.mark.parametrize("context", [12_288, 32_768, 65_536])
def test_research_output_uses_configured_context_instead_of_the_fixed_remote_ceiling(context):
    client, completions = _make_client(lambda kwargs: iter([_chunk('{"learning":"Scoped observation."}')]))
    client.context_tokens = context
    requested = context - 2000
    client.generate(user_prompt="Review retained evidence.", output_policy="research",
                    response_schema={"type": "object"}, max_new_tokens=requested)
    assert completions.last_kwargs["max_tokens"] == requested
    client.generate(user_prompt="Say hello.", max_new_tokens=requested)
    assert completions.last_kwargs["max_tokens"] == llm_openai.REMOTE_REPLY_MAX_TOKENS


def test_response_schema_falls_back_once_to_json_object(monkeypatch):
    from openai import BadRequestError

    calls = []

    def behavior(kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise BadRequestError("unsupported schema",
                                   response=httpx.Response(400, request=httpx.Request("POST", "http://x")),
                                   body={})
        return iter([_chunk('{"ok":true}')])

    client, completions = _make_client(behavior)
    response = client.generate(user_prompt="verify", response_schema={"type": "object"})
    assert response == '{"ok":true}'
    assert len(calls) == 2
    assert calls[1]["response_format"] == {"type": "json_object"}


def test_schema_compatibility_retry_requires_worker_admission():
    from openai import BadRequestError

    calls, admissions = [], []

    def behavior(kwargs):
        calls.append(kwargs)
        raise BadRequestError("unsupported schema",
                              response=httpx.Response(400, request=httpx.Request("POST", "http://x")), body={})

    def admit():
        admissions.append(True)
        raise RuntimeError("worker budget exhausted")

    client, _ = _make_client(behavior)
    with pytest.raises(RemoteUnreachable):
        client.generate(user_prompt="verify", response_schema={"type": "object"}, output_policy="research",
                        recover_on_failure=False, request_admission=admit)
    assert len(calls) == len(admissions) == 1


@pytest.mark.parametrize("emission,finish,expected", [
    ('{"answers":[]', "stop", '{"answers":[]'),
    ('{"answers":oops}', "stop", '{"answers":oops}'),
    ('{"answers":[]}', "length", ""),
    ('{"answers":[]', "length", ""),
])
def test_research_sdk_never_repairs_or_closes_emissions(emission, finish, expected):
    from openai import OpenAI

    requests = []

    def handle(request):
        requests.append(request)
        chunk = {"id": "fixture", "object": "chat.completion.chunk", "created": 0,
                 "model": "fixture-model", "choices": [{"index": 0,
                 "delta": {"content": emission}, "finish_reason": finish}],
                 "usage": {"prompt_tokens": 32, "completion_tokens": 12, "total_tokens": 44}}
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

    c = llm_openai.OpenAIClient("fixture-model", "http://fixture/v1", "fixture-key")
    c._client = OpenAI(base_url=c.base_url, api_key="fixture-key", max_retries=0,
                       http_client=httpx.Client(transport=httpx.MockTransport(handle)))
    restarted = []
    c._fulloch_restart_local_server = restarted.append
    schema = {"type": "object", "required": ["answers"]}
    diagnostics = {}
    try:
        assert c.generate(user_prompt="fixture", response_schema=schema,
                          output_policy="research", thinking_mode=False, read_timeout=17,
                          generation_timeout=19, recover_on_failure=False,
                          diagnostics=diagnostics) == expected
        assert len(requests) == 1
        body = json.loads(requests[0].content)
        assert body["response_format"]["json_schema"]["schema"] == schema
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert requests[0].extensions["timeout"]["read"] == 17
        assert diagnostics["finish_reason"] == finish
        assert diagnostics["completion_tokens"] == 12
        assert restarted == []
    finally:
        c._client.close()


@pytest.mark.parametrize("cancelled", [False, True])
def test_research_sdk_timeout_and_cancellation_never_restart_or_repair(cancelled):
    from openai import OpenAI

    calls = []

    def handle(request):
        calls.append(request)
        if not cancelled:
            raise httpx.ReadTimeout("controlled fixture timeout", request=request)
        chunk = {"id": "fixture", "object": "chat.completion.chunk", "created": 0,
                 "model": "fixture-model", "choices": [{"index": 0,
                 "delta": {"content": '{"answers":oops}'}, "finish_reason": "stop"}]}
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

    c = llm_openai.OpenAIClient("fixture-model", "http://fixture/v1", "fixture-key")
    c._client = OpenAI(base_url=c.base_url, api_key="fixture-key", max_retries=0,
                       http_client=httpx.Client(transport=httpx.MockTransport(handle)))
    restarted = []
    c._fulloch_restart_local_server = restarted.append
    c._fulloch_local_process = types.SimpleNamespace(poll=lambda: None)
    diagnostics = {}
    try:
        kwargs = {"user_prompt": "fixture", "response_schema": {"type": "object"},
                  "output_policy": "research", "cancel_check": lambda: cancelled,
                  "recover_on_failure": False, "diagnostics": diagnostics}
        if cancelled:
            assert c.generate(**kwargs) == ""
        else:
            with pytest.raises(RemoteUnreachable):
                c.generate(**kwargs)
        assert len(calls) == 1
        assert diagnostics["termination"] == ("cancelled" if cancelled else "timed_out")
        assert restarted == []
    finally:
        c._client.close()


@pytest.mark.parametrize("dead,recover,expected_restart", [(False, True, False), (True, False, False), (True, True, True)])
def test_sdk_original_repair_timeout_chain_retains_separate_usage_and_recovery(dead, recover, expected_restart):
    from openai import OpenAI

    calls = []

    def handle(request):
        calls.append(request)
        if len(calls) == 2:
            raise httpx.ReadTimeout("controlled repair timeout", request=request)
        chunk = {"id": "fixture", "object": "chat.completion.chunk", "created": 0,
                 "model": "reported-fixture", "system_fingerprint": "fixture-build",
                 "choices": [{"index": 0, "delta": {"content": '{"reply":oops}'}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 32, "completion_tokens": 12, "total_tokens": 44}}
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

    c = llm_openai.OpenAIClient("requested-fixture", "http://fixture/v1", "fixture-key")
    c._client = OpenAI(base_url=c.base_url, api_key="fixture-key", max_retries=0,
                       http_client=httpx.Client(transport=httpx.MockTransport(handle)))
    c.context_tokens = 2048
    c._fulloch_local_process = types.SimpleNamespace(poll=lambda: -9 if dead else None, _fulloch_build="fixture-binary")
    restarted = []
    c._fulloch_restart_local_server = restarted.append
    diagnostics = {}
    stats = TurnStats()
    try:
        with pytest.raises(RemoteUnreachable):
            c.generate(user_prompt="private request omitted from diagnostics", grammar=llm_openai.AGENT_JSON_SENTINEL,
                       recover_on_failure=recover, diagnostics=diagnostics, stats=stats)
        original, repair = diagnostics["transport_requests"]
        assert original["completion_tokens"] == 12 and original["finish_reason"] == "stop"
        assert repair["kind"] == "client_format_repair" and repair["termination"] == "timed_out"
        assert repair["error_category"] == "APITimeoutError"
        assert isinstance(original["elapsed_ms"], int) and isinstance(repair["elapsed_ms"], int)
        assert diagnostics["reported_model"] == "reported-fixture"
        assert diagnostics["server_build"] == "fixture-build"
        assert diagnostics["local_build"] == "fixture-binary" and diagnostics["context_tokens"] == 2048
        assert bool(restarted) is expected_restart
        assert bool(repair.get("restarted")) is expected_restart
        assert stats.llm_calls == 2 and stats.llm_output_tokens == 12 and stats.llm_prompt_tokens == 32
        assert "private request" not in str(diagnostics) and "fixture-key" not in str(diagnostics)
    finally:
        c._client.close()


def test_failure_emission_capture_is_explicit_bounded_and_never_contains_request_text(caplog):
    emission = '{"fixture_failure":' + "x" * 9000
    c, _ = _make_client(lambda _kwargs: iter([_chunk(emission)]))
    captures = []
    diagnostics = {}
    kwargs = {"user_prompt": "private household request", "output_policy": "research",
              "response_schema": {"type": "object"}, "diagnostics": diagnostics}
    assert c.generate(**kwargs) == emission
    assert "fixture_failure" not in str(diagnostics)
    assert c.generate(**kwargs, failure_capture=captures.append) == emission
    assert len(captures) == 1 and len(captures[0]["emission"]) == 8192
    assert captures[0]["capture_clipped"] is True
    assert "private household" not in str(captures) and "fixture_failure" not in caplog.text
    # Capture failures must neither crash the job nor disclose the sink exception.
    def broken_sink(_capture):
        raise RuntimeError("private sink detail")

    assert c.generate(**kwargs, failure_capture=broken_sink) == emission
    assert "private sink detail" not in caplog.text


def test_json_mode_falls_back_to_response_format_without_grammar_file(monkeypatch):
    monkeypatch.setattr(llm_openai, "_load_gbnf", lambda: None)
    c, comp = _make_client(lambda k: iter([_chunk('{"reply":"hi"}')]))
    c.generate(user_prompt="hi", grammar=llm_openai.AGENT_JSON_SENTINEL)
    assert comp.last_kwargs["response_format"] == {"type": "json_object"}
    assert "grammar" not in comp.last_kwargs["extra_body"]


def test_free_text_has_no_response_format():
    c, comp = _make_client(lambda k: iter([_chunk("plain text")]))
    c.generate(user_prompt="hi")  # grammar None
    assert "response_format" not in comp.last_kwargs


def test_cancel_check_aborts_before_content():
    c, _ = _make_client(lambda k: iter([_chunk("a"), _chunk("b")]))
    assert c.generate(user_prompt="hi", cancel_check=lambda: True) == ""


def test_cancelled_stream_is_closed_immediately():
    class Stream:
        closed = False

        def __iter__(self):
            return iter([_chunk("a")])

        def close(self):
            self.closed = True

    stream = Stream()
    c, _ = _make_client(lambda _kwargs: stream)

    assert c.generate(user_prompt="hi", cancel_check=lambda: True) == ""
    assert stream.closed is True


def test_local_generation_deadline_does_not_restart_a_healthy_server():
    c, _ = _make_client(lambda k: iter([_chunk("too late")]))
    c._generation_timeout = 0
    restarted = []
    c._fulloch_restart_local_server = restarted.append

    with pytest.raises(RemoteUnreachable, match="deadline"):
        c.generate(user_prompt="hi")

    assert restarted == []


def test_local_generation_deadline_restarts_a_dead_child():
    c, _ = _make_client(lambda _kwargs: iter([_chunk("too late")]))
    c._generation_timeout = 0
    restarted = []
    c._fulloch_restart_local_server = restarted.append
    c._fulloch_local_process = types.SimpleNamespace(poll=lambda: -9)

    with pytest.raises(RemoteUnreachable, match="timed out and was restarted"):
        c.generate(user_prompt="hi")

    assert len(restarted) == 1


def test_generation_deadline_can_preserve_a_shared_local_server():
    c, _ = _make_client(lambda k: iter([_chunk("too late")]))
    c._generation_timeout = 0
    restarted = []
    c._fulloch_restart_local_server = restarted.append

    with pytest.raises(RemoteUnreachable, match="generation exceeded"):
        c.generate(user_prompt="hi", recover_on_failure=False)

    assert restarted == []


def test_local_stream_failure_restarts_the_server():
    def broken_stream(_):
        def stream():
            raise RuntimeError("CUDA worker stopped")
            yield  # pragma: no cover - make this a generator

        return stream()

    c, _ = _make_client(broken_stream)
    restarted = []
    c._fulloch_restart_local_server = restarted.append

    with pytest.raises(RemoteUnreachable, match="failed and was restarted"):
        c.generate(user_prompt="hi")

    assert restarted == ["RuntimeError: CUDA worker stopped"]


def test_max_tokens_clamped_to_reply_ceiling():
    # The N_CONTEXT-sized default must not reach the remote model: no grammar
    # bounds it there, so it would let one answer run thousands of tokens.
    c, comp = _make_client(lambda k: iter([_chunk("x")]))
    c.generate(user_prompt="hi", max_new_tokens=10240)
    assert comp.last_kwargs["max_tokens"] == llm_openai.REMOTE_REPLY_MAX_TOKENS


def test_max_tokens_thinking_uses_roomier_ceiling():
    c, comp = _make_client(lambda k: iter([_chunk("x")]))
    c.generate(user_prompt="ponder", thinking_mode=True, max_new_tokens=10240)
    assert comp.last_kwargs["max_tokens"] == llm_openai.REMOTE_THINK_MAX_TOKENS


def test_capable_tier_uses_its_own_ceilings():
    # A declared capable tier (the cascade mirrors `_fulloch_capability` from
    # config) gets roomier caps than the compact 9B-sized defaults — never
    # inferred from the model name.
    c, comp = _make_client(lambda k: iter([_chunk("x")]))
    c._fulloch_capability = "capable"
    c.generate(user_prompt="hi", max_new_tokens=10240)
    assert comp.last_kwargs["max_tokens"] == llm_openai.REMOTE_REPLY_MAX_TOKENS_CAPABLE
    c.generate(user_prompt="ponder", thinking_mode=True, max_new_tokens=32768)
    assert comp.last_kwargs["max_tokens"] == llm_openai.REMOTE_THINK_MAX_TOKENS_CAPABLE
    # Smaller caller requests are still honoured.
    c.generate(user_prompt="hi", max_new_tokens=256)
    assert comp.last_kwargs["max_tokens"] == 256


def test_compact_capability_label_keeps_the_defaults():
    c, comp = _make_client(lambda k: iter([_chunk("x")]))
    c._fulloch_capability = "compact"
    c.generate(user_prompt="hi", max_new_tokens=10240)
    assert comp.last_kwargs["max_tokens"] == llm_openai.REMOTE_REPLY_MAX_TOKENS


def test_smaller_caller_request_is_honoured():
    # The 256-token web summariser must stay 256, not be bumped to the ceiling.
    c, comp = _make_client(lambda k: iter([_chunk("x")]))
    c.generate(user_prompt="hi", max_new_tokens=256)
    assert comp.last_kwargs["max_tokens"] == 256


def test_research_output_is_independent_of_reasoning_mode():
    c, comp = _make_client(lambda k: iter([_chunk("visible")]))
    diagnostics = {}
    assert c.generate(user_prompt="write", max_new_tokens=4096, thinking_mode=False,
                      output_policy="research", diagnostics=diagnostics) == "visible"
    assert comp.last_kwargs["max_tokens"] == diagnostics["effective_output_tokens"] == 4096
    assert diagnostics["termination"] == "completed"


def test_reasoning_only_truncation_records_counts_not_hidden_text():
    usage = types.SimpleNamespace(completion_tokens=2048, prompt_tokens=20,
                                  completion_tokens_details=types.SimpleNamespace(reasoning_tokens=2048))
    chunk = types.SimpleNamespace(choices=[types.SimpleNamespace(
        finish_reason="length", delta=types.SimpleNamespace(content=None, reasoning_content="secret"))], usage=usage)
    c, _ = _make_client(lambda k: iter([chunk]))
    diagnostics = {}
    assert c.generate(user_prompt="write", thinking_mode=True, diagnostics=diagnostics) == ""
    assert diagnostics["termination"] == "truncated"
    assert diagnostics["reasoning_tokens"] == 2048
    assert "secret" not in str(diagnostics)


def test_failed_generation_still_returns_diagnostics():
    c, _ = _make_client(lambda k: (_ for _ in ()).throw(RuntimeError("broken")))
    diagnostics = {}
    with pytest.raises(RemoteUnreachable):
        c.generate(diagnostics=diagnostics)
    assert diagnostics["termination"] == "failed"
    assert diagnostics["error_category"] == "RuntimeError"


def test_thinking_controlled_via_chat_template_kwarg():
    # Thinking is toggled via the chat template's enable_thinking kwarg (clean,
    # no prompt pollution), NOT a /think or /no_think string in the messages —
    # the text switch collided with server-side reasoning control and broke JSON.
    c, comp = _make_client(lambda k: iter([_chunk("x")]))
    c.generate(user_prompt="ponder", system_prompt="sys", thinking_mode=True)
    assert comp.last_kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
    for m in comp.last_kwargs["messages"]:
        assert "/think" not in m["content"] and "/no_think" not in m["content"]


def test_non_thinking_disables_via_chat_template_kwarg():
    c, comp = _make_client(lambda k: iter([_chunk("x")]))
    c.generate(user_prompt="hi", system_prompt="sys", thinking_mode=False)
    assert comp.last_kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    # System prompt is untouched (no directive appended).
    assert comp.last_kwargs["messages"][0]["content"] == "sys"


def test_connect_failure_raises_remote_unreachable():
    from openai import APIConnectionError

    def boom(k):
        raise APIConnectionError(request=httpx.Request("POST", "http://x/v1"))

    c, _ = _make_client(boom)
    with pytest.raises(RemoteUnreachable):
        c.generate(user_prompt="hi")


def test_midstream_failure_with_no_text_raises_remote_unreachable():
    # A failure *during* streaming that isn't connect/timeout/bad-request (the
    # server dropping the connection after the 200, a decode error, etc.) must
    # degrade like an unreachable endpoint rather than crash the turn.
    def gen(k):
        def it():
            raise httpx.RemoteProtocolError("peer closed connection")
            yield  # pragma: no cover — make it a generator

        return it()

    c, _ = _make_client(gen)
    with pytest.raises(RemoteUnreachable):
        c.generate(user_prompt="hi")


def test_500_context_error_raises_context_exhausted():
    """llama.cpp reports a decode context overflow as an HTTP 500."""
    c, _ = _make_client(lambda k: (_ for _ in ()).throw(Exception("Context size has been exceeded")))
    with pytest.raises(ContextExhaustedError):
        c.generate(user_prompt="hi")


def test_midstream_failure_after_partial_returns_partial():
    # If we already streamed some content, keep it instead of discarding the turn.
    def gen(k):
        def it():
            yield _chunk("Partial ")
            yield _chunk("answer")
            raise httpx.RemoteProtocolError("peer closed connection")

        return it()

    c, _ = _make_client(gen)
    assert c.generate(user_prompt="hi") == "Partial answer"


def test_prose_in_json_mode_skips_repair_roundtrip():
    # Plain prose (no '{') isn't an attempt at JSON — the repair would just
    # return prose again, so it must be skipped (only the one streaming call).
    calls = []

    def behavior(kwargs):
        calls.append(kwargs)
        return iter([_chunk("I couldn't find that.")])

    c, _ = _make_client(behavior)
    out = c.generate(user_prompt="hi", grammar=llm_openai.AGENT_JSON_SENTINEL)
    assert out == "I couldn't find that."
    assert len(calls) == 1  # no wasted repair round-trip for prose


def test_malformed_json_still_attempts_repair():
    # Genuinely malformed JSON (has a '{' but isn't fixable by appending
    # closing brackets) is worth one repair round-trip. A truncated-but-
    # closable response is handled by the local fast-path and skips repair.
    calls = []

    def behavior(kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return iter([_chunk('{"reply": hi}')])  # unquoted value -> not closeable
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='{"reply":"hi"}'))]
        )

    c, _ = _make_client(behavior)
    out = c.generate(user_prompt="hi", grammar=llm_openai.AGENT_JSON_SENTINEL)
    assert len(calls) == 2  # repair was attempted
    assert out == '{"reply":"hi"}'


def test_local_json_repair_5xx_records_and_restarts():
    class _ServerError(RuntimeError):
        status_code = 500

    calls = []

    def behavior(_):
        if not calls:
            calls.append("stream")
            return iter([_chunk('{"reply": hi}')])
        raise _ServerError("decode worker stopped")

    c, _ = _make_client(behavior)
    restarted = []
    c._fulloch_restart_local_server = restarted.append

    with pytest.raises(RemoteUnreachable, match="during JSON repair"):
        c.generate(user_prompt="hi", grammar=llm_openai.AGENT_JSON_SENTINEL)

    assert restarted == ["JSON repair _ServerError: decode worker stopped"]


def test_llama_loading_503_does_not_trigger_another_restart():
    class _Loading(RuntimeError):
        status_code = 503

    def behavior(_):
        def stream():
            raise _Loading("Loading model")
            yield
        return stream()

    c, _ = _make_client(behavior)
    restarted = []
    c._fulloch_restart_local_server = restarted.append

    with pytest.raises(RemoteUnreachable, match="still loading"):
        c.generate(user_prompt="hi")

    assert restarted == []


def test_is_context_error_mapping():
    assert llm_openai._is_context_error(Exception("maximum context length exceeded"))
    assert llm_openai._is_context_error(Exception("This model's context window is 4096"))
    assert llm_openai._is_context_error(Exception("decode() failed: Context size has been exceeded."))
    assert not llm_openai._is_context_error(Exception("rate limit reached"))


def test_generate_slm_dispatches_to_remote():
    class Remote:
        _fulloch_remote = True

        def generate(self, **kw):
            return "REMOTE:" + kw["user_prompt"]

    assert generate_slm(Remote(), user_prompt="x", grammar=object()) == "REMOTE:x"


def test_load_openai_defaults_model_when_unset():
    # model is optional — blank falls back to DEFAULT_MODEL (single-model
    # servers ignore the field; only multi-model endpoints need a real name).
    grammar, client = llm_openai.load_openai(model=None, base_url="http://x/v1")
    assert grammar is llm_openai.AGENT_JSON_SENTINEL
    assert client.model == llm_openai.DEFAULT_MODEL


def test_load_openai_returns_sentinel_and_client():
    grammar, client = llm_openai.load_openai(model="m", base_url="http://x/v1")
    assert grammar is llm_openai.AGENT_JSON_SENTINEL
    assert client._fulloch_remote is True


def test_health_and_failover_use_bounded_requests_and_cached_selection():
    from openai import OpenAI

    from core.model_cascade import ModelCascade, Tier

    calls = []

    def handle(request):
        calls.append((request.url.host, request.url.path, request.extensions["timeout"]["read"]))
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "chat"}]})
        body = json.loads(request.content)
        if body.get("max_tokens") == 1:
            return httpx.Response(200, json={"choices": []})
        if request.url.host == "primary":
            raise httpx.ReadTimeout("timeout", request=request)
        chunk = {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

    with httpx.Client(transport=httpx.MockTransport(handle)) as transport:
        tiers = []
        for host in ["primary", "backup"]:
            c = llm_openai.OpenAIClient("chat", f"http://{host}/v1", "key")
            c._client = OpenAI(base_url=c.base_url, api_key="key", max_retries=0, http_client=transport)
            tiers.append(Tier(host, "api", host, c))
        cascade = ModelCascade(tiers)
        for tier in tiers:
            cascade.probe(tier)
            cascade.probe(tier)
        assert [path for _, path, _ in calls] == ["/v1/chat/completions", "/v1/models"] * 2
        assert all(timeout <= 10 for _, _, timeout in calls)
        calls.clear()
        assert cascade.generate(lambda c: c.generate(user_prompt="hello")) == "ok"
        assert [host for host, _, _ in calls] == ["primary", "backup"]
        assert 0 < calls[0][2] <= 15 < calls[1][2] <= 30
        assert cascade.active is tiers[1].client


# --- test_connection --------------------------------------------------------


def test_connection_ok(monkeypatch):
    class _OK:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(create=lambda **k: object())
            )

    monkeypatch.setattr("openai.OpenAI", _OK)
    assert llm_openai.test_connection("http://x/v1", "m")["ok"] is True


def test_connection_failure(monkeypatch):
    class _Bad:
        def __init__(self, **kw):
            def _raise(**k):
                raise RuntimeError("refused")

            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=_raise))

    monkeypatch.setattr("openai.OpenAI", _Bad)
    out = llm_openai.test_connection("http://x/v1", "m")
    assert out["ok"] is False and "refused" in out["error"]


def test_connection_blank_key_falls_back_to_env(monkeypatch):
    # A blank api_key should pick up LLM_API_KEY (mirrors runtime), so the
    # wizard's Test connection works when the key lives only in the environment.
    monkeypatch.setenv("LLM_API_KEY", "envkey")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    seen = {}

    class _OK:
        def __init__(self, **kw):
            seen["api_key"] = kw.get("api_key")
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(create=lambda **k: object())
            )

    monkeypatch.setattr("openai.OpenAI", _OK)
    assert llm_openai.test_connection("http://x/v1", "m", api_key="")["ok"] is True
    assert seen["api_key"] == "envkey"


# --- set_model + list_models ------------------------------------------------


def test_set_model_swaps_model_used_per_request():
    c, comp = _make_client(lambda kw: iter([_chunk("x")]))
    c.set_model("new-model")
    assert c.model == "new-model"
    c.generate(user_prompt="hi")
    assert comp.last_kwargs["model"] == "new-model"


def test_list_models_returns_sorted_ids(monkeypatch):
    class _OK:
        def __init__(self, **kw):
            data = [types.SimpleNamespace(id="zeta"), types.SimpleNamespace(id="alpha")]
            self.models = types.SimpleNamespace(list=lambda: types.SimpleNamespace(data=data))

    monkeypatch.setattr("openai.OpenAI", _OK)
    out = llm_openai.list_models("http://x/v1")
    assert out["ok"] is True and out["models"] == ["alpha", "zeta"]


def test_list_models_failure_degrades(monkeypatch):
    class _Bad:
        def __init__(self, **kw):
            def _raise():
                raise RuntimeError("no endpoint")

            self.models = types.SimpleNamespace(list=_raise)

    monkeypatch.setattr("openai.OpenAI", _Bad)
    out = llm_openai.list_models("http://x/v1")
    assert out["ok"] is False and out["models"] == [] and "no endpoint" in out["error"]


# --- degrade path (agent loop) ---------------------------------------------


def test_agent_loop_degrades_to_regex_on_remote_unreachable():
    import core.agent_loop as al

    calls = {"no_ai_fallback": 0, "llm_error_fallback": 0, "remote_status": []}
    host = types.SimpleNamespace(
        llm_enabled=True,
        _history=[],
        _history_for=lambda session: [],
        _turn_local=types.SimpleNamespace(sink=None, tts_active_event=None),
        grammar=object(),
        wakeword_name="Fulloch",
        tts_session=None,
        replan_stall_cache=[],  # empty -> progress watchdog is a no-op
        play_chunks=lambda *a, **k: None,
        _compact_completed_turns=lambda: None,
        _trim_history=lambda: None,
        _emit_agent_event=lambda *a, **k: None,
        _note_llm_remote_status=lambda ok, error="": calls["remote_status"].append(ok),
    )

    def _raise(**k):
        raise RemoteUnreachable("down")

    host._generate_with_context_recovery = _raise

    def _no_ai_fallback(session, source, satellite_id=None):
        calls["no_ai_fallback"] += 1
        return "BASIC COMMANDS ONLY"

    def _llm_error_fallback(session, source, satellite_id=None):
        calls["llm_error_fallback"] += 1
        return "LLM SERVER UNREACHABLE"

    host._speak_no_ai_fallback = _no_ai_fallback
    host._speak_llm_error_fallback = _llm_error_fallback

    loop = al.AgentLoop(host, session=None, source="text")
    # A prompt the regex fast-path won't catch -> first agent call hits the SLM.
    out = loop.run("tell me a story about the sea")
    # RemoteUnreachable with no regex match -> LLM error fallback, not generic no-AI.
    assert out == "LLM SERVER UNREACHABLE"
    assert calls["llm_error_fallback"] == 1
    assert calls["no_ai_fallback"] == 0
    # The unreachable endpoint was recorded as down (drives the dashboard banner).
    assert calls["remote_status"] == [False]


def test_remote_outage_voice_turns_always_get_a_spoken_reply():
    import threading

    from core.assistant import Assistant

    assistant = Assistant.__new__(Assistant)
    assistant.llm_backend = "openai"
    assistant._llm_remote_ok = None
    assistant._llm_remote_error = ""
    assistant._llm_remote_retry_at = 0.0
    assistant._llm_remote_lock = threading.Lock()
    assistant._speak_llm_error_fallback = lambda *args, **kwargs: "REMOTE UNAVAILABLE"

    assistant._note_llm_remote_status(False, "connection refused")
    assert assistant._remote_llm_retry_blocked() is True
    # Every voice turn during an outage is answered — an unreachable model
    # must never look like silence (the old once-per-episode notice left all
    # later voice turns mute, which read as a broken assistant).
    assert assistant._remote_llm_unavailable_fallback(None, "voice") == "REMOTE UNAVAILABLE"
    assert assistant._remote_llm_unavailable_fallback(None, "voice") == "REMOTE UNAVAILABLE"
    # Text remains visible as well.
    assert assistant._remote_llm_unavailable_fallback(None, "text") == "REMOTE UNAVAILABLE"

    assistant._note_llm_remote_status(True)
    assert assistant._remote_llm_retry_blocked() is False
    assistant._note_llm_remote_status(False, "connection refused")
    assert assistant._remote_llm_unavailable_fallback(None, "voice") == "REMOTE UNAVAILABLE"


# --- token counting and server GPU metrics -----------------------------------


def _client_with_probe(behavior):
    """A client whose chat completions answer the max_tokens=1 count probe."""
    c = llm_openai.OpenAIClient(model="m", base_url="http://x/v1", api_key="k")
    comp = _FakeCompletions(behavior)
    inner = types.SimpleNamespace(chat=types.SimpleNamespace(completions=comp))
    inner.with_options = lambda **_kw: inner
    c._client = inner
    return c, comp


def test_count_message_tokens_uses_a_one_token_probe_and_reads_usage():
    calls = []

    def behavior(kwargs):
        calls.append(kwargs)
        return types.SimpleNamespace(
            usage=types.SimpleNamespace(prompt_tokens=42, completion_tokens=1))

    c, comp = _client_with_probe(behavior)
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    assert c.count_message_tokens(messages) == 42
    assert c.count_message_tokens(messages, thinking_mode=True) == 42
    # The probe must be a real completion so the server applies its chat
    # template, clamped to a single output token.
    for call in calls:
        assert call["max_tokens"] == 1
        assert call["temperature"] == 0.0
        assert call["messages"] == messages
    assert calls[0]["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert calls[1]["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}
    # An endpoint that does not report usage raises so the budget's conservative
    # estimator stays the fallback instead of a silent undercount.
    c, _ = _client_with_probe(lambda k: types.SimpleNamespace(usage=None))
    with pytest.raises(ValueError):
        c.count_message_tokens(messages)
    with pytest.raises(ValueError):
        c.count_message_tokens([])


def test_server_gpu_memory_metrics_relay_only_the_bounded_counters(monkeypatch):
    c, _ = _make_client(lambda k: None)
    # Without the bundled-server flag nothing is fetched at all.
    assert c.server_gpu_memory_metrics() == {}
    c._fulloch_local_server = True

    c._fulloch_local_process = types.SimpleNamespace(pid=123, poll=lambda: None)

    def run(command, **kwargs):
        assert command[0] == "nvidia-smi"
        assert kwargs["timeout"] == 1.0
        return types.SimpleNamespace(stdout="123, 100\n456, 9000\n123, 200\n")

    monkeypatch.setattr(llm_openai.subprocess, "run", run)
    assert c.server_gpu_memory_metrics() == {"gpu_allocated_bytes": 300 * 1024 * 1024}

    def unavailable(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(llm_openai.subprocess, "run", unavailable)
    assert c.server_gpu_memory_metrics() == {}


def test_tool_call_markup_converted_without_repair_roundtrip():
    # Qwen4-class drift: raw XML tool-call markup instead of JSON (observed
    # 2026-12-23 on the WhiteBox Qwen4 endpoint). The local converter
    # salvages it for free — one streaming call, no repair round-trip.
    calls = []
    leaked = chr(10).join([
        "<tool_call>",
        "<function=external_information>",
        "<parameter=query>",
        "watch Gosford Park streaming Australia 2026",
        "</parameter>",
        "</function>",
        "</tool_call>",
    ])

    def behavior(kwargs):
        calls.append(kwargs)
        return iter([_chunk(leaked)])

    c, _ = _make_client(behavior)
    out = c.generate(user_prompt="hi", grammar=llm_openai.AGENT_JSON_SENTINEL)
    assert json.loads(out) == {
        "actions": [
            {
                "intent": "external_information",
                "args": ["watch Gosford Park streaming Australia 2026"],
            }
        ]
    }
    assert len(calls) == 1  # converted locally, no repair call


def test_unconvertible_markup_attempts_repair():
    # Markup the converter can't salvage (truncated block) still earns the
    # repair round-trip — the model can see its own markup and re-issue JSON.
    calls = []

    def behavior(kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return iter([_chunk("<tool_call><function=foo")])
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='{"actions":[]}'))]
        )

    c, _ = _make_client(behavior)
    out = c.generate(user_prompt="hi", grammar=llm_openai.AGENT_JSON_SENTINEL)
    assert json.loads(out) == {"actions": []}
    assert len(calls) == 2  # one repair round-trip


# --- context-window auto-detection ------------------------------------------


def test_probe_context_tokens_reads_n_ctx_from_props(monkeypatch):
    client = llm_openai.OpenAIClient(model="m", base_url="http://server:8080/v1", api_key="secret")
    seen = {}

    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"default_generation_settings": {"n_ctx": 262144}}

    def fake_get(url, *, headers, timeout):
        seen["url"], seen["headers"] = url, headers
        return _Response()

    monkeypatch.setattr(llm_openai.httpx, "get", fake_get)
    assert client.probe_context_tokens() == 262144
    # The /v1 prefix is stripped for llama.cpp's root-level /props, and the
    # configured key authenticates the probe (a keyless 401 is a failed probe,
    # not a crash).
    assert seen["url"] == "http://server:8080/props"
    assert seen["headers"] == {"Authorization": "Bearer secret"}


def test_probe_context_tokens_is_best_effort(monkeypatch):
    # llama-server's placeholder key needs no auth header, and a missing or
    # unexpected /props shape must degrade to None, never raise.
    client = llm_openai.OpenAIClient(model="m", base_url="http://server:8080/v1", api_key="not-needed")
    seen = {}

    class _NoProps:
        def raise_for_status(self):
            return None

        def json(self):
            return {}

    def fake_get(url, *, headers, timeout):
        seen["headers"] = headers
        return _NoProps()

    monkeypatch.setattr(llm_openai.httpx, "get", fake_get)
    assert client.probe_context_tokens() is None
    assert seen["headers"] == {}

    def unreachable(*a, **k):
        raise OSError("connection refused")

    monkeypatch.setattr(llm_openai.httpx, "get", unreachable)
    assert client.probe_context_tokens() is None


# --- tier wiring: pinned > detected > conservative fallback ------------------


def _import_assistant_module():
    """Import core.assistant with audio/asr/tts stubbed (as test_history_compaction does)."""
    fake = {
        "core.audio": ["AudioCapture", "SAMPLE_RATE"],
        "core.asr": ["load_asr_pipeline"],
        "core.tts": [
            "set_voice", "warmup_model", "synthesize", "play_chunks", "speak_stream",
            "set_output_device", "set_tts_active_event", "model",
        ],
    }
    for name, attrs in fake.items():
        if name in sys.modules:
            continue
        mod = types.ModuleType(name)
        for attr in attrs:
            setattr(mod, attr, lambda *a, **k: None)
        sys.modules[name] = mod
    import core.assistant as assistant  # noqa: E402

    return assistant


class _FakeRemote:
    def __init__(self, probe):
        self.model = "balanced"
        self._read_timeout = llm_openai.DEFAULT_READ_TIMEOUT
        self._generation_timeout = llm_openai.DEFAULT_GENERATION_TIMEOUT
        self.context_tokens = 0
        self._probe = probe

    def probe_context_tokens(self):
        return self._probe()


def _load_remote_tier(monkeypatch, remote):
    a = _import_assistant_module()
    inst = a.Assistant.__new__(a.Assistant)
    inst._set_loading_detail = lambda *args, **kwargs: None
    inst._loading_display_name = lambda cfg: cfg.get("name") or "tier"
    inst._llm_stat_label = lambda cfg: "tier"
    inst.slm_model = None
    inst.grammar = None
    inst.thinking_server_slots = 0
    inst.persistent_logging_enabled = False
    monkeypatch.setattr(llm_openai, "load_openai", lambda **kwargs: (None, remote))
    cfg = {
        "backend": "openai", "id": "whitebox", "model": "balanced", "spec": "remote",
        "opts": {"base_url": "http://server:8080/v1"}, "n_context": None,
    }
    inst._load_language_models({"priority": [cfg]})
    return inst.model_cascade.tiers[0].client


def test_remote_tier_pinned_n_context_never_probes(monkeypatch):
    probes = []
    remote = _FakeRemote(probe=lambda: probes.append(1) or 999999)
    a = _import_assistant_module()
    inst = a.Assistant.__new__(a.Assistant)
    inst._set_loading_detail = lambda *args, **kwargs: None
    inst._loading_display_name = lambda cfg: cfg.get("name") or "tier"
    inst._llm_stat_label = lambda cfg: "tier"
    inst.slm_model = None
    inst.grammar = None
    inst.thinking_server_slots = 0
    inst.persistent_logging_enabled = False
    monkeypatch.setattr(llm_openai, "load_openai", lambda **kwargs: (None, remote))
    cfg = {
        "backend": "openai", "id": "whitebox", "model": "balanced", "spec": "remote",
        "opts": {"base_url": "http://server:8080/v1"}, "n_context": 65536,
    }
    inst._load_language_models({"priority": [cfg]})
    client = inst.model_cascade.tiers[0].client
    # A pin above the auto-detect ceiling survives untouched: the cap only
    # guards what the probe decides on its own.
    assert client.context_tokens == 65536
    assert probes == []


def test_remote_tier_auto_detects_unpinned_context_window(monkeypatch):
    # The docker-vm WhiteBox tier: /props reports 262144, but a 256K-token
    # history budget is never what a default install wants, so the detected
    # window is capped. The old flat 12288 fallback under-served even the cap.
    a = _import_assistant_module()
    remote = _FakeRemote(probe=lambda: 262144)
    client = _load_remote_tier(monkeypatch, remote)
    assert client.context_tokens == a.MAX_AUTO_DETECTED_CONTEXT_TOKENS == 32768


def test_remote_tier_autodetect_passes_normal_windows_through(monkeypatch):
    remote = _FakeRemote(probe=lambda: 16384)
    client = _load_remote_tier(monkeypatch, remote)
    assert client.context_tokens == 16384


def test_remote_tier_falls_back_when_probe_fails(monkeypatch):
    remote = _FakeRemote(probe=lambda: None)
    client = _load_remote_tier(monkeypatch, remote)
    assert client.context_tokens == 12288


def test_remote_tier_falls_back_without_probe_support(monkeypatch):
    # A third-party client without the probe method keeps the conservative default.
    remote = types.SimpleNamespace(model="balanced", context_tokens=0)
    client = _load_remote_tier(monkeypatch, remote)
    assert client.context_tokens == 12288
