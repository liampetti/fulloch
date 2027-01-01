"""Context-overflow handling.

When a turn's assembled prompt no longer fits the SLM context window, the
server returns a typed context error that the agent loop recovers from. These
tests pin the recovery behaviour:

   1. The agent loop catches `ContextExhaustedError` at both history-carrying
      SLM call sites. The
     recovery wrapper sheds the oldest history and retries (so a long
     conversation degrades gracefully); only when even the recent floor won't
     fit does it clear `_history` and return a spoken apology.
"""

import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core.slm import ContextExhaustedError


def _import_assistant_module():
    """Import core.assistant with audio/asr/tts stubbed (core.slm stays real)."""
    fake = {
        "core.audio": ["AudioCapture", "SAMPLE_RATE"],
        "core.asr": ["load_asr_pipeline"],
        "core.tts": [
            "set_voice",
            "warmup_model",
            "synthesize",
            "play_chunks",
            "speak_stream",
            "set_output_device",
            "set_tts_active_event",
            "model",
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


def test_context_exhausted_reply_clears_history():
    a = _import_assistant_module()
    fake = SimpleNamespace(
        _history=[
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "y"},
        ]
    )
    result = a.Assistant._context_exhausted_reply(fake)
    assert result == a.CONTEXT_EXHAUSTED_REPLY
    assert result == "I've lost some conversation context. Could you ask that again?"
    assert fake._history == []


def test_custom_llm_uses_its_filename_in_loading_status():
    a = _import_assistant_module()
    spec = SimpleNamespace(
        default_model="./data/models/qwen3.5-9b-mtp/Qwen3.5-9B-UD-Q4_K_XL.gguf",
        display_name="Qwen3.5 9B MTP (local)",
    )
    cfg = {
        "backend": "llama",
        "model": "./data/models/Qwen3.6-35B-A3B-UD-IQ4_NL.gguf",
        "spec": spec,
    }
    assert a.Assistant._loading_display_name(cfg) == "Custom local model (Qwen3.6-35B-A3B-UD-IQ4_NL.gguf)"


def test_foreground_agent_call_guards_context_exhaustion(monkeypatch):
    a = _import_assistant_module()
    import core.agent_loop as al

    monkeypatch.setattr(al, "catchAll", lambda prompt: None)
    host = SimpleNamespace(
        llm_enabled=True,
        grammar=None,
        wakeword_name="Fulloch",
        tts_session=None,
        replan_stall_cache=[],
        play_chunks=Mock(),
        _turn_local=SimpleNamespace(),
        _history=[{"role": "user", "content": "Earlier question"}],
        _trim_history=Mock(),
        _compact_completed_turns=Mock(),
        _generate_with_context_recovery=Mock(side_effect=al.ContextExhaustedError("too big")),
    )
    host._history_for = lambda satellite: host._history
    host._context_exhausted_reply = lambda: a.Assistant._context_exhausted_reply(host)

    assert al.AgentLoop(host, source="text").run("Explain clouds") == a.CONTEXT_EXHAUSTED_REPLY
    assert host._history == []
    host._generate_with_context_recovery.assert_called_once()


def test_shed_oldest_history_keeps_recent_and_turn_boundary():
    """Shedding drops the oldest entries, keeps the recent tail, and leaves the
    trimmed history starting on a `user` turn boundary."""
    a = _import_assistant_module()
    fake = SimpleNamespace(
        _history=[
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "tool", "content": "t1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
            {"role": "user", "content": "u4"},
        ]
    )
    assert a.Assistant._shed_oldest_history(fake) is True
    assert len(fake._history) < 8
    assert fake._history[0]["role"] == "user"  # no orphaned tool/assistant head


def test_shed_oldest_history_at_floor_returns_false():
    """At/below the recent floor there's nothing safe to shed → caller clears."""
    a = _import_assistant_module()
    fake = SimpleNamespace(_history=[{"role": "user", "content": "x"}] * 3)
    assert a.Assistant._shed_oldest_history(fake) is False
    assert len(fake._history) == 3  # untouched


def test_shed_oldest_history_preserves_current_request_with_many_tool_results():
    a = _import_assistant_module()
    request = {"role": "user", "content": "Compare the results"}
    tools = [{"role": "tool", "content": f"Result {i}"} for i in range(8)]
    fake = SimpleNamespace(_history=[request, *tools])

    assert a.Assistant._shed_oldest_history(fake) is True
    assert fake._history == [request, *tools[-4:]]


def test_recovery_sheds_then_retries_instead_of_clearing(monkeypatch):
    """On overflow the wrapper sheds oldest history and retries — and succeeds
    with the conversation tail intact, rather than wiping everything."""
    a = _import_assistant_module()
    fake = SimpleNamespace(
        slm_model=object(), _history=[{"role": "user", "content": f"m{i}"} for i in range(8)]
    )
    fake._shed_oldest_history = lambda: a.Assistant._shed_oldest_history(fake)

    calls = {"n": 0}
    request_history = fake._history
    observed_lengths = []

    def fake_gen(_model, **_kw):
        assert _kw["history"] is request_history
        observed_lengths.append(len(_kw["history"]))
        calls["n"] += 1
        if calls["n"] == 1:
            raise ContextExhaustedError("too big")
        return "ok"

    monkeypatch.setattr(a, "generate_slm", fake_gen)
    result = a.Assistant._generate_with_context_recovery(fake, history=fake._history)
    assert result == "ok"
    assert calls["n"] == 2  # failed once, retried once
    assert 0 < len(fake._history) < 8  # tail preserved, not cleared
    assert observed_lengths[0] == 8 and observed_lengths[1] < 8


def test_recovery_clears_history_and_retries_current_turn(monkeypatch):
    """If the recent floor overflows, discard it and retry the current turn."""
    a = _import_assistant_module()
    fake = SimpleNamespace(
        slm_model=object(),
        _history=[
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "y"},
        ],
    )
    fake._shed_oldest_history = lambda: a.Assistant._shed_oldest_history(fake)

    calls = {"n": 0}

    def overflow_then_succeed(_model, **_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ContextExhaustedError("nope")
        return "ok"

    monkeypatch.setattr(a, "generate_slm", overflow_then_succeed)
    assert a.Assistant._generate_with_context_recovery(fake, history=fake._history) == "ok"
    assert fake._history == [{"role": "user", "content": "x"}]
    assert calls["n"] == 2


def test_recovery_reraises_when_empty_context_overflows(monkeypatch):
    """Only a request too large for an empty context reaches the apology path."""
    a = _import_assistant_module()
    fake = SimpleNamespace(slm_model=object(), _history=[])
    fake._shed_oldest_history = lambda: a.Assistant._shed_oldest_history(fake)

    def always_overflow(_model, **_kw):
        raise ContextExhaustedError("nope")

    monkeypatch.setattr(a, "generate_slm", always_overflow)
    with pytest.raises(ContextExhaustedError):
        a.Assistant._generate_with_context_recovery(fake, history=fake._history)


def test_fresh_research_request_reaches_server_despite_high_fixed_prompt_estimate(monkeypatch):
    a = _import_assistant_module()
    question = "Research the latest local AI trends for running capable models at home"
    history = [{"role": "user", "content": question}]
    fake = SimpleNamespace(slm_model=SimpleNamespace(context_tokens=12288), _history=history)
    generate = Mock(return_value='{"actions":[{"intent":"deep_think","args":["local AI trends"]}]}')
    monkeypatch.setattr(a, "generate_slm", generate)

    response = a.Assistant._generate_with_context_recovery(
        fake, system_prompt="instruction " * 4000, history=history.copy(), user_prompt=None,
    )

    assert "deep_think" in response
    generate.assert_called_once()
    assert generate.call_args.kwargs["history"] == history
    assert fake._history == [{"role": "user", "content": question}]


def test_recovery_sheds_the_detached_history_actually_sent_to_model(monkeypatch):
    a = _import_assistant_module()
    conversation = [{"role": "user", "content": f"m{i}"} for i in range(8)]
    request_history = [item.copy() for item in conversation]
    fake = SimpleNamespace(slm_model=object(), _history=conversation)
    observed_lengths = []

    def generate(_model, **kwargs):
        observed_lengths.append(len(kwargs["history"]))
        if len(kwargs["history"]) == 8:
            raise ContextExhaustedError("too big")
        return "ok"

    monkeypatch.setattr(a, "generate_slm", generate)
    assert a.Assistant._generate_with_context_recovery(fake, history=request_history) == "ok"
    assert observed_lengths[0] == 8 and observed_lengths[1] < 8
    assert len(conversation) == 8  # canonical history is not the request copy
