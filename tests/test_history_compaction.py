"""History compaction.

Bare planning emissions (`{"actions": ...}` scaffolding) are in-turn-only:
the agent needs to see them only while composing that turn's reply, which is
itself recorded as a `{"reply": ...}` entry, so `_compact_completed_turns`
(run at the start of each turn) drops them entirely.

Tool results are different: they're truncated to a short trace rather than
dropped outright. Dropping them entirely used to leave history with nothing
but `{"reply": ...}` entries — indistinguishable from a fact the model merely
asserted out loud — so a relative follow-up ("brighten them now") had no
signal that a tool genuinely ran last turn versus the model just having said
a number. Truncating (instead of keeping the raw payload, which can be
multi-KB for a note read or search result) keeps that signal without
re-bloating history.
"""

import json
import sys
import types
from types import SimpleNamespace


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


def _compact(history):
    a = _import_assistant_module()
    fake = SimpleNamespace(_history=list(history))
    a.Assistant._compact_completed_turns(fake)
    return fake._history, a


def test_conversation_pairs_survive_and_short_tool_trace_kept():
    history = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": '{"actions": [{"intent": "x", "args": []}]}'},
        {"role": "tool", "name": "x", "content": "short result"},
        {"role": "assistant", "content": '{"reply": "did it"}'},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": '{"reply": "answer two"}'},
    ]
    out, _ = _compact(history)
    assert out == [
        {"role": "user", "content": "u1"},
        {"role": "tool", "name": "x", "content": "short result"},
        {"role": "assistant", "content": '{"reply": "did it"}'},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": '{"reply": "answer two"}'},
    ]


def test_long_tool_message_is_truncated_not_dropped():
    history = [
        {"role": "user", "content": "u"},
        {"role": "tool", "name": "read_note", "content": "note body " * 500},
        {"role": "assistant", "content": '{"reply": "summary"}'},
    ]
    out, a = _compact(history)
    tool_msgs = [m for m in out if m["role"] == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["name"] == "read_note"
    assert len(tool_msgs[0]["content"]) <= a.COMPACTED_TOOL_TRACE_MAX_CHARS + 1  # +1 for the ellipsis char
    assert tool_msgs[0]["content"].endswith("…")
    assert {"role": "user", "content": "u"} in out


def test_keeps_unparseable_assistant_content():
    # A plain-text assistant entry (not JSON) is conservatively kept.
    history = [
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "plain reply not json"},
    ]
    out, _ = _compact(history)
    assert out == history


def test_noop_when_already_clean():
    history = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": '{"reply": "r1"}'},
    ]
    out, _ = _compact(history)
    assert out == history


def test_proactive_fit_compacts_tool_payloads_before_shedding_turns():
    a = _import_assistant_module()
    history = [
        {"role": "user", "content": "remember decision"},
        {"role": "tool", "name": "search", "content": "evidence " * 2000},
        {"role": "assistant", "content": '{"reply":"decision: choose option A"}'},
        {"role": "user", "content": "current question"},
    ]

    size = a.turn_history.fit_prompt_history(
        history, system_prompt="system", user_prompt=None, context_tokens=4096,
        output_reserve=512, margin=256,
    )

    assert size <= 4096 - 512 - 256
    assert history[0]["content"] == "remember decision"
    assert len(next(item["content"] for item in history if item["role"] == "tool")) <= 161
    assert history[-1]["content"] == "current question"


def test_fit_prompt_history_default_margin_matches_the_shared_budget():
    # Phase 7: the assistant no longer passes a margin; fit_prompt_history
    # derives the allowance from utils.prompts.context_budget instead.
    a = _import_assistant_module()
    from utils.prompts import context_budget

    history = [{"role": "user", "content": "current question"}]
    size = a.turn_history.fit_prompt_history(
        history, system_prompt="system", user_prompt=None,
        context_tokens=4096, output_reserve=512,
    )
    assert size <= context_budget(4096)


def test_oversized_fixed_context_fails_explicitly():
    a = _import_assistant_module()
    try:
        a.turn_history.fit_prompt_history(
            [], system_prompt="fixed" * 1000, user_prompt="question",
            context_tokens=1024, output_reserve=512, margin=256,
        )
    except a.turn_history.ContextExhaustedError as exc:
        assert "Fixed prompt requires" in str(exc)
    else:
        raise AssertionError("oversized fixed input should not trigger an unbounded retry")


def test_heuristic_overflow_does_not_reject_fresh_foreground_request_or_lose_outcome():
    a = _import_assistant_module()
    history = [
        {"role": "user", "content": "Research my Home Assistant history and Spotify activity."},
        {"role": "tool", "name": "plan_progress", "content": "Execution outcome: entity history fetched."},
        {"role": "user", "content": "Current constraints: use the latest week; compare with Spotify."},
    ]

    size = a.turn_history.fit_prompt_history(
        history, system_prompt="fixed request material " * 1200,
        user_prompt="Answer using the latest-week constraint and fetched outcome.",
        context_tokens=1024, output_reserve=256, margin=128,
        allow_estimated_overflow=True,
    )

    contents = [item["content"] for item in history]
    assert size > 1024 - 256 - 128
    assert "Current constraints: use the latest week; compare with Spotify." in contents
    assert "Execution outcome: entity history fetched." in contents


def test_pre_call_shedding_preserves_decisions_open_tasks_and_execution_outcomes():
    a = _import_assistant_module()
    # Three user turns: the two most recent are protected verbatim (see
    # _recent_turn_floor), so the sheddable prose has to live in an older turn.
    history = [
        {"role": "user", "content": "old request " * 100},
        {"role": "assistant", "content": "unrelated completed detail " * 100},
        {"role": "assistant", "content": "Decision: choose option A"},
        {"role": "tool", "name": "plan_progress", "content": "Open task: verify timing"},
        {"role": "tool", "name": "lookup", "content": "Execution outcome: source lookup completed"},
        {"role": "user", "content": "follow-up question"},
        {"role": "assistant", "content": '{"reply": "answered the follow-up"}'},
        {"role": "user", "content": "current question"},
    ]

    a.turn_history.fit_prompt_history(
        history, system_prompt="system", user_prompt=None, context_tokens=1024,
        output_reserve=256, margin=128,
    )

    contents = [message["content"] for message in history]
    assert "Decision: choose option A" in contents
    assert "Open task: verify timing" in contents
    assert "Execution outcome: source lookup completed" in contents
    assert "current question" in contents
    assert "unrelated completed detail " * 100 not in contents
    assert "old request " * 100 not in contents


def test_fit_prompt_history_keeps_the_two_most_recent_user_turns():
    # docker-vm context-loss incident: shedding removed the previous Q&A
    # while a protected tool scaffold survived, so the model answered "no
    # topic" to the prompt it was actually given. The two most recent user
    # turns are the conversation being answered and must never be shed.
    history = [
        {"role": "user", "content": "very old request " * 200},
        {"role": "assistant", "content": "very old answer " * 200},
        {"role": "user", "content": "previous question"},
        {"role": "assistant", "content": '{"reply": "previous answer"}'},
        {"role": "user", "content": "current question"},
    ]

    _fit(history)

    contents = [message["content"] for message in history]
    assert "very old request " * 200 not in contents
    assert "very old answer " * 200 not in contents
    assert "previous question" in contents
    assert '{"reply": "previous answer"}' in contents
    assert "current question" in contents


# ---------------------------------------------------------------------------
# Item 7: summarising compression — trimming no longer silently drops prose


def _oversized_history():
    """Old prose turns, a compacted tool trace, a protected decision, a question.

    The middle turn keeps the old prose below the two-most-recent-turns
    floor, so shedding and compression still have a sheddable block.
    """
    return [
        {"role": "user", "content": "old request " * 200},
        {"role": "assistant", "content": "old answer " * 200},
        {"role": "tool", "name": "lookup", "content": "evidence " * 2000},
        {"role": "assistant", "content": "Decision: choose option A"},
        {"role": "user", "content": "middle question"},
        {"role": "assistant", "content": '{"reply": "middle answer"}'},
        {"role": "user", "content": "current question"},
    ]


def _fit(history, **kwargs):
    a = _import_assistant_module()
    kwargs.setdefault("system_prompt", "system")
    kwargs.setdefault("user_prompt", None)
    kwargs.setdefault("context_tokens", 1024)
    kwargs.setdefault("output_reserve", 256)
    kwargs.setdefault("margin", 128)
    return a.turn_history.fit_prompt_history(history, **kwargs)


def test_compress_replaces_the_shed_block_with_a_summary():
    history = _oversized_history()
    size = _fit(history, compress=lambda block: "COMPRESSED BLOCK")

    assert size <= 1024 - 256 - 128
    assert history[0] == {"role": "system", "content": "COMPRESSED BLOCK"}
    contents = [message["content"] for message in history]
    assert "old request " * 200 not in contents
    assert "old answer " * 200 not in contents
    # Tool traces stay compact and protected; decisions and the question survive.
    assert any(message.get("name") == "lookup" for message in history)
    assert "Decision: choose option A" in contents
    assert "current question" in contents


def test_compress_receives_only_the_sheddable_prose_block():
    history = _oversized_history()
    blocks = []

    def capture(block):
        blocks.append(block)
        return "COMPRESSED"

    _fit(history, compress=capture)

    assert len(blocks) == 1
    # Only pre-question, unprotected prose: no tool traces, no decisions,
    # nothing at or after the latest user message.
    assert {message.get("role") for message in blocks[0]} == {"user", "assistant"}
    assert all("Decision:" not in message["content"] for message in blocks[0])
    assert all("current question" not in message["content"] for message in blocks[0])


def test_compress_block_excludes_the_two_most_recent_user_turns():
    # The recent-turn floor guards compression too: only prose older than
    # the second-most-recent user turn may be replaced by a summary.
    history = [
        {"role": "user", "content": "old request " * 200},
        {"role": "assistant", "content": "old answer " * 200},
        {"role": "user", "content": "previous question"},
        {"role": "assistant", "content": '{"reply": "previous answer"}'},
        {"role": "user", "content": "current question"},
    ]
    blocks = []

    _fit(history, compress=lambda block: blocks.append(block) or "COMPRESSED")

    assert len(blocks) == 1
    assert [message["content"] for message in blocks[0]] == ["old request " * 200, "old answer " * 200]
    assert history[0] == {"role": "system", "content": "COMPRESSED"}
    contents = [message["content"] for message in history]
    assert "previous question" in contents
    assert "current question" in contents


def test_compress_none_falls_back_to_plain_shedding():
    history = _oversized_history()
    _fit(history, compress=lambda block: None)

    contents = [message["content"] for message in history]
    assert not any(message.get("role") == "system" for message in history)
    assert "old request " * 200 not in contents
    assert "current question" in contents


def test_compress_exception_falls_back_to_plain_shedding():
    history = _oversized_history()

    def boom(block):
        raise RuntimeError("summariser exploded")

    _fit(history, compress=boom)

    contents = [message["content"] for message in history]
    assert not any(message.get("role") == "system" for message in history)
    assert "old request " * 200 not in contents
    assert "current question" in contents


def test_compress_is_not_called_when_the_prompt_fits():
    history = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
        {"role": "user", "content": "current question"},
    ]
    calls = []

    def capture(block):
        calls.append(block)
        return "COMPRESSED"

    _fit(history, context_tokens=8192, compress=capture)

    assert calls == []
    assert [message["content"] for message in history] == ["hello", "hi there", "current question"]


def test_summary_message_is_never_shed_even_when_still_overfull():
    history = _oversized_history()
    huge = "X" * 4000

    size = _fit(history, compress=lambda block: huge, allow_estimated_overflow=True)

    assert size > 1024 - 256 - 128  # the summary itself overflows the allowance
    assert history[0] == {"role": "system", "content": huge}
    contents = [message["content"] for message in history]
    assert "old request " * 200 not in contents
    assert "current question" in contents


# ---------------------------------------------------------------------------
# The assistant-side compressor reuses the idle-summary machinery


def _assistant_stub(**overrides):
    base = {
        "history_compression_enabled": True,
        "idle_summaries_enabled": True,
        "active_model": SimpleNamespace(context_tokens=4096),
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_compress_history_block_disabled_never_calls_the_slm(monkeypatch):
    a = _import_assistant_module()
    calls = []
    monkeypatch.setattr(a, "generate_slm", lambda *args, **kwargs: calls.append(1) or "")

    fake = _assistant_stub(history_compression_enabled=False)
    assert a.Assistant._compress_history_block(fake, [{"role": "user", "content": "x"}]) is None
    assert calls == []


def test_compress_history_block_is_independent_of_idle_summaries(monkeypatch):
    """Compression defaults on; the idle-summary queue keeps its own flag."""
    a = _import_assistant_module()
    valid = {
        "scope": "Boiler repair research",
        "findings": ["The boiler is a Vaillant ecoTEC."],
        "open_tasks": [],
        "execution_outcomes": [],
        "source_references": [],
    }
    monkeypatch.setattr(a, "generate_slm", lambda *args, **kwargs: json.dumps(valid))
    fake = _assistant_stub(idle_summaries_enabled=False)
    result = a.Assistant._compress_history_block(fake, [{"role": "user", "content": "x"}])
    assert result.startswith("Conversation navigation summary: ")


def test_partial_fakes_never_compress(monkeypatch):
    """Without the attribute at all, compression stays off (safe default)."""
    a = _import_assistant_module()
    calls = []
    monkeypatch.setattr(a, "generate_slm", lambda *args, **kwargs: calls.append(1) or "")

    fake = SimpleNamespace(active_model=SimpleNamespace(context_tokens=4096))
    assert a.Assistant._compress_history_block(fake, []) is None
    assert calls == []


def test_compress_history_block_validates_the_summary_contract(monkeypatch):
    a = _import_assistant_module()
    valid = {
        "scope": "Boiler repair research",
        "findings": ["The boiler is a Vaillant ecoTEC."],
        "open_tasks": [],
        "execution_outcomes": [],
        "source_references": [],
    }
    monkeypatch.setattr(a, "generate_slm", lambda *args, **kwargs: json.dumps(valid))
    fake = _assistant_stub()
    result = a.Assistant._compress_history_block(fake, [{"role": "user", "content": "x"}])
    assert result.startswith("Conversation navigation summary: ")
    assert "Vaillant ecoTEC" in result


def test_compress_history_block_rejects_garbage_and_bad_schema(monkeypatch):
    a = _import_assistant_module()
    fake = _assistant_stub()
    monkeypatch.setattr(a, "generate_slm", lambda *args, **kwargs: "not json at all")
    assert a.Assistant._compress_history_block(fake, []) is None

    monkeypatch.setattr(a, "generate_slm", lambda *args, **kwargs: json.dumps({"scope": "x"}))
    assert a.Assistant._compress_history_block(fake, []) is None


def test_compress_history_block_needs_a_real_model(monkeypatch):
    a = _import_assistant_module()
    calls = []
    monkeypatch.setattr(a, "generate_slm", lambda *args, **kwargs: calls.append(1) or "")

    fake = _assistant_stub(active_model=SimpleNamespace(context_tokens=0))
    assert a.Assistant._compress_history_block(fake, []) is None
    assert calls == []
