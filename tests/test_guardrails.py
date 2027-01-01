"""Pre-dispatch gate, turn-lifecycle events, and faux-provider regressions.

The gate (``core/agent_gate.py``) is the single seam every model-authored
action batch passes through before dispatch; these tests lock in its typed
block reasons and the lifecycle event stream (turn_start → tool_dispatch →
tool_blocked → reply_finalized) using the shared faux model, so hammering
and fabrication pathologies are caught deterministically without network or
model downloads.
"""

import pytest

import core.agent_gate as ag
from core import agent_loop as al
from tests.helpers.faux_llm import FauxModel
from tests.test_assistant_web_search import turn as turn  # noqa: F401  (pytest fixture)


def _record_telemetry(monkeypatch):
    """Collect every lifecycle event emitted by the loop and the gate."""
    events = []

    def record(kind, **fields):
        events.append((kind, fields))

    monkeypatch.setattr(al, "telemetry_event", record)
    monkeypatch.setattr(ag, "telemetry_event", record)
    return events


def _kinds(events):
    return [kind for kind, _ in events]


def test_unchanged_search_plan_dispatches_once_then_gate_blocks(turn, monkeypatch):
    # The production cricket-hammering pathology: a weak model replans the
    # identical lookup over and over. A completed step is never redispatched
    # (stage dedupe), and the unchanged-emissions counter stops the identical
    # replans — the gate records the typed no-progress block exactly once.
    events = _record_telemetry(monkeypatch)
    repeated = '{"actions": [{"intent": "external_information", "args": ["Harbour green C meaning"]}]}'
    turn.host._generate_with_context_recovery.side_effect = [repeated] * 8

    # "save it" keeps the request on the replan path (a lone answered lookup
    # now delivers directly), so the repeated dispatch still reaches the gate.
    result = turn.loop.run("Search web and cross-check the Harbour green C meaning and save it")

    assert turn.search.call_count == 1  # the identical lookup never runs again
    kinds = _kinds(events)
    assert kinds.count("tool_dispatch") == 1
    assert "tool_blocked" in kinds
    assert kinds.index("tool_dispatch") < kinds.index("tool_blocked")
    blocked = [fields for kind, fields in events if kind == "tool_blocked"]
    assert all(fields["reason"] == ag.BLOCK_NO_PROGRESS for fields in blocked)
    assert "Grounded findings." in result
    assert "repeated without a new result" in result


def test_unregistered_tool_is_blocked_before_any_dispatch(turn, monkeypatch):
    # A hallucinated tool name must never partially execute: the gate blocks
    # the whole batch and the canned fallback is spoken instead of letting
    # the model fabricate an answer from priors.
    events = _record_telemetry(monkeypatch)
    turn.host._generate_with_context_recovery.return_value = (
        '{"actions": [{"intent": "launch_missiles", "args": []}]}'
    )

    result = turn.loop.run("Launch the missiles")

    # The canned fallback alone — the fabricated tool name is diagnostic
    # detail for the trace and telemetry below, never a suffix on the reply.
    assert result.startswith("Tool unavailable.")
    assert "Not completed" not in result
    turn.save.assert_not_called()
    kinds = _kinds(events)
    assert "tool_dispatch" not in kinds
    blocked = [fields for kind, fields in events if kind == "tool_blocked"]
    assert len(blocked) == 1
    assert blocked[0]["reason"] == ag.BLOCK_UNKNOWN_TOOL
    assert blocked[0]["intents"] == ["launch_missiles"]


def test_social_turn_action_is_withheld_and_reply_delivered(turn):
    # A social turn that carries an action plan is rejected outright; the
    # retry gets a reply-only correction and the answer is delivered.
    faux = FauxModel(
        {"actions": [{"intent": "append_to_today", "args": ["tree"]}]},
        {"reply": "Haha, good one."},
    )
    turn.host._generate_with_context_recovery = faux

    result = turn.loop.run("tell me a joke")

    assert result == "Haha, good one."
    turn.save.assert_not_called()
    assert len(faux.calls) == 2  # blocked plan, then the reply-only retry


def test_lifecycle_events_bracket_the_turn(turn, monkeypatch):
    events = _record_telemetry(monkeypatch)
    # A note write completes in one dispatch; the reply is rendered from the
    # observation, so the turn is: start → dispatch → finalize.
    turn.host._generate_with_context_recovery.return_value = (
        '{"actions": [{"intent": "append_to_today", "args": ["tree"]}]}'
    )

    result = turn.loop.run("Add tree to my notes")

    assert result == "Saved the note."
    kinds = _kinds(events)
    assert kinds[0] == "turn_start"
    assert kinds[-1] == "reply_finalized"
    assert kinds.count("tool_dispatch") == 1
    assert kinds.index("tool_dispatch") < kinds.index("reply_finalized")
    finalized = events[-1][1]
    assert finalized["chars"] == len(result)
    # Lifecycle events stay content-free: no transcript in the stream.
    assert all("transcript" not in fields for kind, fields in events if kind != "light_turn")


def test_gate_returns_typed_block_reasons():
    from core.agent_plan import TurnPlan
    from tools.tool_registry import ToolRegistry

    class Services:
        def is_registered_tool(self, name):
            return name == "external_information"

    registry = ToolRegistry()
    registry.register_tool(lambda query: "snippet", name="external_information")
    plan = TurnPlan(registry, lambda name: "read")
    gate = ag.PreDispatchGate(plan, registry=registry, intent_services=Services(), turn_id="t1")
    actions = [{"intent": "external_information", "args": ["cricket score"]}]

    assert gate.unknown_tools(actions).allowed
    assert gate.repeated(actions).allowed  # first sighting is never blocked

    unknown = gate.unknown_tools([{"intent": "fly_to_moon", "args": []}])
    assert not unknown.allowed
    assert unknown.reason == ag.BLOCK_UNKNOWN_TOOL
    assert unknown.intent == "fly_to_moon"

    social = gate.unrequested(actions, user_prompt="hello", prior_history=[], social=True)
    assert not social.allowed
    assert social.reason == ag.BLOCK_SOCIAL


def test_faux_model_injects_failures_for_failover_tests():
    # The faux provider's failure injection is what makes cascade failover
    # and context-recovery paths testable without a remote.
    from core.slm import RemoteUnreachable

    faux = FauxModel('{"reply": "recovered."}')
    faux.fail(RemoteUnreachable("connection refused"))

    with pytest.raises(RemoteUnreachable):
        faux()
    assert faux() == '{"reply": "recovered."}'
    assert [call.index for call in faux.calls] == [0, 1]
