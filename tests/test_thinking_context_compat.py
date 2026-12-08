"""The agent and tools share the same job-local context."""

from core import agent_loop
from tools import thinking_context as tool_context


def test_agent_and_tools_share_context_and_reset():
    handoff = {"task": "research"}
    artifacts = {"a": {"value": 1}}
    handoff_token = agent_loop.set_handoff(handoff)
    artifact_token = tool_context.set_artifacts(artifacts)
    try:
        assert tool_context.get_handoff() is handoff
        assert tool_context.get_artifact("a") is artifacts["a"]
        assert tool_context.get_artifacts() == (artifacts["a"],)
    finally:
        tool_context.reset_artifacts(artifact_token)
        tool_context.reset_handoff(handoff_token)
    assert tool_context.get_handoff() is None
    assert tool_context.get_artifacts() == ()
