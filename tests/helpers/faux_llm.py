"""Reusable in-process faux model — the pi-ai "faux provider" idea, Fulloch-style.

A stand-in for ``Assistant._generate_with_context_recovery`` that serves
scripted emissions, predicate-matched responses, and injected failures, and
records every call. Guardrail regression tests drive the agent loop through
it deterministically: no network, no model downloads, and the call history
is inspectable.

Typical use::

    faux = FauxModel(
        {"actions": [{"intent": "read_note", "args": ["tree"]}]},
        {"reply": "Done."},
    )
    turn.host._generate_with_context_recovery = faux
    answer = turn.loop.run("Read my tree note")

A response may be a ``str`` (returned verbatim), a ``dict`` (JSON-encoded),
an ``Exception`` instance (raised), or a callable taking the recorded
:class:`FauxCall` and returning any of those.
"""

import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import Mock


@dataclass
class FauxCall:
    """One recorded model invocation, for predicate matching and assertions."""

    history: list = field(default_factory=list)
    system_prompt: str = ""
    user_prompt: object = None
    kwargs: dict = field(default_factory=dict)
    index: int = 0

    def tool_names(self) -> list[str]:
        """Tool observations present in the history, in order."""
        return [
            message.get("name")
            for message in self.history
            if isinstance(message, dict) and message.get("role") == "tool"
        ]

    def has_tool(self, name: str) -> bool:
        return name in self.tool_names()


class FauxModel:
    """Scripted, predicate-aware stand-in for the turn's generation call."""

    def __init__(self, *responses, repeat_last=True):
        self._responses = list(responses)
        self._last = None
        self._matched = []
        self._failures = []
        self.calls: list[FauxCall] = []
        # When True (default), the last scripted response keeps serving after
        # the queue drains — exactly the repetition pathology the guardrails
        # exist for. Set False to fail loudly on an exhausted script instead.
        self.repeat_last = repeat_last

    # -- scripting ---------------------------------------------------------
    def on(self, predicate, response):
        """Serve ``response`` whenever ``predicate(FauxCall)`` matches.

        Matched responses are checked before the FIFO queue, so a model can
        branch on what the tools have observed without rewriting the whole
        script.
        """
        self._matched.append((predicate, response))
        return self

    def fail(self, exc):
        """Inject a one-shot failure (e.g. RemoteUnreachable) at the next call."""
        self._failures.append(exc)
        return self

    def script(self, *responses):
        """Replace the FIFO queue mid-test."""
        self._responses = list(responses)
        return self

    # -- invocation ----------------------------------------------------------
    def __call__(
        self, *, user_prompt=None, grammar=None, history=None, system_prompt="",
        cancel_check=None, stats=None, **kwargs,
    ):
        call = FauxCall(
            history=list(history or []), system_prompt=system_prompt,
            user_prompt=user_prompt, kwargs=dict(kwargs), index=len(self.calls),
        )
        self.calls.append(call)
        if self._failures:
            raise self._failures.pop(0)
        for predicate, response in self._matched:
            if predicate(call):
                return self._resolve(response, call)
        if self._responses:
            response = self._responses.pop(0)
            self._last = response
        elif self.repeat_last and self._last is not None:
            response = self._last
        else:
            raise AssertionError("FauxModel exhausted its script (repeat_last=False)")
        return self._resolve(response, call)

    def _resolve(self, response, call):
        if isinstance(response, Exception):
            raise response
        if callable(response):
            response = response(call)
            if isinstance(response, Exception):
                raise response
        if isinstance(response, dict):
            return json.dumps(response)
        return response


def faux_client(name="faux", *, context_tokens=8192, response='{"reply": "faux"}', **overrides):
    """A model-cascade tier stand-in with the attributes ``Tier`` reads.

    ``generate`` is a Mock so tests can script per-call results or make it
    mutate ``stats`` the way the real OpenAI-compatible client does (token
    accounting), or raise to exercise failover.
    """
    client = SimpleNamespace(
        model=name, context_tokens=context_tokens, _fulloch_remote=True,
        generate=Mock(return_value=response), ping=Mock(return_value=(True, "")),
        **overrides,
    )
    return client
