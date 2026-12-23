"""Single typed seam for pre-dispatch policy.

Every model-authored action batch passes through this gate before it is
staged or dispatched. This mirrors the structure pi's ``beforeToolCall``
hooks give: one module owns the policy, decisions come back as
:class:`GateVerdict` values with stable reason codes, and every block is
recorded once. The loop keeps its established call order (unrequested →
no-progress → unknown-tool) so turn behaviour is unchanged; the gate
replaces ad-hoc strings and bools with typed, testable verdicts.

Policy stays in Fulloch — this is the enforcement *seam*, not pi's
behaviour. pi has no guardrail policy of its own.
"""

import logging
from dataclasses import dataclass

from .action_requests import unrequested_action
from .telemetry import event as telemetry_event

logger = logging.getLogger(__name__)

# Stable reason codes. Add new blocks here, never as ad-hoc strings.
BLOCK_SOCIAL = "social_turn"
BLOCK_UNREQUESTED = "unrequested_action"
BLOCK_NO_PROGRESS = "no_progress"
BLOCK_UNKNOWN_TOOL = "unknown_tool"


@dataclass(frozen=True)
class GateVerdict:
    """Typed pre-dispatch decision. ``allowed`` True means proceed."""

    allowed: bool
    reason: str | None = None
    intents: tuple[str, ...] = ()

    @property
    def intent(self) -> str:
        """The first implicated tool name, or "" when none applies."""
        return self.intents[0] if self.intents else ""


def _allow() -> GateVerdict:
    return GateVerdict(True)


class PreDispatchGate:
    """Owns every pre-dispatch policy check; the loop asks, then branches.

    Constructed per turn next to the :class:`~core.agent_plan.TurnPlan` it
    reads. ``repeated`` mutates plan state (dispatch fingerprints) and must
    therefore be called exactly once per emission, at the established point.
    """

    def __init__(self, plan, *, registry, intent_services, turn_id=None):
        self.plan = plan
        self.registry = registry
        self.intent_services = intent_services
        self.turn_id = turn_id

    def _block(self, reason, intents, *, iteration=None) -> GateVerdict:
        telemetry_event(
            "tool_blocked", reason=reason, turn_id=self.turn_id,
            iteration=iteration, intents=list(intents),
        )
        return GateVerdict(False, reason, tuple(intents))

    def unrequested(self, actions, *, user_prompt, prior_history, social) -> GateVerdict:
        """Withhold a model plan the user never asked for.

        A social turn blocks its action outright; otherwise the action-request
        heuristics name the unrequested tool. Only fully registered batches
        reach the heuristics — unregistered names are the unknown-tool
        check's job, at the established later point.
        """
        if social:
            first = actions[0].get("intent", "?") if actions else "?"
            return self._block(BLOCK_SOCIAL, (first,))
        if all(self.intent_services.is_registered_tool(action["intent"]) for action in actions):
            blocked = unrequested_action(
                actions, user_prompt, prior_history, self.registry, steps=self.plan.steps,
            )
            if blocked:
                return self._block(BLOCK_UNREQUESTED, (blocked,))
        return _allow()

    def repeated(self, actions, *, iteration=None) -> GateVerdict:
        """Block a plan repeating without new evidence.

        Wraps :meth:`TurnPlan.repeated_without_progress` (unchanged-emission
        fingerprints plus per-action-key dispatch caps) so the block reason
        is typed and recorded once.
        """
        if self.plan.repeated_without_progress(actions):
            first = self.plan.name(actions[0]) if actions else "?"
            return self._block(BLOCK_NO_PROGRESS, (first,), iteration=iteration)
        return _allow()

    def unknown_tools(self, actions) -> GateVerdict:
        """Block a batch naming tools that were never registered.

        A weaker model — especially a remote one without the GBNF grammar —
        sometimes invents a tool name that was never in its prompt, then
        fabricates an answer from priors when told it "failed". Blocking the
        whole batch up front keeps the valid actions from partially running.
        """
        unknown = [
            action.get("intent", "?")
            for action in actions
            if not self.intent_services.is_registered_tool(action.get("intent"))
        ]
        if unknown:
            return self._block(BLOCK_UNKNOWN_TOOL, tuple(unknown))
        return _allow()
