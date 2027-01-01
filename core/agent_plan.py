"""Turn-local plan progress, duplicate protection, and research handoffs.

A replan replaces arguments, not the obligation to address pending work. Stale
dependent arguments are never executed automatically; only the model can revise
them after seeing the prerequisite observation.
"""

import json
import logging
from copy import deepcopy
from dataclasses import dataclass, field

from tools.tool_registry import OperationOutcome
from utils.intents import (
    LOOKUP_EVIDENCE_KEYS,
    LOOKUP_TOOLS,
    WEB_SEARCH_TOOL,
    StepKind,
    coerce_args,
    reactive_to_speech,
)

from .agent_search import normalise_search_query

# An identical action earns one correction retry. A third emission of the same
# key means the plan is repeating instead of exploring, so the no-progress
# guard stops it before another provider call.
_MAX_REDUNDANT_DISPATCHES = 2

logger = logging.getLogger(__name__)


def action_key(action, registry) -> str:
    """Make aliases and positional/keyword/default arguments equivalent."""
    name = registry.canonical_name(action.get("intent", "")) or action.get("intent", "")
    args, kwargs = coerce_args(action.get("args"))
    schema = registry.get_schema(name)
    if schema is not None:
        values = {param.name: param.default for param in schema.params if not param.required}
        values.update({param.name: value for param, value in zip(schema.params, args, strict=False)})
        values.update(kwargs)
        if len(args) <= len(schema.params):
            if name == WEB_SEARCH_TOOL and isinstance(values.get("query"), str):
                # Match TurnSearch's query equivalence while keeping filters distinct.
                values["query"] = normalise_search_query(values["query"])
            return json.dumps([name, values], sort_keys=True, default=str)
    return json.dumps([name, args, kwargs], sort_keys=True, default=str)


@dataclass
class PlannedStep:
    id: int
    action: dict
    key: str
    dependencies: list[int] = field(default_factory=list)
    needs_revision: bool = False
    status: str = "pending"
    result: object = None
    reason: str = ""
    generation: int = 0
    observation_ref: int | None = None


class TurnPlan:
    def __init__(self, registry, access_class):
        self.registry = registry
        self.access_class = access_class
        self.steps: list[PlannedStep] = []
        self.observations: list[dict] = []
        self._results: dict[str, object] = {}
        self._result_origins: dict[str, PlannedStep] = {}
        self._generation = 0
        self._last_emission_fingerprint: str | None = None
        self._last_emission_observation_count = 0
        self._unchanged_emissions = 0
        self._dispatch_counts: dict[str, int] = {}
        self._reply_repair_at: int | None = None

    def request_reply_repair(self) -> bool:
        """Give a premature reply one correction until a new tool observation arrives."""
        if self._reply_repair_at == len(self.observations):
            return False
        self._reply_repair_at = len(self.observations)
        return True

    def repeated_without_progress(self, actions) -> bool:
        """Stop repeated equivalent action plans after one correction attempt."""
        fingerprint = json.dumps(
            sorted(action_key(action, self.registry) for action in actions),
            separators=(",", ":"),
        )
        observation_count = len(self.observations)
        if fingerprint == self._last_emission_fingerprint:
            if observation_count == self._last_emission_observation_count:
                self._unchanged_emissions += 1
            else:
                self._unchanged_emissions = 0
        else:
            self._unchanged_emissions = 0
        self._last_emission_fingerprint = fingerprint
        self._last_emission_observation_count = observation_count
        if self._unchanged_emissions >= 2:
            return True
        # Comparing observations alone can never fire while the loop keeps
        # dispatching: every failed read appends a new observation, so the
        # plan always looks like progress. Count real dispatches per action
        # key instead — the same call that already failed twice cannot
        # produce new evidence by being sent a third time.
        return any(
            self._dispatch_counts.get(action_key(action, self.registry), 0) >= _MAX_REDUNDANT_DISPATCHES
            for action in actions
        )

    def name(self, action):
        return self.registry.canonical_name(action.get("intent", "")) or action.get("intent", "")

    def coalesce_reads(self, actions):
        """Merge equivalent initial reads and preserve references to their results."""
        if len(actions) < 2 or any("step_id" in action for action in actions):
            return actions
        kept, indices, reads = [], {}, {}
        for index, action in enumerate(actions):
            dependencies = action.get("depends_on")
            if dependencies is not None:
                if not isinstance(dependencies, list) or any(
                    type(i) is not int or i not in indices for i in dependencies
                ):
                    return actions  # Leave malformed dependencies for stage() to reject.
                action = {**action, "depends_on": list(dict.fromkeys(indices[i] for i in dependencies))}
            if self.access_class(self.name(action)) != "read":
                # A write can change the answer to a subsequent identical read.
                reads.clear()
            elif not dependencies:
                key = action_key(action, self.registry)
                if key in reads:
                    indices[index] = reads[key]
                    continue
                reads[key] = len(kept)
            indices[index] = len(kept)
            kept.append(action)
        return kept

    def stage(self, actions) -> list[PlannedStep]:
        self._generation += 1
        batch = []
        claimed = set()
        for action in actions:
            key = action_key(action, self.registry)
            pending = [step for step in self.steps if step.id not in claimed
                       and step.status in {"pending", "blocked"}]
            requested_id = action.get("step_id")
            step = next((step for step in pending if step.id == requested_id), None) if requested_id is not None else None
            invalid_id = requested_id is not None and (
                not isinstance(requested_id, int) or isinstance(requested_id, bool) or step is None
            )
            if requested_id is None:
                pending = [step for step in pending if self.name(step.action) == self.name(action)]
                step = next((step for step in pending if step.key == key), None)
                step = step or next(iter(pending), None)
            if step is None:
                step = PlannedStep(len(self.steps) + 1, deepcopy(action), key, generation=self._generation)
                self.steps.append(step)
            else:
                # A fresh emission can repair arguments using actual observations.
                step.action, step.key = deepcopy(action), key
                step.needs_revision, step.reason = False, ""
                step.status, step.result = "pending", None
            claimed.add(step.id)
            if invalid_id:
                step.needs_revision = True
                step.reason = "Unknown or completed step_id; select a pending step from plan_progress."
            dependencies = action.get("depends_on")
            if dependencies is None:
                # Legacy arrays do not express dependencies. Be conservative
                # after retrievals, especially research-then-save placeholders.
                step.dependencies = [prior.id for prior in batch
                                     if self.access_class(self.name(prior.action)) == "read"]
            elif isinstance(dependencies, list) and all(
                isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(batch)
                for index in dependencies
            ):
                step.dependencies = [batch[index].id for index in dependencies]
            else:
                step.needs_revision = True
                step.reason = "Invalid dependencies; revise this step before execution."
            batch.append(step)
        return batch

    def cached(self, step):
        result = self._results.get(step.key)
        original = self._result_origins.get(step.key)
        # Distinct identical actions deliberately listed together are separate
        # goals (e.g. two timers). Deduplicate repeats on *replans*, not those
        # original siblings. An uncertain mutation is never repeated blindly.
        if original is not None and original.id != step.id and original.generation == step.generation:
            if original.status == "completed":
                return None
        return result

    def record(self, step, result, *, reused=False):
        step.result = result
        operation = result.operation_outcome
        failed = result.kind is StepKind.ERROR or (
            result.kind is StepKind.REACTIVE and self.access_class(self.name(step.action)) != "read"
        ) or (
            result.outcome is not None and result.outcome["status"] != "evidence"
        ) or (
            isinstance(operation, OperationOutcome) and operation.success is False
        )
        step.status = "blocked" if failed else "completed"
        step.reason = "The tool did not establish a successful result." if failed else ""
        # Repeating an uncertain mutation risks doing it twice. Successful
        # reads can also be reused; failed reads may be retried within the cap.
        if not failed or self.access_class(self.name(step.action)) != "read":
            self._results[step.key] = result
            self._result_origins[step.key] = step
        if reused:
            return
        self._dispatch_counts[step.key] = self._dispatch_counts.get(step.key, 0) + 1
        name = self.name(step.action)
        outcome = result.outcome or {
            "status": "failed" if failed else "needs_input" if result.kind is StepKind.REACTIVE else "evidence",
            "scope": f"One foreground {name} tool observation.",
        }
        self.observations.append({
            "tool": name, "status": outcome["status"], "scope": outcome["scope"],
        })
        step.observation_ref = len(self.observations)

    def defer(self, batch, completed):
        """Keep the suffix, but require fresh arguments for dependent steps."""
        for step in batch[batch.index(completed) + 1:]:
            if step.status != "pending":
                continue
            if self.name(step.action) == "deep_think":
                # The reporter runs its own retrieval for the original request.
                continue
            if step.dependencies or "depends_on" not in step.action:
                step.needs_revision = True
                step.reason = "Recompose arguments from prerequisite observations, not the old plan."

    def ready(self):
        """Only explicitly independent suffixes or research handoffs auto-resume."""
        ready = []
        for step in self.steps:
            if step.status != "pending" or step.needs_revision:
                continue
            earlier = [prior for prior in self.steps if prior.id in step.dependencies]
            research = self.name(step.action) == "deep_think"
            if research:
                if any(prior.status == "pending" for prior in self.steps if prior.id < step.id):
                    continue
            elif any(prior.status != "completed" for prior in earlier):
                continue
            ready.append(step)
            if research:
                break
        return ready[:3]

    def pending(self):
        return [step for step in self.steps if step.status == "pending"]

    def progress(self):
        progress = {
            "steps": [{
            "id": step.id, "action": step.action, "status": step.status,
            "depends_on": step.dependencies, "needs_revision": step.needs_revision,
            "reason": step.reason, "outcome_ref": step.observation_ref,
            } for step in self.steps],
            "outcome_refs": [{
                "id": index, "tool": observation.get("tool"),
                "status": observation.get("status"), "scope": observation.get("scope"),
            } for index, observation in enumerate(self.observations, 1)],
        }
        if self._reply_repair_at == len(self.observations) and self.pending():
            progress["guidance"] = (
                "The reply was withheld because work is pending. Return actions with the pending "
                "step_id and arguments based on the observations. Do not repeat completed steps."
            )
        return progress

    def output(self, *, include_lookups=False, include_findings=False):
        parts = []
        for step in self.steps:
            result = step.result
            if result is None or not result.in_output:
                continue
            name = self.name(step.action)
            # Raw lookup records are composed by the model, not spoken verbatim.
            if name in LOOKUP_TOOLS and not include_lookups:
                # Keep verified, preformatted findings when composition stalls.
                # Notes, transcripts and raw state dumps still require composition.
                key = LOOKUP_EVIDENCE_KEYS.get(name)
                if not (include_findings and key and step.status == "completed" and result.kind is StepKind.NORMAL
                        and (result.outcome or {}).get("evidence", {}).get(key)):
                    continue
            if result.kind is StepKind.REACTIVE and self.access_class(name) == "read":
                continue
            text = reactive_to_speech(result.text) if result.kind is StepKind.REACTIVE else result.text.strip()
            if text and text not in parts:
                parts.append(text)
        return parts

    def unfinished(self):
        labels = []
        queued_research = [step.id for step in self.steps
                           if step.status == "completed" and self.name(step.action) == "deep_think"]
        for step in self.steps:
            if step.status == "completed":
                continue
            if step.status == "blocked" and step.result is not None and step.result.in_output:
                continue
            # Unexecuted context lookups after a research handoff are internal
            # plan details, not unfinished user operations. Keep their state for
            # diagnostics without adding tool names to the acknowledgement.
            if (step.result is None and self.name(step.action) in LOOKUP_TOOLS
                    and any(identifier < step.id for identifier in queued_research)):
                continue
            label = self.name(step.action).replace("_", " ")
            if label not in labels:
                labels.append(label)
        if not labels:
            return ""
        from utils.response_language import response

        return response("agent_not_completed", tasks=", ".join(labels))

    def _failure_text(self, step) -> str:
        """The spoken form of a failed step's result, when it has one."""
        result = step.result
        if result is None:
            return ""
        return reactive_to_speech(result.text) if result.kind is StepKind.REACTIVE else result.text.strip()

    def _log_step_failures(self) -> None:
        """Diagnostic trail for failed steps kept out of the user-facing reply.

        Every dispatched result already reaches the turn trace (the info
        dropdown) and tool errors are logged at dispatch; this adds the plan
        view — which step failed and why — for turns where the failure is
        deliberately not repeated in the response.
        """
        for step in self.steps:
            if step.status != "blocked":
                continue
            detail = self._failure_text(step) or step.reason or "no result recorded"
            logger.info(
                "Step %d (%s) failed; omitted from composed reply: %s",
                step.id, self.name(step.action), detail[:300],
            )

    def finish(self, text="", *, include_results=False, composed=False):
        parts = self.output(include_findings=not composed) if include_results else []
        if composed:
            # The model answered the user from the successful tools. Failure
            # detail is diagnostic, not part of the answer: keep it in the log
            # and the turn trace instead of tagging it onto the reply. The
            # reply itself can still mention a failure — that is the model's
            # choice, informed by the observations in its history.
            self._log_step_failures()
        else:
            for step in self.steps:
                if step.status == "blocked" and step.result is not None and step.result.in_output:
                    failure = self._failure_text(step)
                    if failure and failure not in " ".join([*parts, text]):
                        parts.append(failure)
        # Bookkeeping about unfinished work is diagnostic, never part of the
        # answer: the user hears the best reply the agent found, and expands
        # the trace or reads the log when they want the details. A reply is
        # still expected to address unfinished work itself — that is the
        # model's choice, informed by the observations in its history.
        pending_work = self.unfinished()
        if pending_work:
            logger.info("Unfinished work omitted from reply: %s", pending_work)
        for part in (text.strip(),):
            if part and part not in parts:
                parts.append(part)
        return " ".join(parts)
