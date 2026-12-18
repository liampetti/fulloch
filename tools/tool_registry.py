"""Registry of callable tools exposed to the SLM via intent prompts."""

import inspect
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# Tools describe what happened in their own bounded operation. The controller,
# not a tool, decides whether the overall investigation is exhausted.
THINKING_OUTCOME_STATUSES = frozenset(
    {"evidence", "rejected", "needs_input", "failed", "unavailable"}
)


class UnknownToolError(KeyError):
    """Raised when execute_tool is called with a name the registry doesn't know.

    Distinct from generic errors so callers can fall back to chat mode when
    the SLM hallucinates a tool name.
    """


class ArtifactText(str):
    """A normal tool observation with an optional, UI-only structured artifact."""

    def __new__(cls, text: str, artifact: Optional[dict] = None):
        value = super().__new__(cls, text)
        value.artifact = artifact
        return value


@dataclass(frozen=True)
class OperationOutcome:
    """Verified tool result, independent of agent replan/sentinel semantics."""

    success: bool
    code: str
    values: dict
    # Only set when input was rejected before the operation could take effect.
    repair_hint: Optional[str] = None


class OutcomeText(ArtifactText):
    """A backwards-compatible observation carrying a structured outcome."""

    def __new__(cls, text: str, *, success: bool, code: str, values: Optional[dict] = None,
                artifact: Optional[dict] = None, repair_hint: Optional[str] = None):
        result = super().__new__(cls, text, artifact=artifact)
        result.operation_outcome = OperationOutcome(success, code, values or {}, repair_hint)
        return result


class ThinkingResult(ArtifactText):
    """Standard evidence envelope for a deep-think-capable tool.

    It remains a string so existing dispatch stays compatible, while the
    background controller reads typed metadata instead of reverse-engineering
    prose. Every result has a bounded-operation ``status`` and non-empty
    ``scope``; only the controller may determine investigation exhaustion.
    """

    def __new__(
        cls,
        text: str,
        *,
        status: str = "evidence",
        evidence: Optional[dict] = None,
        scope: str = "",
        next_actions: tuple[str, ...] = (),
        artifact: Optional[dict] = None,
        recovery: Optional[dict] = None,
        record_identity: Optional[dict] = None,
        provenance: Optional[dict] = None,
        temporal: Optional[dict] = None,
        qualifications: Optional[dict] = None,
    ):
        value = super().__new__(cls, text, artifact=artifact)
        value.thinking_status = status
        value.evidence = {} if evidence is None else evidence
        value.scope = scope
        value.next_actions = next_actions
        value.recovery = {} if recovery is None else recovery
        value.record_identity = {} if record_identity is None else record_identity
        value.provenance = {} if provenance is None else provenance
        value.temporal = {} if temporal is None else temporal
        value.qualifications = {} if qualifications is None else qualifications
        return value


def thinking_result_error(result: ThinkingResult) -> str | None:
    """Return the contract violation for a typed outcome, if any.

    Validation lives beside the public envelope so every capability source can
    share it. The controller turns an invalid result into a safe failure rather
    than allowing untrusted tool metadata into its evidence ledger.
    """
    if not isinstance(result.thinking_status, str) or result.thinking_status not in THINKING_OUTCOME_STATUSES:
        return f"unknown status {result.thinking_status!r}"
    if not isinstance(result.scope, str) or not result.scope.strip():
        return "scope must be a non-empty string"
    if not isinstance(result.evidence, dict):
        return "evidence must be a mapping"
    if not isinstance(result.next_actions, tuple) or not all(
        isinstance(action, str) and action for action in result.next_actions
    ):
        return "next_actions must be a tuple of non-empty names"
    if result.artifact is not None and not isinstance(result.artifact, dict):
        return "artifact must be a mapping or None"
    if not isinstance(result.recovery, dict):
        return "recovery must be a mapping"
    if any(not isinstance(getattr(result, name), dict) for name in
           ("record_identity", "provenance", "temporal", "qualifications")):
        return "evidence metadata must be mappings"
    return None


@dataclass
class Param:
    name: str
    required: bool
    default: Any = None


@dataclass
class ToolSchema:
    name: str
    description: str
    params: List[Param]
    deep_think_only: bool = False
    thinking_outcome: bool = False


def _extract_params(func: Callable) -> List[Param]:
    params = []
    for name, p in inspect.signature(func).parameters.items():
        if name == "self":
            continue
        required = p.default is inspect.Parameter.empty
        params.append(
            Param(
                name=name,
                required=required,
                default=None if required else p.default,
            )
        )
    return params


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, Callable] = {}
        self._schemas: Dict[str, ToolSchema] = {}
        self._aliases: Dict[str, str] = {}
        self._availability: Dict[str, Callable[[], bool]] = {}

    def register_tool(
        self,
        func: Callable,
        name: Optional[str] = None,
        description: Optional[str] = None,
        aliases: Optional[List[str]] = None,
        available: Optional[Callable[[], bool]] = None,
        deep_think_only: bool = False,
        thinking_outcome: bool = False,
    ) -> Callable:
        tool_name = name or func.__name__

        if tool_name in self._tools or tool_name in self._aliases:
            # Two integrations registering the same name (e.g. lighting and
            # home_assistant both wanting `turn_on`) — first one wins so the
            # assistant still starts. User can disambiguate via config.
            logger.warning(
                "Tool name collision: '%s' already registered; skipping new registration",
                tool_name,
            )
            return func

        self._tools[tool_name] = func
        self._schemas[tool_name] = ToolSchema(
            name=tool_name,
            description=description or func.__doc__ or f"Function {tool_name}",
            params=_extract_params(func),
            deep_think_only=deep_think_only,
            thinking_outcome=thinking_outcome,
        )
        if available is not None:
            self._availability[tool_name] = available

        for alias in aliases or []:
            if alias in self._aliases or alias in self._tools:
                # Existing alias/name collision is a real bug — log loudly but
                # don't raise: tool modules import at startup and one bad
                # decorator shouldn't break the whole assistant.
                logger.warning(
                    "Alias collision: '%s' already maps to '%s'; ignoring on '%s'",
                    alias,
                    self._aliases.get(alias, alias),
                    tool_name,
                )
                continue
            self._aliases[alias] = tool_name

        logger.info(f"Registered tool: {tool_name}")
        return func

    def get_tool(self, name: str) -> Optional[Callable]:
        if name in self._tools:
            return self._tools[name]
        if name in self._aliases:
            return self._tools[self._aliases[name]]
        return None

    def canonical_name(self, name: str) -> Optional[str]:
        """Resolve a name or alias to its canonical registered tool name.

        Returns None when the name isn't a known tool or alias. Lets callers
        recognise a tool the agent invoked under any of its aliases without
        re-implementing the alias lookup.
        """
        if name in self._tools:
            return name
        return self._aliases.get(name)

    def is_available(self, name: str) -> bool:
        """Whether a registered tool is enabled for agent exposure."""
        canonical = self.canonical_name(name)
        if canonical is None:
            return False
        available = self._availability.get(canonical)
        return available is None or available()

    def get_schema(self, name: str) -> Optional[ToolSchema]:
        """Return a tool's public schema, resolving aliases when necessary."""
        canonical = self.canonical_name(name)
        return self._schemas.get(canonical) if canonical is not None else None

    def is_deep_think_only(self, name: str) -> bool:
        """Whether foreground calls to this tool must use the planning worker."""
        canonical = self.canonical_name(name)
        return bool(canonical and self._schemas[canonical].deep_think_only)

    def execute_tool(
        self,
        name: str,
        args: Optional[List[Any]] = None,
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        func = self.get_tool(name)
        if not func:
            raise UnknownToolError(name)
        # Let tool exceptions propagate to the caller. `handle_action` maps them
        # to None -> StepKind.ERROR -> replan, so a tool that raises (e.g. the
        # agent omitted a required arg) hands control back to the agent instead
        # of being swallowed into "" — which would surface as an empty
        # observation and a misleading "Done." spoken reply.
        result = func(*(args or []), **(kwargs or {}))
        return result if result is not None else ""

    def describe_tools(self, names: set[str] | None = None, *, foreground: bool = False) -> str:
        """Render the registered tools as a human-readable block for the intent prompt.

        Each line is `- name: description` followed by the argument signature
        derived from the function (`Args: a, b (optional, default: ...)`), so
        the agent sees exact arg names/order without each tool author having to
        restate them in the description.

        `names` filters the selected canonical capabilities. `foreground` uses
        compact signatures and handoff labels for worker-only capabilities;
        normal background callers retain full definitions.
        """
        # Foreground-specific summaries retain routing and argument semantics;
        # background callers still receive the tool authors' full descriptions.
        compact_descriptions = {
            "get_entity_history": (
                'Past Home Assistant states, e.g. "when did I last have the heater on?" '
                "Use recorded times; don't guess a device for personal activities. "
                "start/end: ISO date or datetime; omit both for the last 7 days."
            ),
            "get_area_measurement_history": (
                "Time-weighted temperature or humidity history for an area/floor. "
                "period: last_week (previous 7 days) or last_night (yesterday 18:00 to today 06:00, local time). "
                "Report source and estimated coverage; do not invent cross-room averages."
            ),
            "get_area_measurements": (
                "Current temperature or humidity for an area, floor or outside. "
                "Prefer the requested scope over a guessed device; reports closest or labelled sensors."
            ),
            "get_area_capability_states": (
                "Live sensor states by HA device class in an area/floor or 'home': "
                "motion, illuminance, battery, power, energy, door, connectivity. "
                "Use get_area_measurements for temperature or humidity."
            ),
            "list_entities_in_area": (
                "List existing entities in an area/floor, optionally filtered by domain; "
                "for inventory, not live states."
            ),
            "external_information": (
                "Web search for a quick current fact or an explicit search request. "
                "Use the default conversation profile; do not search for stable general knowledge or maths."
            ),
        } if foreground else {}
        lines = []
        background_names = []
        for schema in self._schemas.values():
            if names is not None and schema.name not in names:
                continue
            available = self._availability.get(schema.name)
            if available is not None and not available():
                continue
            if foreground and schema.deep_think_only:
                # Foreground cannot execute these argument contracts: the
                # controller hands them off to a separately scoped worker.
                background_names.append(schema.name)
                continue
            public_params = [p for p in schema.params if p.name != "report_details"]
            if foreground:
                params = ", ".join(
                    p.name if p.required else f"{p.name}={p.default!r}" for p in public_params
                )
                description = compact_descriptions.get(schema.name, schema.description)
                lines.append(f"- {schema.name}({params}): {' '.join(description.split())}")
                continue
            parts = []
            for p in public_params:
                if p.required:
                    parts.append(p.name)
                else:
                    parts.append(f"{p.name} (optional, default: {p.default})")
            args = f" Args: {', '.join(parts)}." if parts else ""
            lines.append(f"- {schema.name}: {schema.description}{args}")
        if background_names:
            lines.append("Background-only (request through deep_think): " + ", ".join(background_names) + ".")
        return "\n".join(lines)


tool_registry = ToolRegistry()


def tool(
    name: Optional[str] = None,
    description: Optional[str] = None,
    aliases: Optional[List[str]] = None,
    available: Optional[Callable[[], bool]] = None,
    deep_think_only: bool = False,
    thinking_outcome: bool = False,
):
    """Decorator: register a function as a tool callable by the SLM."""

    def decorator(func):
        return tool_registry.register_tool(
            func, name, description, aliases, available, deep_think_only, thinking_outcome
        )

    return decorator
