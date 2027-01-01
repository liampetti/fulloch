"""Normalize foreground model emissions before plan events and dispatch."""

import json
import logging
import re
from dataclasses import dataclass

from tools.sports import SCORES_TOOL

from .agent_search import normalise_search_query
from .tool_call_markup import (
    convert_tool_call_markup,
    has_tool_call_markup,
    strip_tool_call_markup,
)

logger = logging.getLogger(__name__)


def normalize_score_actions(actions, *, registry, intent_services, required, windows, initial):
    """Resolve score windows before the planner compares equivalent reads."""
    window = windows[0] if len(windows) == 1 else None
    scores = []
    for action in actions:
        if len(actions) == 1 and required and initial and intent_services.is_web_search(action["intent"]):
            # The structured provider gets the first attempt. On retries the
            # model may switch to a plain web search instead of being
            # rewritten back into the tool that just failed.
            action["intent"] = SCORES_TOOL
        elif registry.canonical_name(action["intent"]) != SCORES_TOOL:
            continue
        args, kwargs = intent_services.coerce_args(action.get("args"))
        query = kwargs.get("query", args[0] if args else "")
        chosen = kwargs.get("when", args[1] if len(args) > 1 else "today")
        # The user's explicit window governs the first plan. A retry gets to
        # explore the window the model picked; forcing every attempt back
        # onto the same window turns retries into identical provider calls.
        when = (window or chosen) if initial else chosen
        action["args"] = [query, when]
        if isinstance(query, str) and query.strip() and not action.get("depends_on"):
            scores.append(action)
    # For one unspecified update prefer a proposed live lookup. A failed
    # attempt can still be revised to latest on the next model call.
    if initial and required and not windows:
        live = {a["args"][0].casefold(): a["args"] for a in scores if a["args"][1] == "live"}
        for action in scores:
            query, when = action["args"]
            if when == "latest" and query.casefold() in live:
                action["args"] = live[query.casefold()]


_FINANCE_ADVICE_RE = re.compile(
    r"\b(buy|sell|hold|invest(?:ment)?|allocat(?:e|ion)|margin|options?|short(?:ing)?|tax|legal)\b",
    re.I,
)
_ANNOUNCEMENT_SUFFIXES = {
    "playful": "The plates are ready for their moment.",
    "calm": "Come through when you're ready.",
    "wry": "The kitchen's patience has been noted.",
}
_LITERAL_ANNOUNCEMENT_RE = re.compile(
    r"\b(?:verbatim|exact(?:ly)?|quote|alarm|emergency|evacuat|fire|smoke|carbon monoxide|"
    r"medic(?:al|ine|ation)|ambulance|call 000|call 911)\b", re.I,
)


def should_style_satellite_message(emission, *, llm_enabled, personality) -> bool:
    if not llm_enabled or personality in (None, "balanced"):
        return False
    actions = emission.get("actions") if isinstance(emission, dict) else None
    return (
        isinstance(actions, list) and len(actions) == 1
        and actions[0].get("intent") == "send_satellite_message"
    )


def route_deep_think_only_tools(emission, user_prompt, *, registry, requires_deep_think):
    actions = emission.get("actions")
    finance_advice = _FINANCE_ADVICE_RE.search(user_prompt) and any(
        isinstance(action, dict)
        and registry.canonical_name(str(action.get("intent") or ""))
        in {"get_finance_quote", "get_exchange_rate", "get_watchlist_brief", "get_market_brief"}
        for action in actions or []
    )
    if (
        not isinstance(actions, list)
        or not (finance_advice or any(
            isinstance(action, dict)
            and requires_deep_think(str(action.get("intent") or "")) for action in actions
        ))
        or not registry.is_available("deep_think")
    ):
        return emission
    # Keep the original order: a dependent save must not move ahead of research
    # when a specialist lookup is delegated. Coalesce background work and remap
    # explicit dependencies when several specialist calls become one handoff.
    routed, indices, research_index = [], {}, None
    for index, action in enumerate(actions):
        name = str(action.get("intent") or "")
        canonical = registry.canonical_name(name)
        background = requires_deep_think(name) or canonical == "deep_think" or (
            finance_advice and canonical in {"get_finance_quote", "get_exchange_rate", "get_watchlist_brief", "get_market_brief"}
        )
        if background:
            if research_index is None:
                research_index = len(routed)
                routed.append({"intent": "deep_think", "args": [user_prompt]})
            indices[index] = research_index
        else:
            indices[index] = len(routed)
            action = dict(action)
            if isinstance(action.get("depends_on"), list):
                action["depends_on"] = [indices.get(dependency, dependency)
                                        if isinstance(dependency, int) and not isinstance(dependency, bool)
                                        else dependency for dependency in action["depends_on"]]
            routed.append(action)
    return {"actions": routed}


def coerce_emission_args(emission, *, registry, intent_services):
    """Coerce every action's arguments toward its tool's declared types.

    Runs inside the normalization pass, before routing and dispatch, so the
    cheap grammar-less-model mismatches (numeric strings, ``"true"``, a bare
    scalar for a list parameter) never cost a JSON-repair round-trip. The
    original args shape is preserved: kwargs-style stays kwargs-style.
    """
    actions = emission.get("actions")
    if not isinstance(actions, list) or not actions:
        return emission
    changed = False
    coerced = []
    for action in actions:
        if not isinstance(action, dict) or not isinstance(action.get("intent"), str):
            coerced.append(action)
            continue
        raw = action.get("args")
        args, kwargs = intent_services.coerce_args(raw)
        new_args, new_kwargs = registry.coerce_arguments(action["intent"], args, kwargs)
        if (new_args, new_kwargs) != (args, kwargs):
            changed = True
            action = {**action, "args": new_kwargs if isinstance(raw, dict) else new_args}
        coerced.append(action)
    return {**emission, "actions": coerced} if changed else emission


def repair_nested_date_actions(emission, *, registry, intent_services, requires_deep_think):
    """Repair a narrowly recognized date-tool call before planning or dispatch."""
    actions = emission.get("actions")
    if not isinstance(actions, list):
        return emission
    repaired = []
    for action in actions:
        if (not isinstance(action, dict)
                or registry.canonical_name(action.get("intent", "")) != "calculate"
                or not registry.is_available("calculate")
                or not registry.is_available("days_between")
                or requires_deep_think("calculate")
                or requires_deep_think("days_between")):
            repaired.append(action)
            continue
        args, kwargs = intent_services.coerce_args(action.get("args"))
        expression = args[0] if len(args) == 1 and not kwargs else (
            kwargs.get("expression") if not args and set(kwargs) == {"expression"} else None
        )
        if not isinstance(expression, str) or "days_between" not in expression:
            repaired.append(action)
            continue
        from tools.calculator import parse_nested_days_between

        dates = parse_nested_days_between(expression)
        if dates is None:
            repaired.append(action)
            continue
        repaired.append({**action, "intent": "days_between", "args": list(dates)})
    return {**emission, "actions": repaired} if repaired != actions else emission


def _satellite_message_args(emission):
    actions = emission.get("actions") if isinstance(emission, dict) else None
    if not isinstance(actions, list) or len(actions) != 1:
        return None
    action = actions[0]
    if not isinstance(action, dict):
        return None
    args = action.get("args")
    if (
        action.get("intent") != "send_satellite_message"
        or not isinstance(args, list) or len(args) < 2
    ):
        return None
    return args


def apply_announcement_fallback(personality, user_prompt, raw_emission, emission):
    suffix = _ANNOUNCEMENT_SUFFIXES.get(personality)
    raw_args = _satellite_message_args(raw_emission)
    action_args = _satellite_message_args(emission)
    if not suffix or not raw_args or not action_args or _LITERAL_ANNOUNCEMENT_RE.search(user_prompt):
        return
    raw_text, proposed = raw_args[1], action_args[1]
    if not isinstance(raw_text, str) or not isinstance(proposed, str):
        return
    if normalise_search_query([raw_text]) == normalise_search_query([proposed]):
        action_args[1] = f"{proposed.rstrip('. ')}. {suffix}"


_JSON_VALUE_STARTS = '"-0123456789{[tfn'


def _json_array_attempt(prose: str) -> bool:
    """Whether bracket-leading text is a JSON array attempt rather than prose.

    A bare ``[...]`` emission can never be spoken, but prose may legitimately
    start with a bracket. Reject when the character after the opening bracket
    (skipping whitespace) could start a JSON value or close an empty array
    (``[]``); anything else — "[Note] the lights are on", "[External
    information] ..." — is a reply. The transport already skips repair for
    prose without a ``{``, so this keeps parser and transport in agreement.
    """
    if prose[:1] != "[":
        return False
    rest = prose[1:].lstrip()
    return not rest or rest[0] in _JSON_VALUE_STARTS or rest[0] == "]"


def parse_model_emission(text, *, parse):
    """Tolerate reasoning/prose, reject empty or malformed JSON, cap remote plans."""
    try:
        emission = parse(text)
    except Exception as exc:
        prose = (text or "").strip()
        if not prose or prose[:1] == "{" or _json_array_attempt(prose):
            logger.error("Failed to parse agent emission: %r (%s)", text, exc)
            raise ValueError("Unusable agent emission") from exc
        if has_tool_call_markup(prose):
            # Last line of defence: the OpenAI transport converts tool-call
            # markup itself, but the local backend or a future caller may not.
            # Never read raw markup aloud — convert it, or strip it and keep
            # any surrounding prose.
            converted = convert_tool_call_markup(prose)
            if converted is not None:
                logger.info(
                    "Agent emission was tool-call markup; converted locally to %d action(s)",
                    len(converted["actions"]),
                )
                emission = converted
            else:
                cleaned = strip_tool_call_markup(prose)
                if not cleaned:
                    logger.warning(
                        "Agent emission was unconvertible tool-call markup; treating as unusable (%s)",
                        exc,
                    )
                    raise ValueError("Unusable agent emission") from exc
                logger.warning("Agent emission was prose with tool-call markup stripped (%s)", exc)
                emission = {"reply": cleaned}
        else:
            logger.warning("Agent emission was prose, not JSON; treating as a reply (%s)", exc)
            emission = {"reply": prose}
    if not isinstance(emission, dict):
        raise ValueError("Agent emission must be an object")
    if "actions" in emission and (not isinstance(emission["actions"], list) or any(
        not isinstance(action, dict) or not isinstance(action.get("intent"), str)
        or not action["intent"].strip() for action in emission["actions"]
    )):
        raise ValueError("Agent actions must name tools")
    if isinstance(emission.get("actions"), list) and len(emission["actions"]) > 3:
        logger.warning("Agent emitted %d actions; capping to 3", len(emission["actions"]))
        emission = {**emission, "actions": emission["actions"][:3]}
    return emission


@dataclass(frozen=True)
class NormalizedEmission:
    emission: dict
    history_text: str


SILENT_REPLY_MARKER = "*"


def is_silent_emission(emission, *, enabled: bool) -> bool:
    """Whether a native-satellite emission asks the system to say nothing.

    The satellite voice prompt teaches the model to answer overheard
    chatter, false wakes and unfinished fragments with exactly
    ``{"reply": "*"}``. Only reply-only emissions qualify; a ``*`` bundled
    with actions is an ordinary (if terse) reply. Disabled outside native
    voice satellites, so typed or browser text can never be swallowed by
    the marker.
    """
    if not enabled or not isinstance(emission, dict) or emission.get("actions"):
        return False
    return str(emission.get("reply") or "").strip() == SILENT_REPLY_MARKER


def drop_silent_user_turn(history: list, user_prompt: str) -> None:
    """Remove the user message of a silent turn, when it is still removable.

    A silent turn speaks nothing, so the overheard utterance should not sit
    in history as an unanswered question. It is only dropped while it is
    still the newest entry — once tool results have been appended, the trace
    stays intact for the next turn's context.
    """
    if (
        history
        and history[-1].get("role") == "user"
        and history[-1].get("content") == user_prompt
    ):
        history.pop()


def normalize_emission(
    emission, history_text, *, regex_emission, user_prompt, personality,
    registry, intent_services, requires_deep_think,
) -> NormalizedEmission:
    """Apply announcement/research policy and separate pseudo-replies from tools.

    Keep the original serialized emission unless splitting pseudo-actions, as
    before: plan routing and history representation have distinct contracts.
    """
    if emission is not regex_emission:
        apply_announcement_fallback(personality, user_prompt, regex_emission, emission)
    emission = coerce_emission_args(
        emission, registry=registry, intent_services=intent_services,
    )
    repaired = repair_nested_date_actions(
        emission, registry=registry, intent_services=intent_services, requires_deep_think=requires_deep_think,
    )
    if repaired is not emission:
        emission = repaired
        history_text = json.dumps(emission)
    emission = route_deep_think_only_tools(
        emission, user_prompt, registry=registry, requires_deep_think=requires_deep_think,
    )
    actions = emission.get("actions")
    bundled_reply = None
    if isinstance(actions, list):
        kept = []
        for action in actions:
            name = action.get("intent") if isinstance(action, dict) else None
            if (
                isinstance(name, str) and name.lower() in intent_services.REPLY_PSEUDO_INTENTS
                and not intent_services.is_registered_tool(name)
            ):
                if text := intent_services.coerce_reply_text(action.get("args")):
                    bundled_reply = text
            else:
                kept.append(action)
        if len(kept) != len(actions):
            if kept:
                emission = {"actions": kept}
            else:
                raw_delivery = emission.get("delivery")
                delivery_text = raw_delivery.strip() if isinstance(raw_delivery, str) else ""
                emission = {"reply": bundled_reply or emission.get("reply") or delivery_text}
            history_text = json.dumps(emission)
    return NormalizedEmission(emission, history_text)
