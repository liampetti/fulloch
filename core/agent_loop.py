"""Per-turn intent matching, model calls, tool dispatch, and reply selection.

The owning Assistant supplies history, model access, playback, and event sinks.
This module does not import Assistant, keeping the dependency one-way.
"""

import json
import logging
import random
import threading
import time
import uuid
from dataclasses import replace
from itertools import islice
from typing import Optional

from tools import notes
from tools.capabilities import native_access_class, native_requires_deep_think
from tools.sports import SCORES_TOOL, is_sports_score_request, requested_score_windows
from tools.thinking_context import reset_handoff, set_handoff
from tools.tool_registry import OperationOutcome, tool_registry
from utils import intents
from utils.intent_catch import (
    _english_clock_emission,
    catch_with_hassil,
    catchAll,
    is_contextual_web_search_request,
    requested_output_language,
    requests_translation,
)
from utils.intents import MAX_AGENT_CALLS_PER_TURN, NOTE_WRITE_TOOLS, StepKind
from utils.prompts import (
    DATE_TIME_REPLY_REPAIR,
    EMPTY_EMISSION_REPAIR,
    FOREGROUND_HISTORY_MESSAGES,
    JSON_REPAIR_USER_PROMPT,
    MEMORY_FRAMING_GUIDANCE,
    MEMORY_SAVE_CLAIM_REPAIR,
    PLAN_WITHHELD_REPAIR,
    SEARCH_TOPIC_EXHAUSTED_REPAIR,
    WEB_LOOKUP_REPAIR,
    assemble_model_history,
    get_agent_system_prompt,
    get_budget_synthesis_hint,
    get_facts_always_context,
    get_personal_playbooks_context,
    watchlist_status_arguments,
    web_lookup_requested,
)
from utils.response_language import response

from .action_evidence import (
    REPAIR,
    ActionEvidence,
    claims_execution,
    claims_research_execution,
    claims_unrecorded_memory_save,
    strip_unwritten_memory_claims,
    without_execution_claims,
)
from .action_requests import unrequested_action
from .agent_emission import (
    drop_silent_user_turn,
    is_silent_emission,
    normalize_emission,
    normalize_score_actions,
    parse_model_emission,
    should_style_satellite_message,
)
from .agent_follow_up import (
    ReportRoute,
    disputed_answer_note,
    route_report_follow_up,
    startup_greeting_follow_up,
)
from .agent_gate import PreDispatchGate
from .agent_plan import TurnPlan
from .agent_search import PROMPT_STRIP_CHARS as _PROMPT_STRIP_CHARS  # noqa: F401 — Assistant export
from .agent_search import (
    SearchTopicLedger,
    TurnSearch,
    dated_score_search,
    last_user_question,
    normalise_search_query,
    search_cache_key,
    wants_follow_up_action,
)
from .foreground_context import (
    contextual_research_task,
    is_research_approval,
    is_research_follow_up,
    is_standalone_research_request,
    requests_a_song_from_assistant,
    requests_research,
    research_uses_conversation,
    select_turn_direction,
    social_turn,
)
from .live_fact_guard import (
    claims_web_tool_missing,
    date_time_conflict,
    is_lookup_clarification,
    live_fact_requirement,
    memory_framed,
)
from .model_cascade import research_prefer
from .research_task import (
    history_budget,
    is_unresolved_task_reference,
    prepare_research_brief,
)
from .satellite_context import (
    current_conversation_id,
    current_medical_lookup,
    current_response_intents_dir,
    current_response_language,
    current_timer_response_intents_dir,
    current_timer_response_language,
)
from .satellite_context import (
    current_satellite_ha_area as _current_satellite_ha_area,
)
from .satellite_context import (
    current_satellite_id as _current_satellite_id,
)
from .slm import ContextExhaustedError, RemoteUnreachable
from .telemetry import event as telemetry_event
from .turn_history import visible_chat_messages
from .voice_wait import ThinkingWatchdog

logger = logging.getLogger(__name__)

# Tool intents that count as "context retrieval" for the stats panel. The
# chunk count is surfaced by the semantic paths via notes.last_retrieval.
NOTE_SEARCH_INTENTS = frozenset({"search_notes", "search_notes_semantic", "read_note"})

# Live facts from these lookup tools may fall back to a memory-framed answer
# when no verification succeeds. Clock, date and maths answers cannot be
# recalled, so they keep the truthful canned fallback.
_MEMORY_FRAME_TOOLS = frozenset({"external_information", SCORES_TOOL})


def _prior_chat_messages(events, user_event_ts, *, limit=FOREGROUND_HISTORY_MESSAGES):
    for index in reversed(range(len(events))):
        event = events[index]
        if event.get("role") == "user" and event.get("ts") == user_event_ts:
            prior_events = (events[i] for i in range(index - 1, -1, -1))
            recent = list(islice(visible_chat_messages(prior_events), limit))
            prior_results = (
                result for i in range(index - 1, -1, -1)
                if (result := _read_chat_observation(events[i])) is not None
            )
            # Retain actual read results alongside the visible turns, including
            # follow-ups from a different satellite or the browser.
            oldest = recent[-1]["ts"] if recent else None
            recent.reverse()
            recent.extend(result for result in reversed(list(islice(prior_results, 3)))
                          if not isinstance(oldest, (int, float)) or result["ts"] >= oldest)
            recent.sort(key=lambda message: message["ts"] if isinstance(message["ts"], (int, float)) else 0)
            return [{key: value for key, value in message.items() if key != "ts"} for message in recent]
    return None


def _read_chat_observation(event):
    if event.get("role") != "agent" or event.get("kind") != "observation":
        return None
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return None
    name = payload.get("intent")
    if not isinstance(name, str) or native_access_class(name) != "read":
        return None
    result = payload.get("raw_result") or payload.get("result")
    if not isinstance(result, str) or not result.strip() or not isinstance(event.get("ts"), (int, float)):
        return None
    artifact = payload.get("artifact")
    if isinstance(artifact, dict) and artifact.get("type") == "weather":
        forecast = artifact.get("forecast")
        if isinstance(forecast, list) and forecast:
            result += "\nDated forecast: " + json.dumps(forecast, ensure_ascii=False, separators=(",", ":"))
    return {"role": "tool", "name": name, "content": result, "ts": event["ts"]}


def _live_fact_step(plan, requirement):
    """Find an actual, successful tool observation for the requested live fact."""
    for planned in reversed(plan.steps):
        step = planned.result
        name = plan.name(planned.action)
        if (name not in requirement.tools or planned.status != "completed"
                or step is None or step.kind is not StepKind.NORMAL or step.should_replan or not step.text.strip()):
            continue
        outcome = step.operation_outcome
        if isinstance(outcome, OperationOutcome) and outcome.success is not True:
            continue
        if requirement.clock_intent and (
            not isinstance(outcome, OperationOutcome) or outcome.code != "current_time"
            or outcome.success is not True
        ):
            continue
        if name == SCORES_TOOL:
            provider_evidence = (step.outcome or {}).get("evidence", {})
            if not provider_evidence.get("matches"):
                continue
            # A pinned past day must match exactly. Current-ish requests
            # (today/live/latest) accept any fresh structured result, so a
            # retry that explored a different window can still answer the
            # question instead of being rejected.
            if (requirement.sports_window not in (None, "today", "live", "latest")
                    and provider_evidence.get("window") != requirement.sports_window):
                continue
        return step
    return None


def _verified_translated_clock(host, prompt, requirement, step):
    """Render the clock's structured instant so a model cannot alter its value."""
    language = requested_output_language(prompt)
    if not language or not requirement.clock_intent:
        return None
    from utils.fastpath_responses import select_fastpath_response
    from utils.hassil_fastpath import MatchMetadata

    metadata = MatchMetadata(language, requirement.clock_intent, requirement.clock_intent, {}, None)
    return select_fastpath_response(
        metadata, step.operation_outcome, "", getattr(host, "_hassil_intents_dir", "./data/intents"),
        language_confirmed=True,
    ) or None


def _localized_fastpath_step(host, source, user_prompt, emission, action, step):
    """Localize a verified observation without restricting the chosen TTS backend."""
    metadata = getattr(emission, "metadata", None)
    matcher = getattr(host, "_hassil_fastpath", None)
    if (metadata is None
            or metadata.intent not in {"HassGetCurrentTime", "HassGetCurrentDate", "HassTurnOn", "HassTurnOff", "HassStartTimer", "HassCancelTimer", "HassTimerStatus", "HassLightSet", "HassClimateSetTemperature", "HassSetPosition", "HassSetVolume"}
            or emission.get("actions") != [action]
            or not isinstance(step.operation_outcome, OperationOutcome)
            or step.kind is not StepKind.NORMAL or step.should_replan):
        return step
    if (metadata.intent == "HassStartTimer" and step.operation_outcome.success is True
            and step.operation_outcome.values.get("response_language") != metadata.language):
        return step
    english_clock = _english_clock_emission(user_prompt) if not requests_translation(user_prompt) else None
    english_confirmed = (
        english_clock is not None and emission == english_clock
        and metadata == english_clock.metadata
    )
    if not english_confirmed and (matcher is None or not matcher.response_language_confirmed(user_prompt, emission)):
        return step
    from utils.fastpath_responses import select_fastpath_response

    localized = select_fastpath_response(
        metadata, step.operation_outcome, step.text,
        getattr(host, "_hassil_intents_dir", "./data/intents"), language_confirmed=True,
    )
    if source == "voice" and localized != step.text and getattr(host, "_turn_local", None) is not None:
        # Verified intent metadata is more reliable than statistical language
        # detection, especially for short commands such as a timer request.
        host._turn_local.response_language = metadata.language
    return replace(step, text=localized, raw_text=step.text) if localized != step.text else step


def _localized_ha_error(host, prompt, emission, action, step):
    """Localize verified transport failures without altering their history text."""
    outcome = step.operation_outcome
    if (step.kind not in {StepKind.NORMAL, StepKind.REACTIVE} or not isinstance(outcome, OperationOutcome)
            or not isinstance(outcome.values, dict)
            or outcome.success is not False
            or outcome.code not in {"ha_unreachable", "ha_timeout", "ha_not_configured", "voice_denied",
                                    "area_not_found", "area_lookup_failed", "area_lookup_invalid",
                                    "area_no_lights", "unsupported_domain", "location_not_found",
                                    "location_no_devices", "invalid_temperature", "unsupported_operation",
                                    "target_override", "target_unverified", "ha_target_rejected", "ha_service_error"}):
        return step
    metadata = getattr(emission, "metadata", None)
    matcher = getattr(host, "_hassil_fastpath", None)
    language = current_response_language.get()
    if (metadata is not None and matcher is not None and emission.get("actions") == [action]
            and matcher.response_language_confirmed(prompt, emission)):
        language = metadata.language
    if language == "en":
        return step
    token = current_response_language.set(language)
    try:
        from utils.response_language import response

        if step.kind is StepKind.REACTIVE:
            key = {"target_override": "ha_target_override", "target_unverified": "ha_target_unverified",
                   "ha_target_rejected": "ha_target_rejected"}.get(outcome.code)
            if key is None:
                return step
            target = repr(outcome.values.get("entity_id"))
            text = response(key, "error", target=target)
            localized = ("Reactive question: " + text + " Ask the user to clarify the target.") if text else step.text
        elif outcome.code == "ha_service_error":
            localized = response("ha_service_failed", "error", target=outcome.values.get("entity_id", "")) or step.text
        else:
            localized = response(outcome.code, "error") or step.text
    finally:
        current_response_language.reset(token)
    return replace(step, text=localized, raw_text=step.raw_text or step.text) if localized != step.text else step


def _localized_timer_step(host, prompt, emission, action, step):
    """Render verified timer outcomes for model-routed, non-English turns."""
    outcome = step.operation_outcome
    if (step.raw_text is not None or step.kind is not StepKind.NORMAL or not isinstance(outcome, OperationOutcome)
            or not isinstance(outcome.values, dict)):
        return step
    name = action.get("intent")
    intent = {"start_countdown": "HassStartTimer", "cancel_timer": "HassCancelTimer",
              "get_timer_status": "HassTimerStatus"}.get(name)
    if not intent and name != "extend_timer":
        return step
    language = current_response_language.get()
    metadata = getattr(emission, "metadata", None)
    matcher = getattr(host, "_hassil_fastpath", None)
    if (metadata is not None and matcher is not None and emission.get("actions") == [action]
            and matcher.response_language_confirmed(prompt, emission)):
        language = metadata.language
    if language == "en":
        return step
    from babel.core import UnknownLocaleError

    from utils.fastpath_responses import (
        format_local_duration,
        load_responses,
        select_fastpath_response,
    )
    from utils.hassil_fastpath import MatchMetadata
    from utils.response_language import response

    if language not in {"fr", "de"}:
        key = {"timer_started": "timer_started", "timer_cancelled": "timer_cancelled_id",
               "timer_status": "timer_status_id", "no_active_timers": "timer_none",
               "timer_extended": "timer_extended", "timer_not_found": "timer_not_found",
               "invalid_duration": "timer_invalid_duration", "duration_too_long": "timer_too_long",
               "timer_limit": "timer_limit", "ambiguous_timer": "timer_ambiguous"}.get(outcome.code)
        pack = load_responses(getattr(host, "_hassil_intents_dir", "./data/intents"), language)
        if not key or key not in pack:
            return step

    if outcome.code == "timer_started" and outcome.values.get("response_language") != language:
        return step
    if outcome.code == "timer_status":
        import math

        timers = outcome.values.get("timers")
        if not isinstance(timers, list) or not timers or len(timers) > 32:
            return step
        entries = []
        for timer in timers:
            if not isinstance(timer, dict) or not isinstance(timer.get("timer_id"), str):
                return step
            seconds = timer.get("remaining_seconds")
            if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
                return step
            token = current_response_language.set(language)
            try:
                entries.append(response("timer_status_id", timer_id=timer["timer_id"],
                                        duration=format_local_duration(int(seconds), language)))
            except (ValueError, UnknownLocaleError):
                return step
            finally:
                current_response_language.reset(token)
        token = current_response_language.set(language)
        try:
            localized = response("timer_status_list", timers="\n".join(entries)) if len(entries) > 1 else entries[0]
        finally:
            current_response_language.reset(token)
    elif outcome.code == "invalid_duration" and name == "extend_timer":
        token = current_response_language.set(language)
        try:
            localized = response("timer_invalid_duration", "error")
        finally:
            current_response_language.reset(token)
    elif outcome.code in {"timer_extended", "timer_not_found", "timer_cancelled"}:
        timer_id = outcome.values.get("timer_id")
        if not isinstance(timer_id, str):
            return step
        token = current_response_language.set(language)
        try:
            if outcome.code == "timer_not_found":
                localized = response("timer_not_found", "error", timer_id=timer_id)
            elif outcome.code == "timer_cancelled":
                localized = response("timer_cancelled_id", timer_id=timer_id)
            else:
                seconds = outcome.values.get("duration_seconds")
                if not isinstance(seconds, int) or isinstance(seconds, bool) or seconds < 0:
                    return step
                try:
                    duration = format_local_duration(seconds, language)
                except (ValueError, UnknownLocaleError):
                    return step
                localized = response("timer_extended", timer_id=timer_id, duration=duration)
        finally:
            current_response_language.reset(token)
    elif intent:
        match = MatchMetadata(language, intent, intent, {}, None)
        localized = select_fastpath_response(
            match, outcome, step.text, getattr(host, "_hassil_intents_dir", "./data/intents"),
            language_confirmed=True,
        )
    else:
        return step
    return replace(step, text=localized, raw_text=step.raw_text or step.text) if localized and localized != step.text else step


def _localized_time_step(action, step):
    """Localize a model-routed date/time observation without claiming an action."""
    if action.get("intent") != "get_current_time" or step.kind is not StepKind.NORMAL:
        return step
    outcome = step.operation_outcome
    language = current_response_language.get()
    if (language == "en" or not isinstance(outcome, OperationOutcome)
            or outcome.code != "current_time" or outcome.success is not True):
        return step
    from babel.core import UnknownLocaleError

    from utils.fastpath_responses import format_local_datetime, load_responses
    from utils.response_language import response

    try:
        if language not in {"fr", "de"}:
            if "current_date_and_time" not in load_responses(current_response_intents_dir.get(), language):
                return step
        values = format_local_datetime(outcome.values.get("datetime"), language)
        localized = response("current_date_and_time", **values)
    except (AttributeError, TypeError, ValueError, UnknownLocaleError):
        return step
    return replace(step, text=localized, raw_text=step.raw_text or step.text) if localized and localized != step.text else step


def _dispatch_with_timer_language(host, source, prompt, emission, action):
    """Bind a timer's language to this dispatch, never to another turn."""
    metadata = getattr(emission, "metadata", None)
    matcher = getattr(host, "_hassil_fastpath", None)
    confirmed = bool(
        metadata is not None and matcher is not None
        and emission.get("actions") == [action]
        and matcher.response_language_confirmed(prompt, emission)
    )
    if confirmed and source == "voice" and getattr(host, "_turn_local", None) is not None:
        host._turn_local.response_language = metadata.language
    dispatch_language = metadata.language if confirmed else current_response_language.get()
    language = None
    # Model-routed timer starts have no HassIL metadata. Preserve a detected
    # language only when its completion template exists; otherwise the timer
    # thread must announce in English rather than losing its reminder.
    if action.get("intent") == "start_countdown":
        from utils.fastpath_responses import load_responses, render_response

        candidate = dispatch_language
        responses = load_responses(getattr(host, "_hassil_intents_dir", "./data/intents"), candidate)
        if render_response(responses, "timer_completed", "success", {}):
            language = candidate
    if confirmed and metadata.intent == "HassStartTimer":
        from utils.fastpath_responses import load_responses, render_response

        responses = load_responses(getattr(host, "_hassil_intents_dir", "./data/intents"), metadata.language)
        if render_response(responses, "timer_started", "success", {"duration": "1"}):
            language = metadata.language
    token = current_timer_response_language.set(language or "en")
    dir_token = current_timer_response_intents_dir.set(getattr(host, "_hassil_intents_dir", "./data/intents"))
    language_context = current_response_language.set(dispatch_language)
    try:
        return intents.handle_action(action)
    finally:
        current_timer_response_intents_dir.reset(dir_token)
        current_timer_response_language.reset(token)
        current_response_language.reset(language_context)


def _contextual_turn_onoff(
    user_prompt: str, history: list[dict], *, ha_area: Optional[str] = None,
) -> Optional[dict]:
    """Resolve a short on/off pronoun only from the immediately prior success."""
    from utils.voice_fastpath import fastpath_pattern

    match = fastpath_pattern("contextual_turn_onoff").fullmatch(user_prompt)
    if not match:
        return None

    desired = match.group("state").lower()
    expected_intent = "turn_off" if desired == "on" else "turn_on"
    prior = history[:-1] if history and history[-1].get("role") == "user" else history
    latest_user = max(
        (i for i, message in enumerate(prior) if message.get("role") == "user"),
        default=-1,
    )
    if latest_user < 0:
        return None

    pending: list[tuple[str, str]] = []
    last_success: Optional[tuple[str, str]] = None
    for message in prior[latest_user + 1 :]:
        if message.get("role") == "assistant":
            try:
                emission = json.loads(message.get("content") or "")
            except (TypeError, ValueError):
                continue
            for action in emission.get("actions", []) if isinstance(emission, dict) else []:
                if not isinstance(action, dict):
                    continue
                intent = action.get("intent")
                args, kwargs = intents.coerce_args(action.get("args"))
                target = args[0] if args else kwargs.get("entity")
                if intent in {"turn_on", "turn_off"} and target:
                    if not isinstance(target, str):
                        return None
                    pending.append((intent, target))
        elif message.get("role") == "tool":
            if "ha_area" in message and message["ha_area"] != ha_area:
                # A browser may have moved/re-pinned rooms. Never reinterpret
                # the prior bare "lights" using the new room's default.
                return None
            # More than one observation or another tool makes the referent
            # ambiguous; leave compound commands to the normal agent route.
            if last_success is not None or message.get("name") not in {"turn_on", "turn_off"}:
                return None
            tool_name = message.get("name")
            result = str(message.get("content") or "")
            for index, (intent, target) in enumerate(pending):
                if intent != tool_name:
                    continue
                pending.pop(index)
                lowered = result.casefold()
                if not result.strip() or any(marker in lowered for marker in (
                    "reactive question:", "couldn't", "could not", "error:",
                    "not available", "no command was sent", "isn't set up", "sorry",
                )):
                    return None
                else:
                    last_success = (intent, target)
                break

    if pending or last_success is None or last_success[0] != expected_intent:
        return None
    return {"actions": [{"intent": "turn_on" if desired == "on" else "turn_off",
                         "args": [last_success[1]]}]}


def _record_fastpath_light_context(satellite, ha_area, action, step):
    """Remember only a verified, single light service call from this turn."""
    if satellite is None:
        return
    outcome = step.operation_outcome
    if (step.kind is not StepKind.NORMAL or step.should_replan
            or not isinstance(outcome, OperationOutcome) or not outcome.success
            or outcome.code != "service_called" or outcome.values.get("domain") != "light"):
        return
    args = action.get("args") or []
    ids = outcome.values.get("entity_id")
    if action.get("intent") == "ha_hassil_area" and len(args) >= 4 and args[0] in ("area", "floor"):
        scope, target = args[:2]
    elif isinstance(ids, str) and ids.startswith("light."):
        scope, target = "entity", ids
    elif isinstance(ids, list) and ids and ha_area:
        from tools import ha_client

        matches = [key for key, name in ha_client._AREA_MAP.items()
                   if ha_area.casefold() in {key.casefold(), name.casefold()}]
        if len(matches) != 1:
            return
        scope, target = "area", matches[0]
    else:
        return
    satellite.fastpath_light_context = {"scope": scope, "target": target,
                                       "satellite_area": ha_area, "time": time.monotonic()}


def _personality(host) -> Optional[str]:
    """Get the configured personality without coupling test hosts to Assistant."""
    getter = getattr(host, "_personality_for_prompt", None)
    if getter is not None:
        return getter()
    if getattr(host, "personality", None) == "custom":
        return getattr(host, "personality_custom", "").strip() or None
    return getattr(host, "personality", None)


def _llm_unavailable_label(host) -> str:
    """Name the configured backend rather than its shared transport contract."""
    return (
        "Local llama-server unavailable"
        if getattr(host, "llm_backend", None) == "local"
        else "Remote LLM unreachable"
    )


def _play_music_search_ack(host, session) -> None:
    """Cover Music Assistant’s remote search and playback-dispatch latency."""
    cache = getattr(host, "music_search_stall_cache", None)
    if cache:
        host._play_random_ack(session or getattr(host, "tts_session", None), cache=cache)


class AgentLoop:
    """Runs one user turn through regex catch → agent SLM → tool dispatch.

    Construct per turn with the owning Assistant plus the turn context, then
    call `run(user_prompt)`. Must be invoked under the host's `_turn_lock`
    (the local model server and history are shared); the caller in `Assistant` holds it.
    """

    def __init__(
        self,
        host,
        *,
        session=None,
        source: str = "voice",
        stats=None,
        on_slm_start: Optional[callable] = None,
        satellite_id: Optional[str] = None,
        satellite=None,
        ha_area: Optional[str] = None,
        user_event_ts: Optional[float] = None,
    ):
        self.host = host
        self.session = session
        self.source = source
        self.stats = stats
        self.on_slm_start = on_slm_start
        self.cancel_check = (lambda: session.cancelled) if session is not None else None
        # run() exposes this satellite to tools through core.satellite_context.
        self.satellite_id = satellite_id
        self.satellite = satellite
        # Strict spoken rules live on native hardware satellites (they always
        # carry a device_id): act-first reporting plus the silent sentinel for
        # overheard speech. Browser tabs and typed dashboard turns never get
        # them, so a typed "*" can never swallow an answer.
        self.satellite_voice = bool(
            source == "voice" and satellite is not None
            and getattr(satellite, "device_id", None)
        )
        self.ha_area = ha_area if ha_area is not None else getattr(satellite, "ha_area", None)
        self.user_event_ts = user_event_ts
        self.turn_id = getattr(stats, "turn_id", None) or uuid.uuid4().hex
        self._light_trace = []
        self._routine_steps = []
        self._light_clarification = False
        # Triggers of playbooks injected into this turn's prompts; corrections
        # learned here patch those playbooks (core.learning R10).
        self._injected_playbook_triggers: list[str] = []
        # Per-turn recall digest (core.turn_recall), built once on the first
        # model call and reused for every later iteration of this turn.
        self._turn_context: Optional[str] = None
        self._turn_recall_attempted = False

    def _memoised_turn_context(self, user_prompt: str) -> Optional[str]:
        """Build the turn's recall digest once, lazily, on first model call."""
        if not self._turn_recall_attempted:
            self._turn_recall_attempted = True
            try:
                from core.turn_recall import build_turn_context

                self._turn_context = build_turn_context(user_prompt)
            except Exception:
                logger.debug("turn recall failed", exc_info=True)
                self._turn_context = None
        return self._turn_context

    def _trace_light_action(self, action, step):
        outcome = step.operation_outcome
        self._routine_steps.append(outcome if isinstance(outcome, OperationOutcome) else None)
        args = action.get("args") or []
        is_light = (isinstance(outcome, OperationOutcome) and outcome.values.get("domain") == "light")
        is_light = is_light or action.get("intent") in {"ha_set_brightness", "ha_adjust_light_brightness", "ha_set_color"}
        is_light = is_light or (action.get("intent") == "ha_hassil_area" and isinstance(args, list)
                                and len(args) >= 3 and args[2] == "light")
        if is_light:
            self._light_trace.append({"intent": action.get("intent"), "args": args,
                                      "success": outcome.success if isinstance(outcome, OperationOutcome) else None,
                                      "outcome": outcome.code if isinstance(outcome, OperationOutcome) else None,
                                      "entity_id": outcome.values.get("entity_id") if isinstance(outcome, OperationOutcome) else None,
                                      "result": step.text})

    def run(self, user_prompt: str) -> str:
        """Drive the agent loop for `user_prompt` and return the spoken text.

        Returns an empty or partial string if barge-in cancels mid-turn.
        """
        host = self.host
        session = self.session
        source = self.source
        stats = self.stats
        on_slm_start = self.on_slm_start
        cancel_check = self.cancel_check
        if session is not None and session.cancelled:
            return ""
        # Typed lifecycle stream (telemetry.jsonl when enabled): every
        # blocking or failure path in the loop emits its own event, so
        # diagnosing a pathology no longer needs log archaeology.
        telemetry_event(
            "turn_start", turn_id=self.turn_id, source=source, satellite_id=self.satellite_id,
        )
        self._light_trace = []
        self._routine_steps = []
        self._light_clarification = False
        self._injected_playbook_triggers = []
        token = _current_satellite_id.set(self.satellite_id)
        area_token = _current_satellite_ha_area.set(self.ha_area)
        from utils.response_language import detect_response_language

        language = detect_response_language(user_prompt)
        language_token = current_response_language.set(language)
        intents_token = current_response_intents_dir.set(getattr(host, "_hassil_intents_dir", "./data/intents"))
        try:
            spoken = self._run(host, session, source, stats, on_slm_start, cancel_check, user_prompt)
            spoken = "" if session is not None and session.cancelled else spoken
            if self._routine_steps and self.source in ("voice", "text"):
                from . import routines

                routines.capture(self._routine_steps if spoken else [])
            if self._light_trace or self._light_clarification:
                telemetry_event("light_turn", turn_id=self.turn_id, satellite_id=self.satellite_id,
                                source=source, transcript=user_prompt, language=language,
                                route=getattr(stats, "route", None), actions=self._light_trace,
                                response=spoken, cancelled=bool(session is not None and session.cancelled))
            if spoken:
                # Content-free lifecycle marker: pairs with turn_start and
                # the gate's tool_blocked events for near-real-time diagnosis.
                # The work counters answer "how much did this turn cost?"
                # without joining llm_start/tool_dispatch events.
                telemetry_event(
                    "reply_finalized", turn_id=self.turn_id, source=source,
                    chars=len(spoken), route=getattr(stats, "route", None),
                    llm_calls=getattr(stats, "llm_calls", 0),
                    dispatches=getattr(stats, "tool_dispatches", 0),
                    prompt_profile=getattr(stats, "prompt_profile", None),
                )
                # Learning loop (plan item 6): correction capture is a cheap
                # regex over the user prompt on every turn; skill distillation
                # only queues for multi-step turns and then runs on the idle
                # gate. Both are best-effort and inbox-only — a failed or
                # dropped proposal never affects this reply.
                from . import learning

                learning.capture_turn(
                    host, user_prompt, spoken,
                    trace=self._light_trace,
                    dispatches=getattr(stats, "tool_dispatches", 0),
                    injected_playbooks=self._injected_playbook_triggers,
                )
            return spoken
        finally:
            current_response_intents_dir.reset(intents_token)
            current_response_language.reset(language_token)
            _current_satellite_ha_area.reset(area_token)
            _current_satellite_id.reset(token)

    def _run(
        self, host, session, source, stats, on_slm_start, cancel_check, user_prompt: str
    ) -> str:
        logger.info(f"Handling turn: {user_prompt}")
        from . import following, routines

        if source in ("voice", "text") and (
            answer := following.command(user_prompt, voice=source == "voice") or routines.command(user_prompt)
        ):
            return answer
        explicit_research = requests_research(user_prompt)
        greeting_response = getattr(host, "_startup_greeting_response", None)
        if greeting_response:
            host._startup_greeting_response = None
        startup_greeting = startup_greeting_follow_up(greeting_response, user_prompt)
        task_follow_up = getattr(host, "research_task_follow_up", None)
        if task_follow_up is not None and not explicit_research:
            task_reply = task_follow_up(self.satellite_id, user_prompt)
            if task_reply:
                return task_reply
        matcher = getattr(host, "_hassil_fastpath", None)
        satellite = getattr(self, "satellite", None)
        context = getattr(satellite, "fastpath_light_context", None)
        from .light_clarification import clarify_light

        voice_rules = getattr(matcher, "voice_fastpath", None)
        languages = [rule[0] for rule in getattr(voice_rules, "rules", [])]
        clarification, clarified_action = clarify_light(
            satellite, user_prompt, getattr(self, "ha_area", None), languages, getattr(host, "_hassil_intents_dir", "./data/intents"),
        ) if source == "voice" else (None, None)
        if clarification:
            self._light_clarification = True
            return clarification
        if satellite is not None:
            satellite.fastpath_light_context = None
        catch_intent = (lambda text: catch_with_hassil(
            text, matcher, voice=source == "voice", context=context, ha_area=getattr(self, "ha_area", None),
        )) if matcher else catchAll
        active_task = getattr(host, "active_thinking_task", None)
        chat_id = current_conversation_id.get()
        contextual_request = is_research_follow_up(user_prompt) or (
            explicit_research and research_uses_conversation(user_prompt)
        )
        history_limit = history_budget(
            contextual_request=contextual_request,
            research_approved=is_research_approval(user_prompt),
        )
        visible_history = None
        transcript = getattr(host, "_chat_events_provider", None)
        user_event_ts = getattr(self, "user_event_ts", None)
        if chat_id and user_event_ts is not None and callable(transcript):
            visible_history = _prior_chat_messages(transcript(chat_id), user_event_ts, limit=history_limit)
        # An explicitly pinned chat with a transcript must not borrow another chat's in-memory history.
        if chat_id and callable(transcript) and visible_history is None:
            visible_history = []
        approved_research = None
        if is_research_approval(user_prompt):
            approval_history = visible_history if visible_history is not None else host._history_for(satellite)
            approved_research = contextual_research_task(
                user_prompt, approval_history, response("research_request_clarification"),
            )
        report_route = ReportRoute() if approved_research else route_report_follow_up(
            user_prompt, satellite_id=self.satellite_id, cancel_check=cancel_check, stats=stats,
            consume_report=getattr(host, "consume_completed_thinking_report", None),
            answer_report=getattr(host, "answer_completed_thinking_report", None),
            active_task=(lambda: active_task(chat_id)) if active_task is not None and chat_id else active_task,
            catch_intent=catch_intent,
        )
        if report_route.reply:
            return report_route.reply
        caught = clarified_action or report_route.caught
        # Compact finished turns while retaining short tool traces for follow-ups.
        host._compact_completed_turns()

        history = host._history_for(self.satellite)
        prior_history = visible_history if visible_history is not None else list(history)
        contextual_research = approved_research or contextual_research_task(
            user_prompt, prior_history, response("research_request_clarification"),
        )
        if contextual_research and not is_standalone_research_request(contextual_research):
            contextual_request = True
            contextual_research = None
        prior_question = last_user_question(prior_history)
        if startup_greeting:
            history.append({"role": "assistant", "content": startup_greeting})
        if disputed := disputed_answer_note(prior_history, user_prompt):
            history.append(disputed)
        history.append({"role": "user", "content": user_prompt})
        host._trim_history()
        research_handoff_required = is_standalone_research_request(user_prompt)

        # Resolve only a narrowly phrased on/off pronoun follow-up from the
        # immediately preceding successful device action. Small local models
        # commonly echo "turn them back on" instead of resolving "them".
        contextual_action = _contextual_turn_onoff(user_prompt, history, ha_area=self.ha_area)

        # Regex fast-path: if it matches, use it as the first agent emission.
        regex_emission = caught if isinstance(caught, dict) else None
        social = social_turn(user_prompt)
        if social and regex_emission and regex_emission.get("actions"):
            regex_emission = None
        if contextual_research is not None and regex_emission is None:
            regex_emission = (
                {"actions": [{"intent": "deep_think", "args": [contextual_research]}]}
                if tool_registry.is_available("deep_think")
                else {"reply": response("agent_research_unavailable")}
            )
        if requests_a_song_from_assistant(user_prompt):
            regex_emission = {"reply": response("sing_song_as_lyrics")}
        if regex_emission is None and (watchlist_args := watchlist_status_arguments(user_prompt)) is not None:
            # A watchlist status question is a bounded lookup, not research:
            # answer it directly instead of queueing a report job. Only an
            # explicit analysis/report request reaches deep_think.
            if not tool_registry.is_available("get_watchlist_brief"):
                regex_emission = {"reply": response("finance_not_configured")}
            else:
                regex_emission = {"actions": [{"intent": "get_watchlist_brief", "args": watchlist_args}]}
        if regex_emission is None and contextual_action is not None:
            regex_emission = contextual_action
            logger.debug("Resolved contextual device follow-up: %s", contextual_action)
        cascade = getattr(host, "model_cascade", None)
        basic_only = not host.llm_enabled or (cascade is not None and cascade.active is None)
        first_emission = regex_emission
        research_authorized = explicit_research or contextual_request or any(
            (tool_registry.canonical_name(action.get("intent", "")) or action.get("intent")) == "deep_think"
            for action in (regex_emission or {}).get("actions", [])
        )
        if should_style_satellite_message(
            regex_emission, llm_enabled=not basic_only,
            personality=_personality(host),
        ):
            # Other fast commands stay deterministic. A named outbound message
            # is delivery copy, so let a non-balanced personality phrase it.
            first_emission = None
        if (
            first_emission is None
            and prior_question
            and is_contextual_web_search_request(user_prompt)
        ):
            first_emission = {
                "actions": [{"intent": "external_information", "args": [prior_question]}]
            }
            logger.debug("Contextual web-search follow-up uses prior question: %r", prior_question)
        if first_emission is not None:
            logger.debug(f"Regex caught: {first_emission}")
            # A later SLM call changes the route to "agent".
            if stats is not None:
                stats.route = "regex"

        # Non-generative CPU backends dispatch an existing regex match first.
        # Laya gets one bounded semantic-routing attempt only after a miss;
        # neither path can start the conversational SLM.
        if basic_only:
            return self._run_basic(user_prompt, first_emission or regex_emission)

        def remote_fallback() -> str:
            return self._remote_llm_unavailable_fallback(host)

        if getattr(host, "_remote_llm_retry_blocked", lambda: False)():
            logger.info("Remote LLM retry cooldown active; using regex-only path")
            return self._run_without_llm(
                user_prompt, first_emission or regex_emission, unavailable_fallback=remote_fallback
            )

        slm_started = False
        # A replan acknowledgement may play while its next LLM call runs. It
        # must finish before that call's result can start another TTS stream:
        # browser TTS controls are not stream-id scoped, so a late ack `end`
        # would otherwise deactivate the final reply and discard its PCM.
        replan_ack_thread: Optional[threading.Thread] = None
        # Fresh even when callers reuse this AgentLoop instance for another run.
        # The shared summary cache outlives this run: answered lookups are
        # published there so a follow-up turn reuses the snippets instead of
        # paying for another SearXNG round-trip plus summariser call.
        shared_summaries = getattr(host, "_web_summary_cache", None)
        if not isinstance(shared_summaries, dict):
            shared_summaries = {}
            try:
                host._web_summary_cache = shared_summaries
            except AttributeError:
                pass
        search = TurnSearch(shared=shared_summaries)
        # Per-turn budget for re-searching one topic with new wording; the
        # prompt's "refine once" rule enforced in code, not just text.
        topics = SearchTopicLedger()
        plan = TurnPlan(tool_registry, native_access_class)
        gate = PreDispatchGate(plan, registry=tool_registry, intent_services=intents, turn_id=self.turn_id)
        # Set true once a note-write tool actually dispatches this turn, so a
        # confabulated "I saved this to your notes" can be scrubbed from the
        # spoken reply when no write happened (see strip_unfounded_save_claim).
        note_written = False
        evidence = ActionEvidence()
        argument_repairs = set()
        argument_repair = None
        reply_only_retry = False
        # Each distinct raw lookup gets a composing replan. A repeated lookup
        # reuses its observation and cannot start another composing loop.
        lookup_composed = set()
        translation_pending = False
        sports_available = tool_registry.is_available(SCORES_TOOL)
        sports_follow_up = False
        if not research_authorized:
            for message in reversed(prior_history):
                if message.get("role") == "user":
                    sports_follow_up = is_sports_score_request(prior_question or "")
                    break
                if message.get("role") == "tool" and message.get("name") == SCORES_TOOL:
                    sports_follow_up = True
                    break
        sports_tool = SCORES_TOOL if sports_available else "external_information"
        required_live_fact = live_fact_requirement(
            user_prompt, matcher, sports_tool=None if research_authorized else sports_tool,
            sports_follow_up=sports_follow_up,
        )
        sports_score_required = required_live_fact is not None and required_live_fact.sports_score
        sports_lookup_required = sports_score_required and sports_available
        live_lookup_fallback = "agent_sports_score_unverified" if sports_score_required else "agent_live_lookup_unavailable"
        memory_frameable = (
            required_live_fact is not None
            and required_live_fact.clock_intent is None
            and set(required_live_fact.tools) <= _MEMORY_FRAME_TOOLS
        )
        sports_windows = requested_score_windows(user_prompt) if sports_available else []
        # Ordinary clock requests are already handled by the existing local
        # fast path. This guard addresses the model-routed translation path.
        if required_live_fact and required_live_fact.clock_intent and not requests_translation(user_prompt):
            required_live_fact = None
        live_fact_repair_attempted = False
        web_repair_attempted = False
        parse_repair_attempted = False
        plan_rejected_retry = False
        memory_framing_attempted = False
        empty_emission_repair_attempted = False
        date_time_repair_attempted = False
        save_claim_repair_attempted = False
        # Repair scaffolds are per-call context, not conversation: leaking
        # them into the live history let fit_prompt_history shed the real Q&A
        # while a protected guard note survived, so the model answered "no
        # topic" to the prompt it was actually given (docker-vm incident).
        # Queue them here; each model-history assembly drains this list, and
        # it dies with the turn.
        pending_repairs = []
        checked_time = None

        def request_memory_framing(iteration):
            """Offer one memory-framed, explicitly unverified answer attempt."""
            nonlocal memory_framing_attempted
            if (memory_framing_attempted or not memory_frameable
                    or iteration >= MAX_AGENT_CALLS_PER_TURN - 1):
                return False
            memory_framing_attempted = True
            pending_repairs.append({"role": "tool", "name": "live_fact_guard",
                                    "content": MEMORY_FRAMING_GUIDANCE})
            host._emit_agent_event("observation", {
                "intent": "live_fact_guard",
                "result": "No verified live fact; a memory-framed answer may follow.",
            }, source=source)
            return True

        def request_live_fact_repair(iteration):
            nonlocal live_fact_repair_attempted
            if (live_fact_repair_attempted or required_live_fact is None
                    or not any(tool_registry.is_available(name) for name in required_live_fact.tools)
                    or iteration >= MAX_AGENT_CALLS_PER_TURN - 1):
                return False
            live_fact_repair_attempted = True
            pending_repairs.append({
                "role": "tool", "name": "live_fact_guard",
                "content": ("The prior draft was not shown because it lacked a successful tool result. "
                            + required_live_fact.guidance + " Do not guess; keep answering the original request."),
            })
            host._emit_agent_event("observation", {
                "intent": "live_fact_guard", "result": "A tool lookup is required before answering."
            }, source=source)
            return True

        for iteration in range(MAX_AGENT_CALLS_PER_TURN):
            if session is not None and session.cancelled:
                return ""

            ready = plan.ready() if iteration and not argument_repair else []
            from_model = not ready and not (iteration == 0 and first_emission is not None)
            if ready:
                # Explicitly independent work and a research handoff survive a
                # tool's replan. Dependent arguments still require model repair.
                emission = {"actions": [{key: value for key, value in step.action.items()
                                         if key != "depends_on"} for step in ready]}
                emission_text = json.dumps(emission)
            elif iteration == 0 and first_emission is not None:
                emission = first_emission
                emission_text = json.dumps(emission)
            else:
                if not slm_started:
                    slm_started = True
                    if stats is not None:
                        stats.route = "agent"
                    if on_slm_start is not None:
                        try:
                            on_slm_start()
                        except Exception:
                            logger.exception("on_slm_start hook raised")
                else:
                    # Replan iterations get the same short acknowledgement as
                    # the initial call; do not narrate internal model work.
                    if session is None or not session.cancelled:
                        replan_ack_thread = threading.Thread(
                            target=host._play_random_ack,
                            args=(session or host.tts_session,),
                            kwargs={
                                "cache": host.replan_stall_cache,
                                "sink": getattr(host._turn_local, "sink", None),
                                "tts_active_event": getattr(
                                    host._turn_local, "tts_active_event", None
                                ),
                                **({"language": current_response_language.get(),
                                    "intents_dir": current_response_intents_dir.get()}
                                   if current_response_language.get() != "en" else {}),
                            },
                            daemon=True,
                        )
                        replan_ack_thread.start()
                logger.debug(f"Agent call (iter {iteration})")
                telemetry_event(
                    "llm_start", iteration=iteration, source=source, history_entries=len(history),
                    turn_id=self.turn_id,
                    process_generation=getattr(
                        getattr(host, "slm_model", None), "_fulloch_process_generation", None
                    ),
                )
                llm_started_at = time.monotonic()
                try:
                    # Periodic progress stalls so a slow generation isn't silent
                    # — esp. a remote LLM, where a long reply can be many seconds
                    # of dead air (the one-shot replan/ack stall above plays only
                    # at the start). The first stall fires after one interval, so
                    # fast local calls (the GBNF grammar stops them quickly) never
                    # trigger it. Recovery wrapper sheds oldest history and retries
                    # on overflow; only re-raises if the recent floor won't fit.
                    with ThinkingWatchdog(
                        host.replan_stall_cache if current_response_language.get() == "en" else [],
                        host.play_chunks,
                        session or host.tts_session,
                        sink=getattr(host._turn_local, "sink", None),
                        tts_active_event=getattr(host._turn_local, "tts_active_event", None),
                        # A replan already plays one immediate acknowledgement.
                        # Do not repeat it while a slow remote server is stalled.
                        max_stalls=1 if iteration == 0 else 0,
                    ):
                        turn_history = host._history_for(self.satellite)
                        # One direction decision per model call: prompt profile
                        # plus, for full-profile turns, the focused guidance
                        # sections and tool catalogue (core.foreground_context).
                        direction = select_turn_direction(
                            user_prompt, turn_history,
                            reply_only_retry=reply_only_retry,
                            plan_steps=plan.steps, iteration=iteration,
                        )
                        prompt_profile = direction.profile
                        model_history = assemble_model_history(
                            turn_history, visible_history, user_prompt, prompt_profile, disputed, limit=history_limit,
                            contextual_research=contextual_request,
                        )
                        if pending_repairs:
                            # Per-call repair scaffolds join this call's
                            # context here — never the live history.
                            model_history.extend(pending_repairs)
                            pending_repairs.clear()
                        if stats is not None:
                            stats.prompt_profile = prompt_profile
                        telemetry_event(
                            "prompt_direction",
                            iteration=iteration,
                            source=source,
                            profile=direction.profile,
                            sections=sorted(direction.sections) if direction.sections else None,
                            hidden=direction.hidden,
                            reason=direction.reason,
                            turn_id=self.turn_id,
                        )
                        if reply_only_retry:
                            model_history.append({
                                "role": "tool", "name": "plan_guard",
                                "content": 'No actions ran. Answer the social question directly using {"reply":"..."}.',
                            })
                        if web_repair_attempted and not plan.steps:
                            # Keep the correction out of later turns and result composition.
                            model_history.append({"role": "tool", "name": "live_fact_guard",
                                                  "content": WEB_LOOKUP_REPAIR})
                        if argument_repair:
                            model_history.append({"role": "tool", "name": "argument_repair",
                                                  "content": argument_repair})
                            argument_repair = None
                        if plan.steps:
                            model_history.append({"role": "tool", "name": "plan_progress",
                                                  "content": json.dumps(plan.progress())})
                        if checked_time is None:
                            # Every model reply starts with an actual local clock
                            # reading, even if the user didn't ask about time.
                            from tools.time_tools import get_current_time

                            checked_time = get_current_time().operation_outcome.values["datetime"]
                        emission_text = self._generate_agent_reply(
                            model_history, cascade, plan_active=bool(plan.steps),
                            final_iteration=iteration >= MAX_AGENT_CALLS_PER_TURN - 1,
                            vault_context=getattr(host, "_vault_current_file", None),
                            turn_context=self._memoised_turn_context(user_prompt),
                            satellite_area=self.ha_area,
                            personality=_personality(host),
                            higgs_tts=getattr(host, "_tts_backend", None) == "higgs-gguf",
                            breeze_tts=getattr(host, "_tts_backend", None) == "breeze-tts-2-gguf",
                            conversation_mode=bool(
                                source == "voice"
                                and self.satellite is not None
                                and self.satellite.conversation_mode
                            ),
                            wakeword_barge_in=bool(
                                source == "voice"
                                and getattr(host, "barge_in", None) == "wakeword"
                            ),
                            obsidian_edit_enabled=notes._obsidian_edit_allowed(),
                            profile=prompt_profile,
                            contextual_research=contextual_request,
                            user_prompt=user_prompt,
                            checked_time=checked_time,
                            voice_output=source == "voice",
                            satellite_voice=self.satellite_voice,
                            sections=direction.sections,
                        )
                    telemetry_event(
                        "llm_complete",
                        iteration=iteration,
                        source=source,
                        seconds=round(time.monotonic() - llm_started_at, 3),
                        response_chars=len(emission_text or ""),
                        turn_id=self.turn_id,
                        process_generation=getattr(getattr(host, "slm_model", None), "_fulloch_process_generation", None),
                    )
                except ContextExhaustedError as exc:
                    logger.warning("Foreground request exceeded model context: %s", exc)
                    if session is not None and session.cancelled:
                        return ""
                    telemetry_event(
                        "llm_error", iteration=iteration, source=source, error="context_exhausted",
                        turn_id=self.turn_id,
                        process_generation=getattr(getattr(host, "slm_model", None), "_fulloch_process_generation", None),
                    )
                    if translation_pending and not evidence.records:
                        return host._context_exhausted_reply()
                    return plan.finish(host._context_exhausted_reply(), include_results=True)
                except RemoteUnreachable as e:
                    if session is not None and session.cancelled:
                        return ""
                    telemetry_event(
                        "llm_error", iteration=iteration, source=source, error="unreachable",
                        turn_id=self.turn_id,
                        process_generation=getattr(getattr(host, "slm_model", None), "_fulloch_process_generation", None),
                    )
                    logger.warning("%s: %s", _llm_unavailable_label(host), e)
                    host._note_llm_remote_status(False, str(e))
                    # A replan failure occurs after the regex action has already
                    # run, or after model-authored work. Preserve either plan;
                    # never redispatch its first actions just to degrade.
                    if plan.steps:
                        if translation_pending and not evidence.records:
                            return remote_fallback()
                        return plan.finish(remote_fallback(), include_results=True)
                    if cascade is not None:
                        return self._run_basic(user_prompt, first_emission or regex_emission)
                    if first_emission is None and regex_emission is None:
                        return remote_fallback()
                    return self._run_without_llm(
                        user_prompt,
                        first_emission or regex_emission,
                        unavailable_fallback=remote_fallback,
                    )
                except Exception:
                    if session is not None and session.cancelled:
                        return ""
                    logger.exception("Agent generation failed while continuing a plan")
                    if translation_pending and not evidence.records:
                        return response("agent_model_failed")
                    return plan.finish(response("agent_model_failed"), include_results=True)
                finally:
                    if replan_ack_thread is not None:
                        replan_ack_thread.join()
                        replan_ack_thread = None
                host._note_llm_remote_status(True)
                logger.debug(f"Agent emission: {emission_text}")

                if session is not None and session.cancelled:
                    return ""

                try:
                    emission = parse_model_emission(
                        emission_text, parse=intents.parse_agent_emission,
                    )
                except ValueError:
                    if not plan.steps:
                        # A malformed emission from a weak local model gets one
                        # bounded repair round before the canned repeat request:
                        # the model usually recovers when shown its own bad JSON.
                        if not parse_repair_attempted and iteration < MAX_AGENT_CALLS_PER_TURN - 1:
                            parse_repair_attempted = True
                            logger.info("Malformed emission; requesting one JSON repair")
                            pending_repairs.append({
                                "role": "tool", "name": "plan_guard",
                                "content": JSON_REPAIR_USER_PROMPT + (
                                    ' Valid shapes: {"reply":"..."} to answer, or '
                                    '{"actions":[{"intent":"tool_name","args":[]}]}. '
                                ),
                            })
                            continue
                        return response("agent_repeat_request")
                    if translation_pending and not evidence.records:
                        return response("agent_translation_unavailable")
                    return plan.finish(response("agent_plan_failed"), include_results=True)
                # Canonicalise what goes into history so reasoning junk doesn't
                # pollute the context the model sees on the next call.
                emission_text = json.dumps(emission)

            normalized = normalize_emission(
                emission, emission_text, regex_emission=regex_emission,
                user_prompt=user_prompt, personality=_personality(host), registry=tool_registry,
                intent_services=intents, requires_deep_think=native_requires_deep_think,
            )
            emission = normalized.emission
            emission_text = normalized.history_text

            # Native satellite voice: overheard chatter, a false wake or an
            # unfinished fragment earns the silent sentinel {"reply": "*"}.
            # Say nothing — no TTS, no dashboard bubble — and leave no
            # unanswered question behind in history.
            if is_silent_emission(emission, enabled=self.satellite_voice):
                logger.debug("Silent satellite emission for: %.120s", user_prompt)
                telemetry_event(
                    "agent_silent", source=source, satellite_id=self.satellite_id,
                    turn_id=self.turn_id, prompt_chars=len(user_prompt or ""),
                )
                drop_silent_user_turn(host._history_for(self.satellite), user_prompt)
                return ""

            if sports_available and emission.get("actions"):
                normalize_score_actions(
                    emission["actions"], registry=tool_registry, intent_services=intents,
                    required=sports_lookup_required, windows=sports_windows, initial=not plan.steps,
                )
            if emission.get("actions") and not plan.steps:
                emission["actions"] = plan.coalesce_reads(emission["actions"])

            reply_text = emission.get("reply")
            if not emission.get("actions") and (
                "actions" in emission or not isinstance(reply_text, str) or not reply_text.strip()
            ):
                logger.warning("Agent emitted an empty reply or action plan")
                if (translation_pending and not evidence.records
                        and "reply" in emission and "actions" not in emission):
                    return response("agent_translation_unavailable")
                if not empty_emission_repair_attempted and iteration < MAX_AGENT_CALLS_PER_TURN - 1:
                    empty_emission_repair_attempted = True
                    pending_repairs.append({
                        "role": "tool", "name": "plan_guard",
                        "content": EMPTY_EMISSION_REPAIR,
                    })
                    continue
                if translation_pending and not evidence.records:
                    return response("agent_translation_unavailable")
                return plan.finish(response("agent_plan_failed"), include_results=True)

            if research_handoff_required and not regex_emission and not plan.steps:
                # A standalone research request belongs to the worker; avoid
                # executing model-invented foreground lookups before handoff.
                logger.info("Routing standalone research directly to the background worker")
                proposed = next((
                    action for action in emission.get("actions", [])
                    if tool_registry.canonical_name(action["intent"]) == "deep_think"
                ), None)
                args, kwargs = intents.coerce_args(proposed.get("args") if proposed else None)
                title = kwargs.get("title", args[1] if len(args) > 1 else None)
                handoff_args = [user_prompt, title] if isinstance(title, str) else [user_prompt]
                emission = (
                    {"actions": [{"intent": "deep_think", "args": handoff_args}]}
                    if tool_registry.is_available("deep_think")
                    else {"reply": response("agent_research_unavailable")}
                )
                emission_text = json.dumps(emission)

            if not research_authorized and any(
                (tool_registry.canonical_name(action["intent"]) or action["intent"]) == "deep_think"
                for action in emission.get("actions", [])
            ):
                clarification = response("research_request_clarification")
                logger.info("Withheld research handoff without a request in the current turn")
                host._emit_agent_event(
                    "observation", {"intent": "deep_think", "result": clarification}, source=source,
                )
                spoken = plan.finish(clarification, include_results=False)
                host._record_spoken(spoken)
                return spoken

            if contextual_request and not plan.steps and not emission.get("actions") and (
                "?" not in reply_text or reply_text == response("research_request_clarification")
            ):
                if not tool_registry.is_available("deep_think"):
                    return plan.finish(response("agent_research_unavailable"), include_results=False)
                if iteration == 0:
                    pending_repairs.append({
                        "role": "tool", "name": "plan_guard",
                        "content": "No report has been queued. Resolve the topic from the conversation and emit "
                                   "deep_think with its question and title, or ask one focused question.",
                    })
                    continue
                return plan.finish(response("thinking_topic_required"), include_results=False)

            actions = emission.get("actions") or []
            if actions and from_model:
                # Reject the entire batch before publishing or staging it. A
                # rejected plan must never become pending work on a later pass.
                verdict = gate.unrequested(
                    actions, user_prompt=user_prompt, prior_history=prior_history, social=social,
                )
                if not verdict.allowed:
                    logger.warning("Withheld model plan: no user request for %s", verdict.intent)
                    if social and not reply_only_retry and iteration < MAX_AGENT_CALLS_PER_TURN - 1:
                        reply_only_retry = True
                        continue
                    # A withheld plan on an ordinary turn also gets one retry
                    # with an explicit guard note instead of the canned repeat:
                    # the model often recovers into a plain answer or a corrected
                    # plan once told the actions were not requested.
                    if (not social and not plan_rejected_retry
                            and iteration < MAX_AGENT_CALLS_PER_TURN - 1):
                        plan_rejected_retry = True
                        pending_repairs.append({
                            "role": "tool", "name": "plan_guard",
                            "content": PLAN_WITHHELD_REPAIR,
                        })
                        continue
                    return plan.finish(response("agent_repeat_request"), include_results=True)

            # Enforce the "refine once" rule in code, not only in prompt text:
            # a rephrased query for the same unmet fact is a new cache key and
            # a new action fingerprint, so the dedup guards cannot catch it.
            # Steer once per exhausted topic, then deliver what was found.
            if actions and from_model:
                exhausted_topic = None
                for action in actions:
                    intent_name = tool_registry.canonical_name(action.get("intent", "")) or action.get("intent", "")
                    if not intents.is_web_search(intent_name):
                        continue
                    search_args = action.get("args") or []
                    if search.peek(search_cache_key(search_args)) is not None:
                        continue  # Reusing an answered lookup, not a new search.
                    verdict, topic_key = topics.check(normalise_search_query(search_args))
                    if verdict == "exhausted":
                        exhausted_topic = topic_key
                        break
                if exhausted_topic is not None:
                    if topics.steer(exhausted_topic) and iteration < MAX_AGENT_CALLS_PER_TURN - 1:
                        logger.info("Search topic exhausted; steering away from re-searching turn_id=%s", self.turn_id)
                        telemetry_event(
                            "search_topic_exhausted", turn_id=self.turn_id,
                            steered=True, iteration=iteration,
                        )
                        pending_repairs.append({
                            "role": "tool", "name": "search_topic_guard",
                            "content": SEARCH_TOPIC_EXHAUSTED_REPAIR,
                        })
                        host._emit_agent_event(
                            "observation", {"intent": "search_topic_guard",
                                            "result": SEARCH_TOPIC_EXHAUSTED_REPAIR}, source=source,
                        )
                        continue
                    blocker = response("agent_search_exhausted")
                    findings = search.output_parts(plan.output(include_findings=True))
                    spoken = " ".join([*findings, blocker])
                    logger.warning("Search topic exhausted after steering turn_id=%s", self.turn_id)
                    telemetry_event(
                        "search_topic_exhausted", turn_id=self.turn_id,
                        steered=False, iteration=iteration,
                    )
                    host._emit_agent_event(
                        "observation", {"intent": "plan_guard", "result": blocker}, source=source,
                    )
                    host._record_spoken(spoken)
                    return spoken

            # Unconstrained backends may answer in prose or deny access in
            # JSON. Give either draft one correction before any action runs.
            # Once a plan exists, its normal result/retry policy takes over.
            # A draft that denies having web search while the tool is actually
            # registered gets the same correction: the denial is a false claim,
            # not a legitimate limitation (seen live with searxng configured).
            if (from_model and "reply" in emission and not emission.get("actions")
                    and not plan.steps and not required_live_fact and not research_authorized
                    and tool_registry.is_available("external_information")
                    and (web_lookup_requested(user_prompt, has_context=bool(prior_question))
                         or claims_web_tool_missing(emission["reply"]))
                    and not is_lookup_clarification(emission["reply"])):
                if not web_repair_attempted and iteration < MAX_AGENT_CALLS_PER_TURN - 1:
                    web_repair_attempted = True
                    continue
                emission = {"reply": response("agent_web_unconfirmed")}
                emission_text = json.dumps(emission)

            if "reply" in emission and not emission.get("actions") and required_live_fact:
                verified_step = _live_fact_step(plan, required_live_fact)
                if verified_step is None:
                    if request_live_fact_repair(iteration):
                        continue
                    drafted = str(emission.get("reply") or "").strip()
                    if memory_framed(drafted):
                        # A draft that already disclaims its currency is a
                        # valid answer. Deliver it before the framing ladder
                        # so a good late reply is never replaced by canned
                        # text, even on the final iteration when no repair or
                        # framing retry is available.
                        emission = {"reply": drafted}
                        emission_text = json.dumps(emission)
                    elif memory_framing_attempted:
                        # An unframed guess still gets the canned fallback.
                        return plan.finish(response(live_lookup_fallback), include_results=bool(evidence.records))
                    elif request_memory_framing(iteration):
                        continue
                    else:
                        return plan.finish(response(live_lookup_fallback), include_results=bool(evidence.records))
                if required_live_fact.clock_intent and requested_output_language(user_prompt):
                    verified_clock = _verified_translated_clock(host, user_prompt, required_live_fact, verified_step)
                    if verified_clock:
                        emission = {"reply": verified_clock}
                        emission_text = json.dumps(emission)

            if emission.get("actions") and not gate.repeated(emission["actions"], iteration=iteration).allowed:
                if translation_pending and not evidence.records:
                    return response("agent_translation_unavailable")
                if (memory_frameable and not evidence.records
                        and iteration < MAX_AGENT_CALLS_PER_TURN - 1
                        and request_memory_framing(iteration)):
                    # The plan is stuck on a failing read, but an honest,
                    # explicitly unverified answer is still possible. Offer
                    # the memory-framing attempt instead of stopping on a
                    # bare blocker; the live-fact gate delivers a framed
                    # draft if the model produces one.
                    logger.warning(
                        "Stuck plan: offering one memory-framed answer turn_id=%s observations=%d",
                        self.turn_id, len(plan.observations),
                    )
                    telemetry_event(
                        "agent_no_progress_framing", turn_id=self.turn_id,
                        observations=len(plan.observations),
                    )
                    continue
                blocker = response("agent_no_progress")
                findings = search.output_parts(plan.output(include_findings=True))
                spoken = " ".join([*findings, blocker])
                logger.warning(
                    "Stopping unchanged agent plan turn_id=%s observations=%d",
                    self.turn_id, len(plan.observations),
                )
                telemetry_event(
                    "agent_no_progress", turn_id=self.turn_id,
                    observations=len(plan.observations),
                    pending_goals=[plan.name(step.action) for step in plan.pending()],
                )
                host._emit_agent_event(
                    "observation", {"intent": "plan_guard", "result": blocker}, source=source,
                )
                host._record_spoken(spoken)
                return spoken

            if checked_time is not None and not emission.get("actions") and (
                conflict := date_time_conflict(str(emission.get("reply") or ""), user_prompt, checked_time)
            ):
                logger.warning("Withheld an inconsistent date or time in the agent reply: %s", conflict)
                if not date_time_repair_attempted and iteration < MAX_AGENT_CALLS_PER_TURN - 1:
                    date_time_repair_attempted = True
                    pending_repairs.append({
                        "role": "tool", "name": "date_time_guard",
                        "content": DATE_TIME_REPLY_REPAIR.format(conflict=conflict),
                    })
                    continue
                return plan.finish(response(live_lookup_fallback), include_results=True)

            if "reply" in emission and not emission.get("actions") and plan.pending():
                # A model-authored final reply must not erase an unexecuted
                # suffix. Show progress again and ask it to repair the arguments.
                logger.debug("Withholding premature reply: %d pending plan steps", len(plan.pending()))
                if "?" in str(emission.get("reply") or "") and any(
                    observation["status"] == "needs_input" for observation in plan.observations
                ):
                    question = "" if evidence.records else without_execution_claims(emission["reply"])
                    spoken = plan.finish(question, include_results=True)
                    host._record_spoken(spoken)
                    return spoken
                if (not translation_pending or evidence.records) and all(
                    native_access_class(plan.name(step.action)) == "read" for step in plan.pending()
                ):
                    # Only optional lookups remain pending. The findings
                    # gathered already answer the question, and bouncing the
                    # reply back for "repair" only burns the call budget on
                    # searches the evidence cannot answer — on 30/12 a reply
                    # grounded in the user's own notes was withheld twice
                    # while the loop re-ran price queries the listings never
                    # had, and the raw summary went out instead. Deliver now:
                    # the model's synthesis when it actually answered the
                    # user, the grounded findings for a bare acknowledgement.
                    grounded = plan.finish("", include_results=True)
                    reply = without_execution_claims(str(emission.get("reply") or "").strip())
                    spoken = reply if len(reply.split()) > 3 else grounded
                    if not spoken.strip():
                        spoken = grounded or reply
                    if spoken.strip():
                        # The withheld emission was never appended to
                        # history; record what the user actually heard so
                        # the next turn sees the delivered answer.
                        host._history_for(self.satellite).append(
                            {"role": "assistant", "content": json.dumps({"reply": spoken})}
                        )
                        host._record_spoken(spoken)
                        return spoken
                # Allow one targeted correction per observation, instead of
                # repeatedly asking for a new answer with unchanged evidence.
                if iteration < MAX_AGENT_CALLS_PER_TURN - 1 and plan.request_reply_repair():
                    continue
                if translation_pending and not evidence.records:
                    return response("agent_translation_unavailable")
                # An unfinished optional lookup does not make the answer
                # "incomplete": the findings already gathered can answer the
                # question. Only pending operations the user asked to run
                # justify an incomplete-work notice.
                if any(native_access_class(plan.name(step.action)) != "read" for step in plan.pending()):
                    spoken = plan.finish(response("agent_steps_incomplete"), include_results=True)
                else:
                    spoken = plan.finish("", include_results=True)
                    if not spoken.strip():
                        spoken = without_execution_claims(str(emission.get("reply") or "").strip())
                host._record_spoken(spoken)
                return spoken

            if emission.get("actions"):
                # Store the plan, not a model-authored outcome written before
                # execution. Only the actual tool observations establish results.
                emission = {key: value for key, value in emission.items() if key not in {"reply", "delivery"}}
                emission_text = json.dumps({"actions": emission["actions"]})

            host._history_for(self.satellite).append(
                {"role": "assistant", "content": emission_text}
            )
            host._trim_history()

            # Emit a `plan` event so dashboards can show what the agent decided.
            # Later emissions revise arguments or resume independent work;
            # pending goals in the previous plan remain tracked separately.
            host._emit_agent_event(
                "plan",
                emission,
                source=source,
                replan=(iteration > 0),
            )

            # Reply branch — agent's final spoken answer.
            if "reply" in emission:
                reply = (emission.get("reply") or "").strip()
                if requests_translation(user_prompt) and evidence.records:
                    # Do not let a translation model invent or alter action
                    # outcomes. Preserve the actual observation and be explicit
                    # that the requested translation was not provided.
                    return plan.finish(response("agent_translation_unavailable"), include_results=True)
                # A single quick search may use its focused summary verbatim.
                # Mixed plans must compose from all tool findings instead.
                non_search_results = any(
                    step.result is not None and not intents.is_web_search(step.action.get("intent"))
                    for step in plan.steps
                )
                if not requests_translation(user_prompt) and not non_search_results and len(search.summaries) == 1 and (grounded := search.summaries[0]):
                    if evidence.records:
                        grounded = ". ".join(search.output_parts([evidence.response()]))
                    reply = plan.finish(grounded)
                    turn_history = host._history_for(self.satellite)
                    if turn_history:
                        turn_history[-1] = {"role": "assistant", "content": json.dumps({"reply": reply})}
                    return reply
                if evidence.records:
                    # Once an operation ran, even a reply written after a
                    # replan cannot replace its observation. Keep a composed
                    # answer for a separate lookup after a successful batch.
                    composed = any(
                        planned.key in lookup_composed and planned.status == "completed"
                        for planned in plan.steps
                    )
                    if composed and all(planned.status == "completed" for planned in plan.steps):
                        reply = without_execution_claims(reply)
                        if not note_written:
                            # A save/memory promise or unfulfilled
                            # acknowledgement tacked onto an unrelated
                            # operation's answer is as unfounded as one on a
                            # plain turn; keep only the factual sentences.
                            reply = strip_unwritten_memory_claims(reply, prompt=user_prompt)
                    else:
                        reply = ""
                    reply = plan.finish(
                        reply or ("" if plan.output() else evidence.response()),
                        include_results=True, composed=bool(reply),
                    )
                    turn_history = host._history_for(self.satellite)
                    if turn_history:
                        turn_history[-1] = {"role": "assistant", "content": json.dumps({"reply": reply})}
                    return reply
                if claims_execution(reply):
                    turn_history = host._history_for(self.satellite)
                    # Remove the unspoken fabrication before any recovery call.
                    if turn_history:
                        turn_history.pop()
                    logger.warning("Withheld model execution claim (operations=%d)", len(evidence.records))
                    if claims_research_execution(reply) and evidence.research_records:
                        reply = evidence.research_response()
                    elif evidence.repairs == 0 and iteration < MAX_AGENT_CALLS_PER_TURN - 1:
                        evidence.repairs += 1
                        pending_repairs.append({
                            "role": "tool", "name": "reply_guard", "content": REPAIR,
                        })
                        host._emit_agent_event("observation", {"intent": "reply_guard", "result": REPAIR}, source=source)
                        continue
                    else:
                        reply = response("agent_confirmation_failed")
                    reply = plan.finish(reply, include_results=bool(search.latest))
                    turn_history.append({"role": "assistant", "content": json.dumps({"reply": reply})})
                    return reply
                # "Noted / I've saved that / I'll remember that" with no write
                # this turn is the same class of fabrication as a device claim:
                # withhold it and give the model one chance to actually save the
                # instruction or answer honestly. note_written is set only when a
                # note-write tool really dispatched. A claim that survives the
                # repair — or that arrives with no repair headroom — is never
                # delivered: it falls back to the canned confirmation, exactly
                # like a repeated device claim.
                if not note_written and claims_unrecorded_memory_save(reply, prompt=user_prompt):
                    if save_claim_repair_attempted or iteration >= MAX_AGENT_CALLS_PER_TURN - 1:
                        logger.warning(
                            "Withheld repeated unfounded memory-save claim turn_id=%s",
                            self.turn_id,
                        )
                        reply = response("agent_confirmation_failed")
                    else:
                        save_claim_repair_attempted = True
                        turn_history = host._history_for(self.satellite)
                        # Remove the unspoken fabrication before the repair call.
                        if turn_history:
                            turn_history.pop()
                        logger.warning(
                            "Withheld memory-save claim without an executed write turn_id=%s",
                            self.turn_id,
                        )
                        host._emit_agent_event(
                            "observation", {"intent": "reply_guard", "result": MEMORY_SAVE_CLAIM_REPAIR}, source=source,
                        )
                        pending_repairs.append({
                            "role": "tool", "name": "reply_guard", "content": MEMORY_SAVE_CLAIM_REPAIR,
                        })
                        continue
                # The model composed this answer from its observations. Failed
                # steps are diagnostic detail for the log and turn trace, not
                # canned noise to tag onto the reply; the model can still
                # mention a failure itself when it matters.
                reply = plan.finish(
                    intents.strip_unfounded_save_claim(reply, note_written),
                    composed=True,
                )
                if source == "voice" and (target_language := requested_output_language(user_prompt)):
                    if getattr(host, "_turn_local", None) is not None:
                        host._turn_local.response_language = target_language
                turn_history = host._history_for(self.satellite)
                if turn_history:
                    turn_history[-1] = {"role": "assistant", "content": json.dumps({"reply": reply})}
                return reply

            actions = emission["actions"]
            batch = plan.stage(actions[:3])

            # Hallucinated-tool guard (direct registry match, not a heuristic
            # read of the observation): block the turn up front (before
            # dispatching the valid ones, so no partial side effects) and
            # speak a canned "can't do that" instead of letting it replan
            # into a fabrication. The gate records the typed block reason.
            verdict = gate.unknown_tools(actions[:3])
            if not verdict.allowed:
                logger.warning(
                    "Agent called unregistered tool(s) %s; blocking fabrication",
                    list(verdict.intents),
                )
                host._emit_agent_event(
                    "observation",
                    {
                        "intent": verdict.intent,
                        "result": f"Blocked: tool {verdict.intent!r} is not available.",
                    },
                    source=source,
                )
                return plan.finish(host._speak_tool_unavailable_fallback(
                    session, source, satellite_id=self.satellite_id
                ), include_results=True)

            # Dispatch each action in order. Stop on the first replan trigger.
            replan = False
            for planned_step in batch:
                if session is not None and session.cancelled:
                    return ""
                action = planned_step.action
                if planned_step.needs_revision:
                    replan = True
                    break
                intent_name = tool_registry.canonical_name(action.get("intent", "")) or action.get("intent", "?")
                logger.debug(f"Dispatching action: {action}")
                host._emit_agent_event(
                    "step",
                    {
                        "intent": intent_name,
                        "args": action.get("args", []),
                    },
                    source=source,
                )

                # Per-turn idempotent web search: if this exact retrieval
                # already ran this turn (query AND profile/category/time
                # range/page), reuse the cached summary instead of paying for
                # another SearXNG round-trip + summarise.
                search_query = None
                cached_step = None
                if intents.is_web_search(intent_name):
                    search_query = search_cache_key(action.get("args") or [])
                    cached_step = search.cached(search_query)

                web_summarised = False
                reused = False
                prior_result = plan.cached(planned_step)
                if prior_result is not None and not intents.is_web_search(intent_name):
                    step = prior_result
                    reused = True
                    logger.debug("Reusing prior outcome; not repeating a completed or uncertain action")
                elif cached_step is not None:
                    logger.debug("Reusing cached web summary for repeated query")
                    step = cached_step
                    web_summarised = True
                    reused = True
                    # Cache entries only exist for answered lookups, so the
                    # status is known without re-summarising.
                    topics.note_result(search_query, answered=True)
                    telemetry_event(
                        "search_summary", turn_id=self.turn_id, status="answered",
                        chars=len(cached_step.text), cache=True, iteration=iteration,
                    )
                else:
                    # A web search blocks on a SearXNG round-trip that can run
                    # many seconds (engine timeouts / rate-limits). Play the
                    # context stall BEFORE dispatch so the user hears
                    # "searching the web" during the lookup itself, not after
                    # it lands (the summarise step that follows is only ~1s).
                    if (intents.is_web_search(intent_name) or intent_name == SCORES_TOOL) and host.web_search_stall_cache:
                        if current_response_language.get() == "en":
                            chunks, sr = random.choice(host.web_search_stall_cache)
                            host.play_chunks(chunks, sr, session=session or host.tts_session)
                        else:
                            host._play_random_ack(session or host.tts_session, cache=host.web_search_stall_cache)
                        if session is not None and session.cancelled:
                            return ""
                    elif intents.is_note_write(intent_name) and host.note_write_stall_cache:
                        if current_response_language.get() == "en":
                            chunks, sr = random.choice(host.note_write_stall_cache)
                            host.play_chunks(chunks, sr, session=session or host.tts_session)
                        else:
                            host._play_random_ack(session or host.tts_session, cache=host.note_write_stall_cache)
                        if session is not None and session.cancelled:
                            return ""
                    elif intent_name == "play_song":
                        _play_music_search_ack(host, session)
                    if intent_name == "deep_think":
                        args, kwargs = intents.coerce_args(action.get("args"))
                        proposed_task = kwargs.get("query", args[0] if args else "")
                        title = kwargs.get("title", args[1] if len(args) > 1 else "")
                        objective = contextual_research or user_prompt
                        if contextual_request and not contextual_research:
                            has_prior_user = any(item.get("role") == "user" for item in prior_history)
                            if (not isinstance(proposed_task, str) or is_unresolved_task_reference(proposed_task)
                                    or not has_prior_user
                                    or (research_uses_conversation(proposed_task)
                                        and proposed_task.strip() == user_prompt.strip())):
                                spoken = response("thinking_topic_required")
                                host._record_spoken(spoken)
                                return spoken
                            objective = proposed_task.strip()
                        brief = prepare_research_brief(
                            user_prompt, objective, title if isinstance(title, str) else "",
                            prior_history if contextual_request or contextual_research else [],
                        )
                        action = {**action, "args": [objective]}
                    telemetry_event(
                        "tool_dispatch", turn_id=self.turn_id, iteration=iteration,
                        intent=action.get("intent"), source=source,
                    )
                    _t_dispatch = time.monotonic()
                    # Single typed boundary: handle_action runs the tool,
                    # classify_step maps any leading sentinel to a StepKind so
                    # the rest of the loop routes on the kind, not the raw text.
                    handoff_token = (
                        set_handoff({"research_brief": brief})
                        if intent_name == "deep_think" else None
                    )
                    try:
                        step = intents.classify_step(_dispatch_with_timer_language(
                            host, source, user_prompt, first_emission if iteration == 0 else None, action
                        ))
                    finally:
                        if handoff_token is not None:
                            reset_handoff(handoff_token)
                    # Record a genuine note write (dispatched and didn't bounce
                    # to a reactive question / error) so the reply guard knows a
                    # save really happened.
                    if intents.is_note_write(intent_name) and step.kind is StepKind.NORMAL and not step.should_replan:
                        note_written = True
                    if stats is not None:
                        stats.tool_dispatches += 1
                        if action.get("intent") in NOTE_SEARCH_INTENTS:
                            stats.retrieval_seconds = (stats.retrieval_seconds or 0.0) + (
                                time.monotonic() - _t_dispatch
                            )
                            chunks = notes.last_retrieval.pop("chunks", None)
                            if chunks is not None:
                                stats.retrieval_chunks = chunks

                    # Inline summariser: web search returns kilobytes of raw
                    # HTML snippets. Compress them into a short spoken answer
                    # with a focused SLM call BEFORE the agent's next view of
                    # history. (The "searching the web" stall already played
                    # before dispatch above, covering the slower lookup.)
                    if step.kind is StepKind.WEB_SEARCH:
                        logger.debug("Summarising web search payload")
                        if session is not None and session.cancelled:
                            return ""
                        # Searching has already announced itself before the
                        # SearXNG request. If the summary model stalls, give
                        # bounded search-specific progress rather than piling
                        # generic "Aha" acknowledgements onto the response.
                        try:
                            if sports_score_required and sports_tool == "external_information":
                                from utils.local_time import today

                                step = dated_score_search(
                                    step, user_prompt, required_live_fact.sports_window, today(),
                                )
                            # Medical/health lookups summarise with thinking mode
                            # and a larger budget: untrusted snippets must be
                            # weighed against clinical source authority (the
                            # summariser reads current_medical_lookup).
                            medical_token = (
                                current_medical_lookup.set(True)
                                if required_live_fact is not None and required_live_fact.medical
                                else None
                            )
                            try:
                                summary = search.summarise(
                                    step.text, summariser=host._summarise_search_result,
                                    watchdog=ThinkingWatchdog,
                                    clips=host.web_search_stall_cache if current_response_language.get() == "en" else [],
                                    play_chunks=host.play_chunks, session=session or host.tts_session,
                                    sink=getattr(host._turn_local, "sink", None),
                                    tts_active_event=getattr(
                                        host._turn_local, "tts_active_event", None
                                    ),
                                    cancel_check=cancel_check, stats=stats,
                                ) if step.text else response(live_lookup_fallback)
                            finally:
                                if medical_token is not None:
                                    current_medical_lookup.reset(medical_token)
                        except RemoteUnreachable as e:
                            logger.warning(
                                "%s mid-turn; regex-only: %s", _llm_unavailable_label(host), e
                            )
                            host._note_llm_remote_status(False, str(e))
                            # The tools already ran. Never redispatch the regex
                            # plan (especially mutations) to degrade gracefully.
                            summary = response("agent_summary_failed")
                        except Exception:
                            logger.exception("Search summarisation failed; retaining sources and pending work")
                            summary = response("agent_summary_failed")
                        if session is not None and session.cancelled:
                            return ""
                        # Replace the raw payload with the summary; the loop
                        # still forces a replan via web_summarised below.
                        step = search.accept(search_query, summary, step)
                        web_summarised = True
                        # A topic whose search answered is no longer on a
                        # refinement budget; a failing one spends it here.
                        topics.note_result(search_query, answered=search.last_status == "answered")
                        # Content-free lookup outcome: contract status and the
                        # delivered answer length, never the query or content.
                        telemetry_event(
                            "search_summary", turn_id=self.turn_id,
                            status=search.last_status, chars=len(step.text),
                            cache=False, iteration=iteration,
                        )

                if sports_score_required and intent_name == sports_tool and step.should_replan and step.in_output:
                    step = replace(step, text=response(live_lookup_fallback))
                history_text = step.text
                if iteration == 0 and first_emission is not None and not reused:
                    step = _localized_fastpath_step(host, source, user_prompt, first_emission, action, step)
                step = _localized_ha_error(host, user_prompt, first_emission if iteration == 0 else None, action, step)
                step = _localized_timer_step(host, user_prompt, first_emission if iteration == 0 else None, action, step)
                if step.raw_text is None:
                    step = _localized_time_step(action, step)
                if intent_name == "get_current_time" and isinstance(step.operation_outcome, OperationOutcome):
                    outcome = step.operation_outcome
                    if outcome.success is True and outcome.code == "current_time":
                        checked_time = outcome.values["datetime"]
                plan.record(planned_step, step, reused=reused)
                if not reused:
                    self._trace_light_action(action, step)
                    evidence.record({**action, "intent": intent_name}, step)
                    if len(emission.get("actions", [])) == 1:
                        _record_fastpath_light_context(self.satellite, self.ha_area, action, step)
                host._history_for(self.satellite).append(
                    {
                        "role": "tool",
                        "name": action.get("intent", "?"),
                        "content": history_text,
                        **({"ha_area": self.ha_area} if intent_name in {"turn_on", "turn_off"} else {}),
                    }
                )
                observation = {"intent": action.get("intent", "?"), "result": step.text}
                if step.text != history_text:
                    observation["raw_result"] = history_text
                if step.artifact is not None:
                    observation["artifact"] = step.artifact
                host._emit_agent_event("observation", observation, source=source)
                operation = step.operation_outcome
                if (isinstance(operation, OperationOutcome) and operation.success is False
                        and operation.repair_hint and not reused and planned_step.id not in argument_repairs
                        and iteration < MAX_AGENT_CALLS_PER_TURN - 1):
                    argument_repairs.add(planned_step.id)
                    argument_repair = (
                        f"Step {planned_step.id} ({intent_name}) rejected its arguments before taking effect. "
                        f"{operation.repair_hint} Check the original request and repair this step once "
                        f"using step_id {planned_step.id}. Keep the same requested target and operation. "
                        "If you cannot identify the correct arguments, report the failure. Do not claim success."
                    )
                    plan.defer(batch, planned_step)
                    replan = True
                    break
                # Deliberate work owns the research plan. Do not let a bundled
                # foreground search or paper lookup race it and speak an
                # unrelated result before the background report is ready.
                if intent_name == "deep_think":
                    if step.should_replan:
                        plan.defer(batch, planned_step)
                        replan = True
                        break
                    remaining = batch[batch.index(planned_step) + 1:]
                    independent = [later for later in remaining if later.action.get("depends_on") == []]
                    for later in remaining:
                        if later not in independent:
                            later.status = "blocked"
                            later.needs_revision = True
                            later.reason = "This step awaits the background research report."
                    if independent:
                        continue
                    spoken = (
                        step.text.strip() or response("research_started")
                    )
                    spoken = plan.finish("", include_results=True) or spoken
                    host._record_spoken(spoken)
                    return spoken
                # A data-lookup tool returns raw records (a state-change dump, a
                # conversation transcript, note chunks), not a spoken answer.
                # Hand the result — now in history above — back for one composing
                # replan so the agent answers the actual question from it, rather
                # than the verbatim path reading the whole dump aloud. Each
                # distinct lookup is composed once, even in a multi-lookup plan.
                lookup_replan = (
                    planned_step.key not in lookup_composed
                    and step.kind is StepKind.NORMAL
                    and intents.is_lookup(intent_name)
                )
                translation_replan = (
                    requests_translation(user_prompt) and not web_summarised
                    and (intent_name in {"get_current_time", "date_of"} or native_access_class(intent_name) == "read")
                    and not evidence.records and planned_step.key not in lookup_composed
                    and step.kind is StepKind.NORMAL
                )
                # A web search always hands control back to the agent: its
                # summary is now in history, so the agent decides the next
                # move (another search, a follow-up tool, or a reply) from
                # the actual findings. The suffix remains pending: dependent
                # arguments must be re-decided, but its goals are not dropped.
                dependent_replan = any(
                    planned_step.id in later.dependencies
                    and plan.name(later.action) != "deep_think"
                    and (later.action.get("depends_on") or plan.name(later.action) in NOTE_WRITE_TOOLS)
                    for later in batch[batch.index(planned_step) + 1:]
                )
                # A single answered, sufficient summary from a search-only plan
                # with no pending work can be delivered directly. The replan
                # generation it would trigger only paraphrases the summary —
                # the reply branch already delivers a lone search summary
                # verbatim. Anything else (mixed plans, shortfalls, conflicts,
                # follow-up actions, sports verification, translation) keeps
                # the replan path.
                search_only_plan = all(
                    intents.is_web_search(plan.name(staged.action)) for staged in plan.steps
                )
                if (web_summarised and not step.should_replan and search_only_plan
                        and search.last_status == "answered" and len(search.summaries) == 1
                        and not plan.pending() and not dependent_replan
                        and not sports_score_required
                        and not requests_translation(user_prompt)
                        and not wants_follow_up_action(user_prompt)):
                    spoken = plan.finish(search.summaries[0])
                    host._record_spoken(spoken)
                    return spoken
                if web_summarised or step.should_replan or lookup_replan or translation_replan or dependent_replan:
                    if web_summarised and requests_translation(user_prompt):
                        translation_pending = True
                    if lookup_replan or translation_replan:
                        lookup_composed.add(planned_step.key)
                    if translation_replan:
                        translation_pending = True
                        host._history_for(self.satellite).append({
                            "role": "tool", "name": "translation_request",
                            "content": "Answer in the user's requested language using the actual tool observations. Preserve their facts and failures. Do not repeat completed tool calls.",
                        })
                    replan = True
                    plan.defer(batch, planned_step)
                    break
            host._trim_history()

            if replan:
                # Reactive question: (HA 400/404, multi-event calendar) or
                # error — re-call the agent with observations in history.
                # No stall here; the agent's next call is usually <1s
                # because the input is small. `User question:` payloads
                # are intercepted earlier by the inline summariser.
                continue

            if plan.pending():
                continue

            if required_live_fact and _live_fact_step(plan, required_live_fact) is None:
                if request_live_fact_repair(iteration):
                    continue
                if request_memory_framing(iteration):
                    continue
                return plan.finish(response(live_lookup_fallback), include_results=bool(evidence.records))

            # No further replan requested. NORMAL includes plain-string failures;
            # operation confirmations must therefore preserve actual tool output,
            # never replace it with model-authored delivery/bundled prose.
            if evidence.records:
                notice = response("agent_translation_unavailable") if requests_translation(user_prompt) else ""
                spoken = plan.finish(notice, include_results=True) or evidence.response()
                host._record_spoken(spoken)
                return spoken
            unclassified_result = any(
                planned.result is not None and plan.name(planned.action) not in {"get_current_time", "date_of"}
                and native_access_class(plan.name(planned.action)) != "read"
                for planned in plan.steps
            )
            if requests_translation(user_prompt) and unclassified_result:
                # An unclassified tool is not safe to reinterpret or repeat.
                # Keep its observation and explicitly disclose the missing translation.
                spoken = plan.finish(response("agent_translation_unavailable"), include_results=True)
                host._record_spoken(spoken)
                return spoken
            # All completed batches are rendered from observations, including
            # read-only tools. Model text bundled with a plan predates execution.
            spoken = ". ".join(plan.output())
            if not spoken:
                spoken = response("agent_confirmation_failed")
            spoken = plan.finish(intents.strip_unfounded_save_claim(spoken, note_written))
            host._record_spoken(spoken)
            return spoken

        # Cap exhausted.
        logger.warning(f"Hit MAX_AGENT_CALLS_PER_TURN={MAX_AGENT_CALLS_PER_TURN}")
        # If we researched something, speak the findings instead of a flat
        # apology — the lookup succeeded even though the agent never settled.
        if translation_pending and not evidence.records:
            return response("agent_translation_unavailable")
        if spoken := plan.finish("", include_results=True):
            host._record_spoken(spoken)
            return spoken
        return response("agent_failed")

    def _generate_agent_reply(self, history, cascade, *, plan_active, final_iteration=False, **prompt_options):
        from .personal_guidance import matching, style

        host = self.host
        user_prompt = prompt_options.get("user_prompt") or ""
        preference = style(user_prompt, self.source)
        # Self-learning layer (R1): playbooks this question wakes ride on the
        # per-call system prompt only — never history, never the cached
        # prompt, same discipline as the budget hint. A non-matching turn
        # pays a regex and a token scan, nothing more.
        playbooks = matching(user_prompt) if user_prompt else []
        self._injected_playbook_triggers = [playbook["trigger"] for playbook in playbooks]
        playbook_block = get_personal_playbooks_context(playbooks)
        # Memory layer (on by default, `facts.always: false` opts out): the
        # bounded facts block rides the per-call system prompt the same way —
        # never history, never the cached prompt; fastpaths never reach here.
        facts_block = get_facts_always_context()
        # Ephemeral budget layer: when the call budget is nearly spent, tell
        # the model to synthesise from the evidence already gathered instead of
        # starting tool work it cannot finish. Appended to the per-call system
        # prompt only — never to history or the cached prompt.
        budget_hint = get_budget_synthesis_hint() if final_iteration else ""

        def generate(model):
            # Each client gets its own prompt budget and disposable history.
            # The declared scaling label travels on the client the cascade
            # selected, so a capable tier's prompt is built for it without
            # any model-name inference.
            return host._generate_with_context_recovery(
                user_prompt=None, grammar=host.grammar, history=list(history),
                system_prompt=get_agent_system_prompt(
                    host.wakeword_name, context_tokens=getattr(model, "context_tokens", None),
                    capability=getattr(model, "_fulloch_capability", "compact"),
                    **prompt_options,
                ) + preference + playbook_block + facts_block + budget_hint,
                cancel_check=self.cancel_check, stats=self.stats,
                **({"model": model} if cascade is not None else {}),
            )

        if cascade is None:
            return generate(getattr(host, "slm_model", None))
        # Research-shaped turns prefer a declared capable tier when one is
        # ready; quick single-domain turns keep the first-ready compact tier.
        # Single-tier installs: the preference reorders nothing.
        prefer = research_prefer(
            prompt_options.get("user_prompt"),
            plan_active=plan_active,
            profile=prompt_options.get("profile") or "full",
        )
        return cascade.generate(generate, stats=self.stats, cancel_check=self.cancel_check,
                                allow_retry=not plan_active, prefer=prefer)

    def _run_basic(self, user_prompt, first_emission):
        """Try Laya at most once after a deterministic miss, never after a tool."""
        host, stats = self.host, self.stats
        routed = False
        router = getattr(host, "laya_router", None)
        if (first_emission is None and getattr(host, "laya_enabled", False)
                and not requests_translation(user_prompt) and not social_turn(user_prompt)):
            context = None
            if self.satellite_id in (None, "dashboard-text"):
                from utils.voice_fastpath import contextual_followup

                context = getattr(host, "_laya_context", None)
                first_emission = contextual_followup(user_prompt, context)
            if first_emission is None and router is not None:
                started = time.monotonic()
                try:
                    first_emission = router.route(user_prompt, context=context) if context else router.route(user_prompt)
                    if first_emission and unrequested_action(
                        first_emission.get("actions", []), user_prompt, [], tool_registry, laya_context=context,
                    ):
                        first_emission = None
                    routed = first_emission is not None
                except Exception:
                    first_emission = None
                    logger.exception("Laya routing failed; using CPU fallback")
                finally:
                    if stats is not None:
                        stats.laya_seconds = time.monotonic() - started
        if self.cancel_check and self.cancel_check():
            return ""
        if stats is not None:
            stats.route = "laya" if routed else ("regex" if first_emission is not None else "no_llm")
        return self._run_without_llm(user_prompt, first_emission)

    def _remote_llm_unavailable_fallback(self, host) -> str:
        fallback = getattr(host, "_remote_llm_unavailable_fallback", None)
        if fallback is not None:
            return fallback(self.session, self.source, satellite_id=self.satellite_id)
        return host._speak_llm_error_fallback(
            self.session, self.source, satellite_id=self.satellite_id
        )

    def _run_without_llm(self, user_prompt: str, first_emission, unavailable_fallback=None) -> str:
        """Regex-only turn for `llm.backend: none` — never calls the SLM.

        A `catchAll` match dispatches its action(s) and speaks the joined
        tool output (a regex `{"reply": ...}` like the notes-refusal is spoken
        directly). Anything that would normally replan into the SLM — an
        unresolved-entity / error `Reactive question:` sentinel, a web search,
        or `deep_think` — can't proceed without a model, so it (and an outright
        miss) uses the caller's configured unavailable-model fallback.
        """
        host = self.host
        session = self.session
        source = self.source

        def fallback() -> str:
            if unavailable_fallback is not None:
                return unavailable_fallback()
            return host._speak_no_ai_fallback(session, source, satellite_id=self.satellite_id)

        if first_emission is None:
            return fallback()

        host._history_for(self.satellite).append(
            {"role": "assistant", "content": json.dumps(first_emission)}
        )
        host._trim_history()
        host._emit_agent_event("plan", first_emission, source=source)

        if "reply" in first_emission:
            reply = (first_emission.get("reply") or "").strip()
            return reply or fallback()

        actions = first_emission.get("actions") or []
        if not actions:
            return fallback()

        plan = TurnPlan(tool_registry, native_access_class)
        batch = plan.stage(actions[:3])
        needs_model = False
        reactive_parts = []
        for planned_step in batch:
            if session is not None and session.cancelled:
                return ""
            if planned_step.needs_revision:
                continue
            action = planned_step.action
            intent_name = tool_registry.canonical_name(action.get("intent", "")) or action.get("intent", "?")
            host._emit_agent_event(
                "step",
                {
                    "intent": intent_name,
                    "args": action.get("args", []),
                },
                source=source,
            )
            if intent_name == "play_song":
                _play_music_search_ack(host, session)
            if intent_name == "deep_think":
                step = intents.StepResult(StepKind.ERROR, response("agent_research_needs_model"), False)
                needs_model = True
            else:
                step = plan.cached(planned_step) or intents.classify_step(
                    _dispatch_with_timer_language(host, source, user_prompt, first_emission, action)
                )
            observed_text = step.text
            step = _localized_fastpath_step(host, source, user_prompt, first_emission, action, step)
            step = _localized_ha_error(host, user_prompt, first_emission, action, step)
            step = _localized_timer_step(host, user_prompt, first_emission, action, step)
            if step.raw_text is None:
                step = _localized_time_step(action, step)
            if step.kind is StepKind.WEB_SEARCH:
                # Raw source blobs cannot be spoken without a summariser.
                step = intents.StepResult(StepKind.ERROR, response("agent_web_needs_model"), False,
                                          artifact=step.artifact, outcome=step.outcome)
                needs_model = True
            if step.kind is StepKind.ERROR:
                needs_model = True
            plan.record(planned_step, step)
            self._trace_light_action(action, step)
            if len(actions) == 1:
                _record_fastpath_light_context(self.satellite, self.ha_area, action, step)
            host._history_for(self.satellite).append(
                {
                    "role": "tool",
                    "name": intent_name,
                    "content": observed_text,
                    **({"ha_area": self.ha_area} if intent_name in {"turn_on", "turn_off"} else {}),
                }
            )
            observation = {"intent": intent_name, "result": step.text}
            if step.raw_text is not None:
                observation["raw_result"] = step.raw_text
            if step.artifact is not None:
                observation["artifact"] = step.artifact
            host._emit_agent_event("observation", observation, source=source)
            if (step.kind is intents.StepKind.NORMAL and not step.should_replan
                    and self.satellite_id in (None, "dashboard-text")):
                record_context = getattr(host, "_record_laya_action", None)
                if record_context is not None:
                    record_context(user_prompt, action, step.text)
            # No SLM to replan with. A REACTIVE step still ran the tool and
            # produced a real observation (e.g. HA "couldn't find that entity")
            # — speak that directly rather than the generic "no AI" phrase, since
            # the tool didn't need AI. Other replan kinds (web search, deep_think,
            # summary, dispatch error) genuinely need the model → fall back.
            dependent_replan = any(
                planned_step.id in later.dependencies
                and (later.action.get("depends_on") or plan.name(later.action) in NOTE_WRITE_TOOLS)
                for later in batch[batch.index(planned_step) + 1:]
            )
            if step.should_replan or dependent_replan:
                if step.kind is intents.StepKind.REACTIVE:
                    reactive_parts.append(intents.reactive_to_speech(step.text))
                plan.defer(batch, planned_step)
        host._trim_history()

        parts = plan.output(include_lookups=True)
        parts.extend(part for part in reactive_parts if part not in parts)
        if needs_model and not parts:
            return plan.finish(fallback())
        spoken = plan.finish(" ".join(parts)) or fallback()
        host._record_spoken(spoken)
        return spoken
