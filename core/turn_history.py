"""Shared conversation policy.

Callers own the assistant's turn lock for the entire foreground turn, including
generation and retries. These functions mutate the supplied list in place so a
model request holding that list sees recovery edits. They never acquire the
non-reentrant turn lock themselves.
"""

import json
import logging
from collections.abc import Callable

from utils.prompts import context_budget

from .slm import ContextExhaustedError

logger = logging.getLogger(__name__)

# Full turn traces are kept during a turn; completed tool payloads retain only
# evidence of execution. Recovery preserves approximately the in-flight turn.
HISTORY_MAX_MESSAGES = 50
CONTEXT_TRIM_KEEP_MIN = 4
CHAT_SESSION_TIMEOUT_S = 1800.0
COMPACTED_TOOL_TRACE_MAX_CHARS = 160
CONTEXT_EXHAUSTED_REPLY = "I've lost some conversation context. Could you ask that again?"


def visible_chat_messages(events):
    """Project newest-first chat events, keeping a report link once."""
    report_links = set()
    for event in events:
        role = event.get("role")
        content = event.get("content")
        status = event.get("status")
        if role == "thinking" and status in ("FAILED", "CANCELLED"):
            link = event.get("partial_artifact_link")
            details = [event.get("stage"), event.get("error")]
            if not isinstance(link, str) or link not in report_links:
                details = [event.get("title") or event.get("task"), *details, link]
            description = " — ".join(value for value in details if isinstance(value, str) and value)
            content = f"Research job {status.lower()}: {description}"
            role = "assistant"
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue
        artifact = event.get("artifact")
        if role == "assistant" and isinstance(artifact, dict) and artifact.get("type") == "generated_report":
            label = "Saved partial research" if artifact.get("partial") else "Saved report"
            summary = artifact.get("summary")
            link = artifact.get("report_url")
            if isinstance(link, str) and link:
                report_links.add(link)
            details = (artifact.get("title"), summary if summary != content else None, link)
            content = "\n".join((content, label + ": " + " — ".join(
                value for value in details if isinstance(value, str) and value
            ))).strip()
        if content.strip():
            yield {"role": role, "content": content, "ts": event.get("ts")}


def exhausted_reply(history: list) -> str:
    logger.warning(
        "SLM context exhausted; clearing %d history entries and apologising", len(history)
    )
    history.clear()
    return CONTEXT_EXHAUSTED_REPLY


def trim(history: list, maximum: int) -> None:
    if len(history) > maximum:
        del history[:-maximum]


def compact(history: list, trace_limit: int) -> None:
    """Retain short tool evidence, replies and prose; discard planning scaffolding."""
    kept = []
    for message in history:
        role = message.get("role")
        if role == "tool":
            content = message.get("content") or ""
            if len(content) > trace_limit:
                message = {**message, "content": content[:trace_limit].rstrip() + "…"}
        elif role == "assistant":
            try:
                emission = json.loads(message.get("content") or "")
            except (TypeError, ValueError):
                emission = None
            if isinstance(emission, dict) and "reply" not in emission and "actions" in emission:
                # Keep the compact on/off action record alongside its tool
                # observation: a later "turn them back on" must be able to
                # resolve its target after completed-turn compaction.
                has_reversible_device_action = any(
                    isinstance(action, dict)
                    and action.get("intent") in {"turn_on", "turn_off"}
                    for action in emission.get("actions", [])
                )
                if not has_reversible_device_action:
                    continue
        kept.append(message)
    history[:] = kept


def _recent_turn_floor(history: list) -> int:
    """Index of the first user message of the two most recent turns.

    The two most recent user turns are the conversation the model is
    answering: shedding the previous Q&A while a protected tool scaffold
    survived left the model answering "no topic" to the prompt it was
    actually given (the docker-vm context-loss incident). Everything older
    stays sheddable or compressible.
    """
    users = [index for index, message in enumerate(history) if message.get("role") == "user"]
    if not users:
        return -1
    return users[-2] if len(users) >= 2 else users[-1]


def fit_prompt_history(
    history: list, *, system_prompt: str, user_prompt: str | None,
    context_tokens: int, output_reserve: int, margin: int | None = None,
    allow_estimated_overflow: bool = False,
    compress: Callable[[list], str | None] | None = None,
) -> int:
    """Deterministically shrink prior context before sending an overfull prompt.

    The two most recent user turns are never shed or compressed (see
    :func:`_recent_turn_floor`). ``compress`` is an optional summariser for
    the block that shedding would drop: it receives the sheddable messages
    and returns replacement context (or None to fall back to plain shedding).
    Tool traces are already compacted and stay protected, so only prose turns
    can be compressed.
    """
    def estimate(text: str) -> int:
        return max(1, (len(text.encode("utf-8")) + 2) // 3)

    def input_size() -> int:
        return estimate(system_prompt) + sum(
            estimate(str(message.get("content") or "")) + 8 for message in history
        ) + (estimate(user_prompt) + 8 if user_prompt else 0) + 32

    # The allowance formula belongs to utils.prompts.context_budget; this
    # function only decides which history entries to shed to fit it.
    allowance = context_budget(context_tokens, output_reserve=output_reserve, margin=margin)
    if input_size() <= allowance:
        return input_size()

    compact(history, COMPACTED_TOOL_TRACE_MAX_CHARS)
    # Repeated identical tool outcomes add no new evidence. Keep their latest
    # occurrence and preserve all user/assistant decisions and execution results.
    seen_tools = set()
    kept = []
    for message in reversed(history):
        if message.get("role") == "tool":
            key = (message.get("name"), message.get("content"))
            if key in seen_tools:
                continue
            seen_tools.add(key)
        kept.append(message)
    history[:] = reversed(kept)
    recent_floor = _recent_turn_floor(history)
    protected = {
        id(message) for index, message in enumerate(history)
        if index >= recent_floor
        or message.get("role") == "tool"
        or message.get("name") == "plan_progress"
        or any(term in str(message.get("content") or "").casefold()
               for term in ("decision:", "open task:", "pending task:", "execution outcome:"))
    }
    # Summarising compression: before silently shedding real conversational
    # content, give the caller's compressor one chance to replace the whole
    # sheddable block with a compact summary. Any failure (None, an exception)
    # falls through to the deterministic shed loop below, so compression can
    # never make a turn worse than the plain behaviour it replaces.
    if compress is not None:
        sheddable = {
            index for index, message in enumerate(history)
            if id(message) not in protected and index < recent_floor
        }
        if sheddable:
            block = [message for index, message in enumerate(history) if index in sheddable]
            try:
                summary = compress(block)
            except Exception:
                logger.exception("History compression failed; falling back to shedding")
                summary = None
            if summary is not None and str(summary).strip():
                summary_message = {"role": "system", "content": str(summary).strip()}
                protected.add(id(summary_message))
                history[:] = [
                    summary_message,
                    *(message for index, message in enumerate(history) if index not in sheddable),
                ]
                recent_floor = _recent_turn_floor(history)
    while input_size() > allowance:
        removable = next(
            (index for index, message in enumerate(history)
             if id(message) not in protected and index < recent_floor),
            None,
        )
        if removable is None:
            break
        del history[removable]
        recent_floor = _recent_turn_floor(history)
    size = input_size()
    if size > allowance:
        # Reserve + margin the allowance was carved out for; used only to
        # report what a fixed prompt would need beyond the history.
        reserve_and_margin = context_tokens - allowance
        if allow_estimated_overflow:
            # Byte-based estimates are useful for shedding old context, but
            # are not the model's tokenizer. A fixed prompt must not be refused
            # solely on this heuristic; let the server decide actual fit.
            logger.warning(
                "Estimated prompt budget exceeded: input=%d output=%d capacity=%d allowance=%d; "
                "deferring fixed-prompt admission to model tokenizer",
                size, output_reserve, context_tokens, allowance,
            )
            return size
        raise ContextExhaustedError(
            f"Fixed prompt requires approximately {size + reserve_and_margin} tokens; "
            f"context capacity is {context_tokens}."
        )
    return size


def shed_oldest(history: list, keep_minimum: int) -> bool:
    """Halve over-floor history while preserving the latest user request."""
    count = len(history)
    if count <= keep_minimum:
        return False
    current_user = next((message for message in reversed(history) if message.get("role") == "user"), None)
    drop = max(2, (count - keep_minimum + 1) // 2)
    del history[:drop]
    while len(history) > keep_minimum and history[0].get("role") != "user":
        del history[0]
    if current_user is not None and not any(message is current_user for message in history):
        history.insert(0, current_user)
    logger.info(
        "Context overflow: shed %d oldest history entries, %d remain",
        count - len(history),
        len(history),
    )
    return True


def generate_with_recovery(
    model, *, conversation: list, generate, keep_minimum: int, background_active: bool, **kwargs
) -> str:
    """Retry under the caller-owned turn lock, retaining the current question.

    A foreground timeout must not restart the shared server under a durable
    background request. An oversized current request is retried once at the
    floor, then its ContextExhaustedError is allowed to reach the caller.
    """
    kwargs.setdefault("recover_on_failure", not background_active)
    history = kwargs.get("history")
    if history is None:
        history = conversation
    cleared_history = False
    while True:
        try:
            return generate(model, **kwargs)
        except ContextExhaustedError:
            if shed_oldest(history, keep_minimum):
                continue
            if cleared_history:
                raise
            logger.warning(
                "Context overflow persists at history floor; clearing history and retrying turn"
            )
            current_user = next(
                (message.copy() for message in reversed(history) if message.get("role") == "user"),
                None,
            )
            history.clear()
            if current_user is not None:
                history.append(current_user)
            cleared_history = True
