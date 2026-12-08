"""Time and timer/alarm tools. (Weather lives in the Home Assistant tool.)"""

import os
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import utils.local_time as _local_time
from core.satellite_context import (
    current_conversation_id,
    current_timer_response_intents_dir,
    current_timer_response_language,
)
from utils.duration import parse_duration
from utils.number_words import number_words

from .tool_registry import OutcomeText, tool

MAX_ACTIVE_TIMERS = 32
MAX_TIMER_SECONDS = 7 * 24 * 60 * 60
active_timers: Dict[str, threading.Timer] = {}
_timers_lock = threading.Lock()

# Injected by Assistant._load_models so a completed timer can speak its
# reminder through the WebSocket satellite. The local-soundcard beep path is
# gone with sounddevice; Assistant.speak_proactive(alarm=True) plays a
# pre-rendered alert tone (data/wav/alarm.wav) over the same satellite sink
# before the spoken reminder.
_speak_proactive = None


def set_speak_callback(fn) -> None:
    global _speak_proactive
    _speak_proactive = fn


def _parse_duration(duration_str: str) -> int:
    """Parse a timer duration; shared by create and extend operations."""
    return parse_duration(duration_str)


def _format_duration(seconds: int) -> str:
    """Format a duration without losing its minute/second remainder."""
    parts = []
    for unit, size in (("hour", 3600), ("minute", 60), ("second", 1)):
        value, seconds = divmod(seconds, size)
        if value:
            parts.append(f"{value} {unit}{'' if value == 1 else 's'}")
    return " ".join(parts) or "0 seconds"


def _timer_artifact() -> dict:
    """Return the bounded, UI-only timer state without changing spoken text."""
    now = time.time()
    with _timers_lock:
        timers = list(_chat_timers().items())
    entries = []
    for timer_id, timer in timers[:MAX_ACTIVE_TIMERS]:
        ends_at = timer.start_time + timer.interval
        entries.append(
            {
                "id": timer_id,
                "label": str(getattr(timer, "reminder", None) or "Timer")[:120],
                "ends_at": round(ends_at),
                "duration": round(timer.interval),
                "remaining": max(0, round(ends_at - now)),
            }
        )
    return {"type": "timers", "timers": entries}


def _chat_timers() -> dict:
    """Return a snapshot of the current chat's timers with the lock held."""
    chat_id = current_conversation_id.get()
    return {key: timer for key, timer in active_timers.items()
            if getattr(timer, "conversation_id", None) == chat_id}


def _year_words(y: int) -> str:
    """Use the conventional split-year pronunciation for English speech."""
    if y < 1000 or y > 2999:
        return number_words(y)
    century, rest = divmod(y, 100)
    if rest == 0:
        return f"{number_words(century)} hundred"
    if rest < 10:
        return f"{number_words(century)} oh {number_words(rest)}"
    return f"{number_words(century)} {number_words(rest)}"


@tool(
    name="get_current_time",
    description="Get the current date and time",
    aliases=["time", "what_time_is_it", "get_time"],
)
def get_current_time() -> str:
    """Current date and time, fully spelled out in words.

    Emitting words rather than digits ("twenty-first" not "21", "twenty
    twenty-six" not "2026") lets ASR re-transcribe the assistant's own
    voice to text that matches `_last_spoken_text` — so the self-echo
    suppressor in core/assistant.py catches the AEC residue cleanly and
    the time response can't loop back as a fake follow-up turn.
    """
    now = _local_time.now()
    from core.satellite_context import current_response_language

    language = current_response_language.get()
    if language.replace("_", "-").split("-", 1)[0].lower() != "en":
        from babel.core import UnknownLocaleError

        from core.satellite_context import current_response_intents_dir
        from core.text_utils import spoken_for_tts
        from utils.fastpath_responses import format_local_datetime, load_responses, render_response

        try:
            values = format_local_datetime(now, language)
            seed = Path(os.environ.get("FULLOCH_SEED_DIR", "/app/seed")) / "intents"
            if not seed.is_dir():
                seed = Path(__file__).resolve().parent.parent / "data" / "intents"
            text = None
            base = language.replace("_", "-").split("-", 1)[0]
            for candidate in dict.fromkeys((language, base)):
                for directory in (current_response_intents_dir.get(), seed):
                    text = render_response(load_responses(directory, candidate), "current_date_and_time", "success", values)
                    if text:
                        break
                if text:
                    break
            if text:
                return OutcomeText(spoken_for_tts(text, language), success=True,
                                   code="current_time", values={"datetime": now})
        except (ValueError, TypeError, UnknownLocaleError):
            pass
        # A missing translation must not inject English number words into a
        # different language; leave the numeric date/time for the caller.
        return OutcomeText(now.isoformat(sep=" "), success=True, code="current_time",
                           values={"datetime": now})
    day_name = now.strftime("%A")
    month_name = now.strftime("%B")
    day_word = number_words(now.day, language, ordinal=True)
    year_word = _year_words(now.year)
    hour_12 = now.hour % 12 or 12
    hour_word = number_words(hour_12, language)
    ampm = "a m" if now.hour < 12 else "p m"
    minute = now.minute
    if minute == 0:
        time_part = f"at {hour_word} {ampm}"
    elif minute < 10:
        time_part = f"at {hour_word} oh {number_words(minute, language)} {ampm}"
    else:
        time_part = f"at {hour_word} {number_words(minute, language)} {ampm}"
    return OutcomeText(
        f"{day_name} {month_name} {day_word} {year_word} {time_part}",
        success=True, code="current_time", values={"datetime": now},
    )


@tool(
    name="start_countdown",
    description=(
        "Start a countdown for a relative DURATION from now ('in 10 minutes'); "
        "beeps and speaks the reminder message when it fires. ONLY for relative "
        "durations — for specific clock times ('at noon', 'at 3pm') use "
        "create_calendar_event instead."
    ),
    aliases=["timer", "countdown", "set_timer", "start_timer"],
)
def start_countdown(duration: str, message: Optional[str] = None) -> str:
    """Start a countdown timer for the specified duration.

    Args:
        duration: Duration string e.g. "ten minutes", "90 seconds", "2 hours".
                  Bare numbers (e.g. "60") are treated as seconds.
        message:  Optional reminder text spoken after the beeps fire.
    """

    def on_timer_complete(timer_id, reminder, language, intents_dir, chat_id, generation):
        from core.satellite_context import current_response_intents_dir, current_response_language

        with _timers_lock:
            timer = active_timers.get(timer_id)
            if timer is None or timer.args[-1] is not generation:
                return
            del active_timers[timer_id]
        text = reminder or "Your timer is up."
        if not reminder and language != "en":
            try:
                from utils.fastpath_responses import load_responses, render_response

                text = render_response(load_responses(intents_dir, language), "timer_completed", "success", {}) or text
            except Exception:  # noqa: BLE001 — never suppress an alarm due to localization
                pass
        if _speak_proactive:
            language_token = current_response_language.set(language)
            directory_token = current_response_intents_dir.set(intents_dir)
            chat_token = current_conversation_id.set(chat_id)
            try:
                _speak_proactive(text, alarm=True)
            except Exception as e:
                import logging

                logging.getLogger(__name__).warning(f"Timer speak failed: {e}")
            finally:
                current_conversation_id.reset(chat_token)
                current_response_intents_dir.reset(directory_token)
                current_response_language.reset(language_token)

    try:
        seconds = _parse_duration(duration)
        if seconds > MAX_TIMER_SECONDS:
            return OutcomeText("Error: Timers can be at most 7 days.", success=False, code="duration_too_long")
        with _timers_lock:
            if len(active_timers) >= MAX_ACTIVE_TIMERS:
                return OutcomeText("Error: Too many active timers. Cancel one before starting another.",
                                   success=False, code="timer_limit")
            timer_id = f"timer_{time.monotonic_ns()}"
            language = current_timer_response_language.get()
            intents_dir = current_timer_response_intents_dir.get()
            chat_id = current_conversation_id.get()
            timer = threading.Timer(
                seconds, on_timer_complete, args=[timer_id, message, language, intents_dir, chat_id, object()],
            )
            timer.daemon = True
            timer.start_time = time.time()
            timer.reminder = message
            # Persist on the timer itself: its thread has a different context.
            timer.response_language = language
            timer.conversation_id = chat_id
            active_timers[timer_id] = timer
            timer.start()

        text = f"Timer started for {_format_duration(seconds)}"
        return OutcomeText(text, success=True, code="timer_started",
                           values={"timer_id": timer_id, "duration_seconds": seconds,
                                   "response_language": timer.response_language}, artifact=_timer_artifact())

    except ValueError as e:
        return OutcomeText(f"Error: {str(e)}", success=False, code="invalid_duration")


@tool(
    name="cancel_timer", description="Cancel an active timer", aliases=["stop_timer", "end_timer"]
)
def cancel_timer(timer_id: Optional[str] = None) -> str:
    """
    Cancel an active timer.

    Args:
        timer_id: ID of timer to cancel. When omitted, cancels the only active
            timer; with multiple timers, asks the caller to provide an ID.

    Returns:
        Confirmation message
    """
    with _timers_lock:
        timers = _chat_timers()
        if timer_id is None:
            if not timers:
                return OutcomeText("No active timers", success=False, code="no_active_timers")
            if len(timers) > 1:
                return OutcomeText("Multiple timers are active. Say cancel timer followed by its ID.",
                                   success=False, code="ambiguous_timer")
            timer_id = next(iter(timers))
        timer = active_timers.pop(timer_id) if timer_id in timers else None
    if timer is not None:
        timer.cancel()
        return OutcomeText(f"Timer {timer_id} cancelled", success=True, code="timer_cancelled",
                           values={"timer_id": timer_id}, artifact=_timer_artifact())
    return OutcomeText(f"Timer {timer_id} not found", success=False, code="timer_not_found",
                       values={"timer_id": timer_id})


@tool(
    name="extend_timer",
    description="Extend one active timer by a relative duration, such as '1 minute'",
    aliases=["add_time_to_timer", "timer_extend"],
)
def extend_timer(timer_id: str, duration: str) -> str:
    """Extend one active countdown while retaining its reminder and identity."""
    try:
        seconds = _parse_duration(duration)
    except ValueError as exc:
        return OutcomeText(f"Error: {exc}", success=False, code="invalid_duration")
    with _timers_lock:
        timer = _chat_timers().get(timer_id)
        if timer is None:
            return OutcomeText(f"Timer {timer_id} not found", success=False, code="timer_not_found",
                               values={"timer_id": timer_id})
        remaining = max(0, timer.interval - (time.time() - timer.start_time))
        timer.cancel()
        args = [*timer.args[:-1], object()] if hasattr(timer, "conversation_id") else timer.args
        extended = threading.Timer(remaining + seconds, timer.function, args=args)
        extended.daemon = True
        extended.start_time = time.time()
        extended.reminder = getattr(timer, "reminder", None)
        extended.response_language = getattr(timer, "response_language", "en")
        if hasattr(timer, "conversation_id"):
            extended.conversation_id = timer.conversation_id
        active_timers[timer_id] = extended
        extended.start()
    return OutcomeText(f"Timer {timer_id} extended by {duration}", success=True, code="timer_extended",
                       values={"timer_id": timer_id, "duration_seconds": seconds}, artifact=_timer_artifact())


@tool(
    name="get_timer_status",
    description="Get the status of a timer or all timers including time remaining",
    aliases=["timer_status", "check_timer", "show_timers", "get_timers", "list_timers"],
)
def get_timer_status(timer_id: Optional[str] = None) -> str:
    """
    Get status of a specific timer or all timers.

    Args:
        timer_id: Optional ID of timer to check. If None, shows all timers.

    Returns:
        Timer status information
    """

    def format_time_remaining(seconds: float) -> str:
        """Format remaining time into hours, minutes and seconds."""
        remaining = int(seconds)
        if remaining >= 3600:
            hours = remaining // 3600
            minutes = (remaining % 3600) // 60
            seconds = remaining % 60
            return f"{hours} hours {minutes} minutes {seconds} seconds"
        elif remaining >= 60:
            minutes = remaining // 60
            seconds = remaining % 60
            return f"{minutes} minutes {seconds} seconds"
        else:
            return f"{remaining} seconds"

    with _timers_lock:
        timers = _chat_timers()
    if not timers:
        return OutcomeText("No active timers", success=True, code="no_active_timers", values={"timers": []})

    if timer_id:
        if timer_id not in timers:
            return OutcomeText(f"Timer {timer_id} not found", success=False, code="timer_not_found",
                               values={"timer_id": timer_id})

        timer = timers[timer_id]
        remaining = max(0, timer.interval - (time.time() - timer.start_time))
        time_str = format_time_remaining(remaining)
        return OutcomeText(f"Timer {timer_id} has {time_str} remaining", success=True, code="timer_status",
                           values={"timers": [{"timer_id": timer_id, "remaining_seconds": remaining}]},
                           artifact=_timer_artifact())

    # Show status of all timers
    statuses = []
    timer_values = []
    for tid, timer in timers.items():
        remaining = max(0, timer.interval - (time.time() - timer.start_time))
        time_str = format_time_remaining(remaining)
        statuses.append(f"{tid}: {time_str}")
        timer_values.append({"timer_id": tid, "remaining_seconds": remaining})

    return OutcomeText("Timer status:\n" + "\n".join(statuses), success=True, code="timer_status",
                       values={"timers": timer_values}, artifact=_timer_artifact())
