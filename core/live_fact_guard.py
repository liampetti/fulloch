"""High-confidence live questions that must not be answered from model guesses.

This is a reply guard, not a fast-path dispatcher: the agent still chooses and
calls its tools. Unrecognized questions retain the normal agent policy.
"""

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from tools.sports import is_sports_score_request, requested_score_window
from utils import local_time
from utils.intent_catch import (
    _OUTPUT_LANGUAGE_RE,
    _english_clock_emission,
    requested_output_language,
)


@dataclass(frozen=True)
class LiveFactRequirement:
    tools: tuple[str, ...]
    guidance: str
    clock_intent: str | None = None
    sports_window: str | None = None
    sports_score: bool = False
    medical: bool = False


def is_lookup_clarification(reply: str) -> bool:
    """Allow a single question for missing details, not an answer followed by an offer."""
    return bool(re.fullmatch(r"\s*(?:what|which|where|when|who|could you clarify)\b[^.?!]+\?\s*", reply, re.I))


# A draft that denies having web search while the tool is registered is a
# false claim, not a legitimate limitation: the agent loop corrects it once
# instead of delivering the denial (observed live: "I don't have a web search
# tool available" while external_information was available).
_NO_WEB_TOOL_CLAIM = re.compile(
    r"\b(?:don['’]?t|do not|doesn['’]?t|does not|didn['’]?t|did not|can['’]?t|cannot|"
    r"couldn['’]?t|could not|am not able|is not able|no|not have|without)\b"
    r"[^.!?]{0,80}?\b(?:web|internet|online)\s+(?:search|lookup|look[- ]up|brows\w+|access)\b"
    r"|\b(?:web|internet|online)\s+(?:search|lookup|look[- ]up|brows\w+)\s+(?:tool|capability|is not available|unavailable)\b"
    r"|\bno\s+(?:access\s+to\s+)?(?:the\s+)?(?:web|internet)\b",
    re.I,
)


def claims_web_tool_missing(reply: str) -> bool:
    """Whether a draft claims web search is unavailable."""
    return bool(_NO_WEB_TOOL_CLAIM.search(reply or ""))


_NEWS = re.compile(r"\b(?:news|headlines|nachrichten|schlagzeilen|actualités|nouvelles)\b", re.I)
_CURRENT = re.compile(
    r"\b(?:today|tonight|now|current|currently|latest|recent|this morning|this evening|"
    r"heute|jetzt|aktuell(?:e[nmrs]?)?|neueste[nmrs]?|aujourd['’]hui|maintenant|récent(?:e|es|s)?)\b", re.I,
)
_QUESTION = re.compile(
    r"\b(?:what|which|how|tell|show|give|find|check|search|summari[sz]e|look up|"
    r"was|welche[nmrs]?|wie|zeig|zeige|quel(?:le)?s?|quoi|donne|montre)\b", re.I,
)
_WEATHER = re.compile(r"\b(?:weather|forecast|wetter|wettervorhersage|météo)\b", re.I)
_SPORTS_ASK = re.compile(
    r"^\s*(?:(?:please|can you|could you|would you)\s+)*"
    r"(?:what|which|how|who|did|tell|show|give|find|check|look up|"
    r"was|wer|wie|zeig|zeige|quel(?:le)?s?|qui|donne|montre|qué|cuál|quién|dime)\b", re.I,
)
_MATH_REQUEST = re.compile(r"\b(?:what(?:'s| is)|how much is|calculate|compute|evaluate)\b", re.I)
_ARITHMETIC = re.compile(
    r"(?<![\w./:-])\d+(?:\.\d+)?\s*(?:\+|\*|/|\s-\s|\bplus\b|\bminus\b|\btimes\b|\bdivided by\b)"
    r"\s*\d+(?:\.\d+)?(?![\w./:-])", re.I,
)
_RELATIVE_DAYS = {"yesterday": -1, "today": 0, "tomorrow": 1}
_RELATIVE_DAY = re.compile(r"\b(?:yesterday|today|tomorrow)\b", re.I)
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_WEEKDAY = re.compile(r"\b(?:" + "|".join(_WEEKDAYS) + r")\b", re.I)
_DAY_DIFFERENCE = re.compile(r"\b(?:how many|number of)\s+days\s+(?:between|until|till|since)\b", re.I)
_DATE_QUESTION = re.compile(r"\b(?:what|which) (?:day(?: of the week)?|date) (?:is|was|will)\b", re.I)
_DATE_START = re.compile(r"(?:\d|[a-z]+\.?\s+\d)", re.I)
_DATE_JOIN = re.compile(r"^\s*(?:(?:is|was|will be)\s+)?[,(]?\s*", re.I)
_CURRENT_CLOCK_CLAIM = re.compile(
    r"\b(?:your (?:current |local )?time is|the local time here is)\s+"
    r"(\d{1,2}):([0-5]\d)(?:\s*([ap])\.?\s*m\.?)?(?![\w:])", re.I,
)
# An unverifiable draft is only deliverable when it explicitly disclaims its
# currency, in the response language or another supported one.
_MEMORY_CAVEAT = re.compile(
    r"(?:no current information|not (?:necessarily )?current|may be (?:outdated|out of date|old)|"
    r"(?:can['’]?t|cannot|could ?n['’]?t|couldn['’]?t) (?:verify|confirm)|"
    r"(?:unable|wasn['’]?t able) to (?:verify|confirm)|"
    r"unverified|"
    r"keine aktuellen (?:information|angaben)|nicht (?:überprüf\w+|bestätig\w+|aktuell)|veraltet|"
    r"ne (?:peux|sait|peut) pas (?:vérifier|confirmer)|aucune (?:information|donnée) (?:actuelle|fiable)|"
    r"non vérifi[ée]|peut être obsolète|pas à jour|"
    r"no puedo (?:verificar|confirmar)|no (?:verificad[oa]|confirmad[oa]|actualizad[oa])|"
    r"sin información actual|podría estar desactualizado)",
    re.IGNORECASE,
)


def memory_framed(reply: str) -> bool:
    """True when an unverified draft carries an explicit caveat about its currency."""
    return bool(reply.strip()) and bool(_MEMORY_CAVEAT.search(reply))


# A medical/health question needs a verifiable cross-reference before it is
# answered: model memory invents confident-sounding diagnoses and names (seen
# live: a fabricated "sparkalaphobia" for a fear-of-glitter question). Both a
# medical term and an interrogative are required, so personal statements and
# plain conversation never trigger a lookup.
_MEDICAL_TERM = re.compile(
    r"\b(?:phobia\w*|phobic|disorder\w*|syndrome\w*|disease\w*|diagnos\w+|"
    r"symptom\w*|medication\w*|medicines?|dosage|side effects?|prescription|"
    r"mental health|depress(?:ion|ed)\b|anxiet\w+|\badhd\b|\bocd\b|bipolar|schizophren\w+|"
    r"autis\w+|\bptsd\b|dementia|alzheimer'?s?|parkinson'?s?|diabet\w+|"
    r"therapy|therapist|\bdsm\b|dsm[- ]?5\b|medical condition\w*|clinical(?:ly)?\b|"
    r"fear of\b|afraid of\b)\b",
    re.I,
)
_MEDICAL_ASK = re.compile(
    r"\?|(?:^|[.!?]\s+)(?:(?:please|hey|okay so|also)\s+)*"
    r"(?:what|which|who|how|why|when|is|are|was|were|do|does|did|can|could|should|would|will|"
    r"tell|explain|define|name)\b",
    re.I,
)


def live_fact_requirement(
    prompt: str, matcher=None, *, sports_tool: str | None = "external_information", sports_follow_up: bool = False,
) -> LiveFactRequirement | None:
    """Identify narrow, explicit live requests without guessing a tool action."""
    clock_prompt = prompt
    if requested_output_language(prompt):
        match = _OUTPUT_LANGUAGE_RE.search(prompt)
        if match and not prompt[match.end():].strip(" \t\r\n.,?!;:"):
            clock_prompt = prompt[:match.start()].rstrip(" \t\r\n.,?!;:")
    clock = _english_clock_emission(clock_prompt)
    if clock is None and matcher is not None:
        from utils.hassil_fastpath import MatchMetadata

        try:
            candidate = matcher.match(clock_prompt)
            metadata = getattr(candidate, "metadata", None)
            if (isinstance(metadata, MatchMetadata)
                    and metadata.intent in {"HassGetCurrentTime", "HassGetCurrentDate"}
                    and candidate.get("actions") == [{"intent": "get_current_time", "args": []}]):
                clock = candidate
        except Exception:  # noqa: BLE001 — a matcher failure must not break the agent turn
            pass
    if clock is not None:
        return LiveFactRequirement(
            ("get_current_time",),
            "Use get_current_time for the current local clock or date before answering.",
            clock.metadata.intent,
        )
    if _DAY_DIFFERENCE.search(prompt):
        return LiveFactRequirement(
            ("days_between",), "Use days_between with the two verified dates before stating the number of days.",
        )
    if _DATE_QUESTION.search(prompt) and (
        _RELATIVE_DAY.search(prompt) or _WEEKDAY.search(prompt) or local_time.extract_dates(prompt)
    ):
        return LiveFactRequirement(
            ("date_of",), "Use date_of to verify the requested calendar date and weekday before answering.",
        )
    if (sports_tool and (sports_follow_up or _SPORTS_ASK.match(prompt))
            and is_sports_score_request(prompt, follow_up=sports_follow_up)):
        tools = (sports_tool,)
        if sports_tool == "get_sports_scores":
            # The structured provider gets the first attempt, but a provider
            # miss must not trap the turn: after it has failed, a successful
            # web lookup is equally verified evidence for the score.
            tools = ("get_sports_scores", "external_information")
        return LiveFactRequirement(
            tools,
            f"Use {sports_tool} to verify the requested match date and score.",
            sports_window=requested_score_window(prompt),
            sports_score=True,
        )
    if _MEDICAL_ASK.search(prompt) and _MEDICAL_TERM.search(prompt):
        return LiveFactRequirement(
            ("external_information",),
            "Cross-reference a verifiable medical source (DSM-5, WHO, NIH or peer-reviewed "
            "guidance) with external_information before answering this health question. "
            "Never answer medical, medication, diagnosis or mental-health questions from memory alone. "
            "When the results support only non-clinical sites, present any popular name or claim "
            "as unverified and say it is not an officially recognised diagnosis (for example, "
            "not listed in the DSM-5).",
            medical=True,
        )
    if _QUESTION.search(prompt) and _NEWS.search(prompt) and _CURRENT.search(prompt):
        return LiveFactRequirement(
            ("external_information",),
            "Use external_information to retrieve current news. Preserve the requested place, time and output language.",
        )
    if _QUESTION.search(prompt) and _WEATHER.search(prompt) and _CURRENT.search(prompt):
        return LiveFactRequirement(
            ("get_weather_forecast", "external_information"),
            "Use an appropriate available weather or live-search tool. Preserve the requested place, time and output language.",
        )
    if _MATH_REQUEST.search(prompt) and _ARITHMETIC.search(prompt):
        return LiveFactRequirement(
            ("calculate",), "Use calculate to obtain the result before answering; preserve the requested output language.",
        )
    return None


def date_time_conflict(reply: str, prompt: str, checked_time: datetime) -> str | None:
    """Reject clear calendar/clock contradictions, without guessing links between dates."""
    for hour, minute, period in _CURRENT_CLOCK_CLAIM.findall(reply):
        hour = int(hour)
        if period:
            hour = hour % 12 + (12 if period.lower() == "p" else 0)
        if (hour, int(minute)) != (checked_time.hour, checked_time.minute):
            return f"The checked local time was {checked_time:%H:%M}."

    today = checked_time.date()
    for clause in re.split(r"(?<=[.!?;])\s+", reply):
        dates = local_time.extract_dates(clause)
        actual_date = date.fromisoformat(dates[0]) if len(dates) == 1 else None
        if relative_match := _RELATIVE_DAY.search(clause):
            relative = relative_match.group().lower()
            expected = today + timedelta(days=_RELATIVE_DAYS[relative])
            following = _DATE_JOIN.sub("", clause[relative_match.end():], count=1)
            weekday = _WEEKDAY.match(following)
            if (weekday and weekday.group().lower() != _WEEKDAYS[expected.weekday()]
                    or actual_date and actual_date != expected and _DATE_START.match(following)):
                return f"The local clock confirms {relative} is {expected:%A (%Y-%m-%d)}."
        if actual_date is not None and (weekday := _WEEKDAY.search(clause)):
            after_weekday = clause[weekday.end():].lstrip(" ,(")
            if (_DATE_START.match(after_weekday) or re.search(
                r"\b(?:is|was|falls on)\s*$", clause[:weekday.start()], re.I,
            )) and weekday.group().lower() != _WEEKDAYS[actual_date.weekday()]:
                return f"The checked calendar date {actual_date.isoformat()} is {actual_date:%A}."

    # A short answer can replace the user's only day reference with a weekday
    # ("Is it cooler tomorrow?" → "Yes, Thursday is cooler"). Check that
    # substitution without treating explicit comparisons as the same date.
    weekdays = {day.lower() for day in _WEEKDAY.findall(reply)}
    relatives = {day.lower() for day in _RELATIVE_DAY.findall(prompt)}
    if (len(weekdays) == len(relatives) == 1 and not _WEEKDAY.search(prompt)
            and not _RELATIVE_DAY.search(reply) and not local_time.extract_dates(reply)
            and not re.search(r"\b(?:next|last|instead|compared|versus)\b", reply, re.I)):
        relative = relatives.pop()
        expected = today + timedelta(days=_RELATIVE_DAYS[relative])
        if _WEEKDAYS[expected.weekday()] not in weekdays:
            return f"The local clock confirms {relative} is {expected:%A (%Y-%m-%d)}."
    return None
