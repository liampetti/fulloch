"""Invocation-local search summaries; no dispatch or conversation-history ownership."""

import json
import re
from dataclasses import replace
from datetime import date, timedelta

from utils.intents import StepKind, StepResult
from utils.local_time import extract_dates

PROMPT_STRIP_CHARS = " ,.!?;:"
_SUMMARY_REFUSAL = re.compile(
    r"^(?:i(?:'m|’m| am) (?:not able|unable) to answer|"
    r"i (?:can['’]t|cannot|couldn['’]t|could not) (?:answer|summari[sz]e|verify)|"
    r"the snippets (?:don['’]t|do not) answer this)\b",
    re.IGNORECASE,
)

# The summariser's structured outcome contract: Python — not English refusal
# phrasing — decides whether a lookup answered, came up short, or hit sources
# that disagree. Models that ignore the contract degrade gracefully.
_SUMMARY_STATUSES = frozenset({"answered", "insufficient", "conflicting"})

# Positional order of `external_information`'s parameters.
_SEARCH_PARAM_ORDER = ("query", "profile", "category", "time_range", "page")


def normalise_search_query(args) -> str | None:
    """Deduplicate positional, keyword, and bare queries, including default news."""
    if isinstance(args, dict):
        query = next(iter(args.values()), None)
    elif isinstance(args, (list, tuple)):
        query = args[0] if args else None
    elif isinstance(args, str):
        query = args
    else:
        query = None
    if query is None:
        return "__default__"
    if not isinstance(query, str):
        return None
    query = re.sub(r"\s+", " ", query).strip().lower().strip(PROMPT_STRIP_CHARS)
    return query or "__default__"


def search_cache_key(args) -> str | None:
    """Deduplicate lookups on every argument that changes retrieval.

    The same query under a different profile, category, time range or page
    retrieves different snippets, so it must miss the cache separately.
    Missing optional arguments fall back to the tool's own defaults, so
    ``["q"]`` and ``["q", "conversation", "auto", "", 1]`` share one entry.
    """
    if isinstance(args, dict):
        values = dict(args)
    elif isinstance(args, (list, tuple)):
        # strict=False keeps the intended asymmetry: short arg lists fall
        # back to tool defaults for the missing keys, extra positionals are
        # ignored rather than raising.
        values = dict(zip(_SEARCH_PARAM_ORDER, args, strict=False))
    elif isinstance(args, str):
        values = {"query": args}
    else:
        values = {}
    query = (
        normalise_search_query([values["query"]])
        if values.get("query") is not None
        else normalise_search_query([])
    )
    if query is None:
        return None
    profile = str(values.get("profile") or "conversation").strip().casefold() or "conversation"
    category = str(values.get("category") or "auto").strip().casefold() or "auto"
    time_range = str(values.get("time_range") or "").strip().casefold()
    try:
        page = int(values.get("page") or 1)
    except (TypeError, ValueError):
        page = 0
    return "\x1f".join((query, profile, category, time_range, str(page)))


# Backstop for the answered-search delivery shortcut: if the request names a
# follow-up action ("save it", "and add…"), the replan generation must stay in
# charge so the action gets planned instead of swallowed by a lone summary.
_FOLLOW_UP_ACTION = re.compile(
    r"\b(?:save|store|add|write|note|record|remember|remind|set|turn|switch|play|pause|"
    r"skip|resume|stop|start|open|close|lock|unlock|dim|brighten|create|schedule|book|"
    r"send|buy|order|delete|remove|clear|cancel)\b",
    re.IGNORECASE,
)


def wants_follow_up_action(user_prompt: str) -> bool:
    """Whether the request names an action a lone search summary must not swallow."""
    return bool(user_prompt and _FOLLOW_UP_ACTION.search(user_prompt))


def parse_summary_contract(summary: str) -> tuple[str, str]:
    """Split the summariser's JSON contract into ``(status, answer)``.

    The summariser is instructed to return
    ``{"status": "answered|insufficient|conflicting", "answer": "..."}``.
    Prose output that ignores the contract degrades to an "answered" summary
    (the refusal-phrase backstop in :meth:`TurnSearch.accept` still applies);
    JSON-shaped output that cannot yield a usable answer is "insufficient"
    rather than a hallucinated answer.
    """
    text = summary.strip()
    if text.startswith("```"):
        # Some models fence the JSON contract despite being told not to.
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    if not text.startswith("{"):
        return "answered", summary
    try:
        payload = json.loads(text)
    except ValueError:
        return "insufficient", text
    if isinstance(payload, dict):
        answer = payload.get("answer")
        if isinstance(answer, str) and answer.strip():
            status = str(payload.get("status", "")).strip().casefold()
            return (status if status in _SUMMARY_STATUSES else "answered"), answer.strip()
    return "insufficient", text


def last_user_question(history: list) -> str | None:
    """Most recent non-empty user message for a topic-less search follow-up."""
    for message in reversed(history):
        if message.get("role") == "user" and (content := message.get("content", "").strip()):
            return content
    return None


def dated_score_search(step: StepResult, question: str, window: str | None, today: date) -> StepResult:
    """Keep dated score excerpts for the requested window.

    Current-ish requests (no explicit date, or today/live/latest/yesterday)
    fall back to the dated excerpts they have when the requested day has
    none, so the summariser reports the best available result labelled with
    the date it actually came from instead of the turn bouncing between
    windows. Explicitly pinned past dates stay strict: only excerpts from
    that date count.
    """
    current_ish = window in (None, "today", "live", "latest", "yesterday")
    if window == "yesterday":
        target = (today - timedelta(days=1)).isoformat()
    elif window in (None, "today", "live", "latest"):
        target = today.isoformat()
    else:
        target = window
    outcome = dict(step.outcome or {})
    evidence = dict(outcome.get("evidence", {}))
    sources = evidence.get("sources", [])
    dated = []
    for source in sources:
        if not isinstance(source, dict) or not isinstance(text := source.get("evidence"), str):
            continue
        if dates := extract_dates(text):
            dated.append((source, dates, text))
    selected = []
    for source, dates, text in dated:
        if window == "latest":
            if any(day <= target for day in dates):
                selected.append((source, text))
        elif target in dates:
            if window != "live" or re.search(r"\b(?:live|in progress)\b", text, re.I):
                selected.append((source, text))
    fallback_note = ""
    if not selected and current_ish and window != "latest":
        # No excerpt covers the requested day; keep the dated ones so the
        # answer can be labelled with the date it actually came from.
        selected = [(source, text) for source, _, text in dated]
        if selected:
            fallback_note = (
                f" No live result for {target} was supplied; report the most recent result supplied,"
                " state its match date and note that it was not live."
                if window == "live"
                else f" No snippet covers {target}; report the most recent result supplied and state its match date."
            )
    day_context = (
        f"Results as of {target}." if window == "latest" else f"Requested match date: {target}."
    ) + fallback_note
    topic = evidence.get("query")
    context = f"\nSearch topic: {topic}" if isinstance(topic, str) and topic != question else ""
    payload = f"User question: {question}{context}\n{day_context}\n\n" + "\n\n".join(text for _, text in selected) if selected else ""
    artifact = {**step.artifact, "sources": [source for source, _ in selected]} if step.artifact and selected else None
    if not selected:
        outcome.update(status="rejected", scope="No web excerpt covered the requested match date.")
    outcome.update(evidence={**evidence, "sources": [source for source, _ in selected]}, artifact=artifact)
    return replace(step, text=payload, artifact=artifact, outcome=outcome)


class TurnSearch:
    """Own cache equivalence and grounding for exactly one run invocation.

    Summary generation is explicit and separate from accepting its result, so the
    loop can check cancellation before committing it to the cache and history.
    A cache hit still needs the same composing replan as a fresh summary.
    """

    def __init__(self):
        self._cache: dict[str, StepResult] = {}
        self.latest: str | None = None
        self.summaries: list[str] = []
        self.last_status: str | None = None

    def cached(self, query: str | None) -> StepResult | None:
        step = self._cache.get(query) if query is not None else None
        if step is None:
            return None
        self.latest = step.text
        return step

    def summarise(
        self, payload: str, *, summariser, watchdog, clips, play_chunks,
        session, sink, tts_active_event, cancel_check, stats,
    ) -> str:
        """Use bounded search-specific progress around the injected model call."""
        with watchdog(
            clips, play_chunks, session, sink=sink,
            tts_active_event=tts_active_event, max_stalls=2,
        ):
            summary = summariser(payload, cancel_check, stats=stats)
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError("The search summariser returned no usable text")
            return summary

    def accept(self, query: str | None, summary: str, original: StepResult) -> StepResult:
        status, answer = parse_summary_contract(summary)
        self.latest = answer
        self.last_status = status
        outcome = original.outcome
        fresh = outcome is None or outcome.get("status") == "evidence"
        if status == "answered" and _SUMMARY_REFUSAL.match(answer.strip()) and fresh:
            # The model ignored the JSON contract and refused in prose.
            status = "insufficient"
            self.last_status = status
        if status == "insufficient" and fresh:
            outcome = {"evidence": {}, "next_actions": [], "artifact": original.artifact,
                       "recovery": {}, **(outcome or {}), "status": "rejected",
                       "scope": "The search summary could not answer from the retrieved sources."}
        # "conflicting" keeps its answer (it names the competing claims) but
        # is not a successful lookup: nothing is cached and the agent stays
        # free to refine with a different query.
        successful = status == "answered" and (outcome is None or outcome.get("status") == "evidence")
        if successful and answer not in self.summaries:
            self.summaries.append(answer)
        step = StepResult(StepKind.NORMAL, answer, in_output=True,
                          artifact=original.artifact, outcome=outcome,
                          raw_text=original.raw_text if original.raw_text is not None else str(original.text))
        # A failed retrieval must remain retryable, including with the same query.
        if query is not None and successful:
            self._cache[query] = step
        return step

    def grounded_reply(self) -> str | None:
        return self.latest.strip() if self.latest and self.latest.strip() else None

    def output_parts(self, results: list[str]) -> list[str]:
        """Surface findings before follow-up tool output without repeating them."""
        parts = [s.strip() for s in results if s and s.strip()]
        if self.latest:
            summary = self.latest.strip().rstrip(".")
            if summary and not any(p.rstrip(".") == summary for p in parts):
                parts.insert(0, summary)
        return parts
