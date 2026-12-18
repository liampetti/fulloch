"""Invocation-local search summaries; no dispatch or conversation-history ownership."""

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


def last_user_question(history: list) -> str | None:
    """Most recent non-empty user message for a topic-less search follow-up."""
    for message in reversed(history):
        if message.get("role") == "user" and (content := message.get("content", "").strip()):
            return content
    return None


def dated_score_search(step: StepResult, question: str, window: str | None, today: date) -> StepResult:
    """Keep only dated score excerpts for the requested window."""
    if window == "yesterday":
        target = (today - timedelta(days=1)).isoformat()
    elif window in (None, "today", "live", "latest"):
        target = today.isoformat()
    else:
        target = window
    outcome = dict(step.outcome or {})
    evidence = dict(outcome.get("evidence", {}))
    sources = evidence.get("sources", [])
    excerpts = []
    selected = []
    for source in sources:
        if not isinstance(source, dict) or not isinstance(text := source.get("evidence"), str):
            continue
        dates = extract_dates(text)
        matches = any(day <= target for day in dates) if window == "latest" else target in dates
        if not matches or (window == "live" and not re.search(r"\b(?:live|in progress)\b", text, re.I)):
            continue
        excerpts.append(text)
        selected.append(source)
    day_context = f"Requested match date: {target}." if window != "latest" else f"Results as of {target}."
    topic = evidence.get("query")
    context = f"\nSearch topic: {topic}" if isinstance(topic, str) and topic != question else ""
    payload = f"User question: {question}{context}\n{day_context}\n\n" + "\n\n".join(excerpts) if excerpts else ""
    artifact = {**step.artifact, "sources": selected} if step.artifact and selected else None
    if not selected:
        outcome.update(status="rejected", scope="No web excerpt covered the requested match date.")
    outcome.update(evidence={**evidence, "sources": selected}, artifact=artifact)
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
        self.latest = summary
        outcome = original.outcome
        if _SUMMARY_REFUSAL.match(summary.strip()) and (outcome is None or outcome.get("status") == "evidence"):
            outcome = {"evidence": {}, "next_actions": [], "artifact": original.artifact,
                       "recovery": {}, **(outcome or {}), "status": "rejected",
                       "scope": "The search summary could not answer from the retrieved sources."}
        successful = outcome is None or outcome.get("status") == "evidence"
        if successful and summary not in self.summaries:
            self.summaries.append(summary)
        step = StepResult(StepKind.NORMAL, summary, in_output=True,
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
