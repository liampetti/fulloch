"""Per-turn recall of the user's notes, calendar and todos.

Runs at most once per agent turn — and only when a model call is actually
about to happen — returning a short, source-labelled digest for the system
prompt, or ``None``. Every read is parallel, time-boxed and cached; any
failure degrades to ``None`` so recall never blocks or breaks a turn. The
digest is private material: it stays inside the prompt and must never be
sent to web searches or quoted back unless it helps the answer.
"""

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from contextvars import copy_context

from core.relevance import overlap, relevance_floor, terms
from core.telemetry import event as telemetry_event

logger = logging.getLogger("fulloch.turn_recall")

DEFAULT_MAX_CHARS = 700
MIN_PROMPT_CHARS = 8  # "yes"/"thanks"-style turns are not worth recalling
RECALL_TIMEOUT_S = 1.2  # hard cap on total recall latency
HA_CACHE_TTL_S = 120.0  # consecutive turns share one HA read
MAX_ITEMS = 4
MAX_TODO_ITEMS = 6
MAX_EVENTS = 6
SNIPPET_CHARS = 160

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="turn-recall")
_cache_lock = threading.Lock()
_ha_cache: dict[str, tuple[float, object]] = {}


def _proactive_config() -> dict:
    from tools._config import config

    cfg = config.get("proactive")
    return cfg if isinstance(cfg, dict) else {}


def turn_context_enabled() -> bool:
    """Whether per-turn recall is on (default on; `proactive.turn_context`)."""
    return _proactive_config().get("turn_context", True) is True


def _max_chars() -> int:
    raw = _proactive_config().get("turn_context_max_chars", DEFAULT_MAX_CHARS)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = DEFAULT_MAX_CHARS
    return max(200, min(value, 2000))


def _ha_configured() -> bool:
    from tools._config import config

    return "home_assistant" in config


def _note_hits(prompt: str) -> list[tuple[float, str, str]]:
    from tools import notes

    return [
        (score, "Saved fact" if title == notes.FACTS_NOTE else f"Notes: {title}", snippet)
        for score, title, snippet, _path in notes.ranked_hits(prompt)
    ]


def _cached(key: str, fetch):
    """Short-TTL cache around a blocking HA read; failures cache as None."""
    now = time.monotonic()
    with _cache_lock:
        hit = _ha_cache.get(key)
        if hit is not None and hit[0] > now:
            return hit[1]
    try:
        value = fetch()
    except Exception:
        logger.debug("turn recall: %s read failed", key, exc_info=True)
        value = None
    with _cache_lock:
        _ha_cache[key] = (now + HA_CACHE_TTL_S, value)
    return value


def _pending_todos() -> list[str] | None:
    from tools import ha_calendar

    items = ha_calendar._fetch_pending_todo_items()
    if not items:
        return []
    names = [str(item.get("summary", "")).strip() for item in items if item.get("summary")]
    return [name for name in names if name][:MAX_TODO_ITEMS]


def _upcoming_events() -> list[str]:
    from tools import ha_calendar

    return ha_calendar.upcoming_event_summaries(days=2, limit=MAX_EVENTS)


def _ha_cache_scope() -> str:
    """Cache-key suffix keeping per-person HA recall reads separate.

    Household mode lets a person override their calendar/todo entities, so
    two people (or an identified person and the shared household) must not
    share a cached read within the TTL window — that would leak one
    person's private digest into another's turn.
    """
    from core.satellite_context import current_user_identity

    ident = current_user_identity.get()
    if ident is None:
        return "shared"
    return f"{ident.user_id}|{ident.calendar_entity or ''}|{ident.todo_entity or ''}"


def _ha_items() -> tuple[list[str], list[str]]:
    if not _ha_configured():
        return [], []
    scope = _ha_cache_scope()
    todos = _cached(f"todos:{scope}", _pending_todos)
    events = _cached(f"events:{scope}", _upcoming_events)
    return list(todos or []), list(events or [])


def _rank_ha(prompt, todos, events):
    # Cache raw reads, never the decision about relevance to a particular turn.
    tokens = terms(prompt) - terms(
        "check show read calendar schedule upcoming events appointments shopping grocery list todo todos task tasks"
    )
    floor = relevance_floor()
    for label, items, requested in (
        ("Calendar", events, r"\b(?:my calendar|my schedule|upcoming events|my appointments)\b"),
        ("Todo/shopping list", todos, r"\b(?:shopping list|grocery list|to-?dos?|task list)\b"),
    ):
        whole_list = not tokens and re.search(requested, prompt, re.I)
        for item in items:
            score = max(overlap(tokens, item), 0.85 if whole_list else 0)
            if score >= floor:
                yield score, label, item


def _render(items, max_chars: int):
    lines, seen, counts = [], [], {"notes": 0, "todos": 0, "events": 0}
    for _, label, snippet in sorted(items, key=lambda x: x[0], reverse=True):
        snippet = " ".join(snippet.split())
        key = snippet.casefold()
        if not key or any(key in old or old in key for old in seen):
            continue
        # Never truncate a qualifier or negation in a fact.
        line = f"{label}: " + (snippet if label == "Saved fact" else snippet[:SNIPPET_CHARS])
        if len("\n".join([*lines, line])) > max_chars:
            continue
        lines.append(line)
        seen.append(key)
        counts[{"Calendar": "events", "Todo/shopping list": "todos"}.get(label, "notes")] += 1
        if len(lines) >= MAX_ITEMS:
            break
    return "\n".join(lines) or None, counts


def build_turn_context(user_prompt: str) -> str | None:
    """Return a bounded digest of relevant user context, or None.

    Notes are searched semantically against the prompt; the calendar and todo
    list are read through a short-lived cache. Everything runs in parallel
    under a hard timeout; any failure yields a partial or empty digest
    (None), never an exception.
    """
    prompt = (user_prompt or "").strip()
    from .foreground_context import social_turn

    if not turn_context_enabled() or len(prompt) < MIN_PROMPT_CHARS or social_turn(prompt):
        return None
    started = time.monotonic()
    deadline = started + RECALL_TIMEOUT_S
    note_items = []
    todo_items: list[str] = []
    event_items: list[str] = []
    # Preserve the conversation's report visibility filter on the worker.
    notes_future = _executor.submit(copy_context().run, _safe, _note_hits, prompt)
    ha_future = _executor.submit(_safe, _ha_items)
    # One shared deadline: whichever read finishes last still cannot push the
    # turn past RECALL_TIMEOUT_S in total.
    try:
        note_items = notes_future.result(timeout=max(0, deadline - time.monotonic())) or []
    except FuturesTimeout:
        notes_future.cancel()
    except Exception:
        logger.debug("turn recall: notes future failed", exc_info=True)
    try:
        todo_items, event_items = ha_future.result(timeout=max(0, deadline - time.monotonic())) or ([], [])
    except FuturesTimeout:
        ha_future.cancel()
    except Exception:
        logger.debug("turn recall: HA future failed", exc_info=True)
    items = [*note_items, *_rank_ha(prompt, todo_items, event_items)]
    digest, counts = _render(items, _max_chars())
    telemetry_event(
        "turn_context",
        **counts,
        chars=len(digest) if digest else 0,
        ms=round((time.monotonic() - started) * 1000),
    )
    return digest


def _safe(fn, *args):
    """Run `fn` isolating any failure so the sibling read still lands."""
    try:
        return fn(*args)
    except Exception:
        logger.debug("turn recall: %s failed", getattr(fn, "__name__", fn), exc_info=True)
        return None
