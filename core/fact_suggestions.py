"""Reviewable personal facts.

Facts learn by default (memory smarts): corrections and grounded proactive
findings save without a click behind the gates in ``auto_save()``. A plain
proposal card is never itself a saved fact — it still waits for the user.
"""

import re
import time
from datetime import date

from utils import local_time

from .relevance import terms

MAX_FACT_CHARS = 200
# Auto-save bounds: the daily cap keeps a chatty investigation or a
# correction-heavy day from rewriting the user's memory; the ledger doubles
# as the audit trail behind it.
MAX_AUTO_FACTS_PER_DAY = 5
_AUTO_LEDGER = "auto_facts"
_AUTO_LEDGER_LIMIT = 500
_GENERIC = set("user prefer prefers like love enjoy usually always never not no avoid favourite favorite".split())
_NEGATIVE = re.compile(r"\b(?:not|never|no|avoid|hate|dislike|\w+n['’]t)\b", re.I)
_FIRST_PERSON = re.compile(r"\b(?:I|my|me|user)\b", re.I)
_OTHER_PERSON = re.compile(
    r"\b(?:she|he|they|her|his|their|my (?:friend|wife|husband|partner|daughter|son|"
    r"mom|mum|dad|sister|brother|colleague|boss)|said|says|told)\b", re.I,
)
_SENSITIVE = re.compile(
    r"\b(?:passwords?|passcodes?|pins?|credentials?|api keys?|access tokens?|secret keys?|"
    r"social security|credit cards?|diagnos\w*|medications?|prescriptions?)\b|@|\d{6,}", re.I,
)


def valid_text(value) -> bool:
    return (
        isinstance(value, str) and 10 <= len(value.strip()) <= MAX_FACT_CHARS
        and len(value.splitlines()) == 1 and not value.lstrip().startswith(("[", "#"))
        and bool(subject(value))
    )


def subject(text: str) -> set[str]:
    return terms(re.sub(r"^\[until [^]]+\] ", "", text)) - _GENERIC


def related(first: str, second: str) -> bool:
    """Conservatively suppress near repeats and conflicting values/negations."""
    a, b = subject(first), subject(second)
    if not a or not b:
        return False
    if len(a & b) / min(len(a), len(b)) >= 0.75:
        return True
    # Different values for the same named attribute, e.g. favourite colour.
    attribute = r"\b(?:favou?rite|preferred|usual)\s+(\w+)"
    return bool(set(re.findall(attribute, first.casefold())) & set(re.findall(attribute, second.casefold())))


def supports(summary: str, quote: str, source: str) -> bool:
    """Fail closed on weak, contradictory or sensitive personal evidence."""
    if _SENSITIVE.search(summary + " " + source) or "?" in summary + source:
        return False
    if bool(_NEGATIVE.search(summary)) != bool(_NEGATIVE.search(source)):
        return False
    if not subject(summary) <= terms(quote):
        return False
    if not _FIRST_PERSON.search(quote) or _OTHER_PERSON.search(source):
        return False
    if re.search(r"\b(?:maybe|perhaps|might|if|suppose|imagine|pretend)\b", source, re.I):
        return False
    # Numbers are not topical keywords but changing them changes a fact.
    return set(re.findall(r"\d+", summary)) <= set(re.findall(r"\d+", quote))


def check_saved(text: str, saved: list[str]) -> None:
    from tools.notes import fact_is_current

    if any(fact_is_current(old) and related(text, old) for old in saved):
        raise ValueError("A similar or conflicting fact already exists. Review it in Facts.")


def save(text: str, until: str | None) -> str:
    from tools import notes, notes_storage

    if not valid_text(text):
        raise ValueError("Enter a single fact of 10–200 characters.")
    today = local_time.today()
    if until and date.fromisoformat(until) < today:
        raise ValueError("That fact has expired.")
    line = f"[until {until}] {text}" if until else text
    path = notes_storage.append_fact(line, today.isoformat(), check=lambda saved: check_saved(text, saved))
    notes._after_write(path)
    return "Saved to Facts."


def auto_save_enabled() -> bool:
    """Facts learn without a click unless `facts.auto_save: false` opts out.

    On by default for the best out-of-the-box experience; the config is read
    at call time so a live edit applies to the next claim without a restart.
    """
    try:
        from tools._config import config

        cfg = config.get("facts")
        return (cfg if isinstance(cfg, dict) else {}).get("auto_save", True) is not False
    except Exception:
        return True


def _auto_saves_today() -> int:
    """Auto-saved facts in the last 24h (manual saves carry no ledger row)."""
    from . import insight_data

    try:
        cutoff = time.time() - 86400
        return sum(
            1 for row in insight_data.records(_AUTO_LEDGER)
            if float(row.get("created_at") or 0) > cutoff
        )
    except Exception:
        return 0  # An unreadable ledger never blocks the learning caller twice.


def _record_auto(text: str, *, source: str, ref: str) -> None:
    """Ledger one auto-save: provenance plus the cap's counting source."""
    from . import insight_data

    try:
        rows = insight_data.records(_AUTO_LEDGER)
        excess = len(rows) - _AUTO_LEDGER_LIMIT + 1  # leave room for this row
        if excess > 0:
            for stale in sorted(rows, key=lambda r: float(r.get("created_at") or 0))[:excess]:
                insight_data.put(_AUTO_LEDGER, None, stale["id"])
        insight_data.put(
            _AUTO_LEDGER,
            {"text": text, "source": source, "ref": ref, "created_at": time.time()},
            limit=_AUTO_LEDGER_LIMIT,
        )
    except Exception:
        pass  # A broken ledger loosens the cap count; it never breaks the turn.


def auto_save(text: str, *, source: str, ref: str, until: str | None = None) -> str | None:
    """Save a fact without approval, behind gates stricter than the card flow.

    Returns the saved text, or None when any gate rejects it — callers then
    fall back to the reviewable suggestion card (or drop the claim). Gates:
    the schema, sensitive-content and third-party filters, a conflict check
    against saved facts, and the daily cap. Never raises.
    """
    text = (text or "").strip()
    if not text or not auto_save_enabled() or not valid_text(text):
        return None
    # The claim itself must never carry a credential or belong to someone
    # else. The card flow can still surface those for a human to decide;
    # the machine does not get to decide them at all.
    if _SENSITIVE.search(text) or _OTHER_PERSON.search(text):
        return None
    # The shared cap (corrections + proactive findings) keeps a chatty day
    # from rewriting the user's memory; the caller falls back to its card.
    if _auto_saves_today() >= MAX_AUTO_FACTS_PER_DAY:
        return None
    try:
        from tools.notes import list_facts

        check_saved(text, [row["text"] for row in list_facts()])
        save(text, until)
    except (ValueError, OSError):
        return None  # A similar/conflicting or expired fact, or a failing store.
    _record_auto(text, source=source, ref=ref)
    return text
