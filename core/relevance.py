"""Local relevance policy for unsolicited context and investigation results."""

import math
import re
from contextvars import ContextVar

DEFAULT_RELEVANCE = 0.55  # BGE cosine similarity, not a probability
INVESTIGATION_RELEVANCE = 0.65
DEFAULT_CONFIDENCE = 0.80
FACT_CONFIDENCE = 0.90
investigating = ContextVar("investigating", default=False)


def threshold(name: str, default: float) -> float:
    from tools._config import config

    block = config.get("proactive")
    raw = block.get(name) if isinstance(block, dict) else None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return value if not isinstance(raw, bool) and 0 < value <= 1 else default


def relevance_floor() -> float:
    floor = threshold("min_relevance", DEFAULT_RELEVANCE)
    return max(floor, INVESTIGATION_RELEVANCE) if investigating.get() else floor


def qualifies(score: float, minimum: float) -> bool:
    return math.isfinite(score) and minimum <= score <= 1.000001


# Shared filler words, dates and pronouns are weak evidence of relevance.
_FILLER = frozenset("""
a an and are as at be been by can could did do does for from get give had has
have how i if in is it its just know let like make may me more much my of on or
our please say should some something tell than that the their them there these
they this those to today tomorrow tonight us was we what when where which who
why will with would you your about anything find note notes regarding saved
""".split())


def terms(text: str) -> set[str]:
    return {
        word.removesuffix("s") if len(word) > 4 else word
        for word in re.findall(r"[^\W_]+", text.casefold())
        if len(word) > 1 and word not in _FILLER and not word.isdigit()
    }


def overlap(query: set[str], text: str) -> float:
    """Fraction of meaningful query words present as whole tokens."""
    return len(query & terms(text)) / len(query) if query else 0.0
