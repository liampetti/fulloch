"""Application-local time boundary.

Use this module for user-facing calendar dates and wall-clock timestamps rather
than ``datetime.now()`` or ``date.today()``. The timezone comes from
``general.timezone`` and falls back to UTC until initial setup chooses one.
"""
from __future__ import annotations

import datetime
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_tz: ZoneInfo | None = None
_ISO_DATE_RE = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")
_MONTHS = {name.casefold(): index for index, name in enumerate(
    ("January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"), 1)}
_MONTH_NAMES = "|".join([*_MONTHS, *(name[:3] for name in _MONTHS), "sept"])
_NAMED_DATE_RE = re.compile(
    rf"\b(?:(?P<month>{_MONTH_NAMES})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?"
    rf"|(?P<day_first>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<month_last>{_MONTH_NAMES})\.?)"
    r",?\s+(?P<year>(?:19|20)\d{2})\b", re.I,
)


def extract_dates(text: str) -> list[str]:
    """Normalize explicit ISO and named-month dates without inferring a year."""
    values = set()
    for value in _ISO_DATE_RE.findall(str(text)):
        try:
            values.add(datetime.datetime.fromisoformat(value).date().isoformat())
        except ValueError:
            continue
    for match in _NAMED_DATE_RE.finditer(str(text)):
        month = (match["month"] or match["month_last"]).casefold()
        number = next(index for name, index in _MONTHS.items() if name.startswith(month[:3]))
        try:
            values.add(datetime.date(int(match["year"]), number,
                                     int(match["day"] or match["day_first"])).isoformat())
        except ValueError:
            continue
    return sorted(values)


def is_valid_tz(name: str | None) -> bool:
    """Whether ``name`` is an IANA timezone, or is intentionally unset."""
    if name is None or not str(name).strip():
        return True
    try:
        ZoneInfo(str(name))
    except (ZoneInfoNotFoundError, KeyError):
        return False
    return True


def set_tz(name: str | None) -> bool:
    """Set the application timezone, returning ``False`` for an invalid name."""
    global _tz
    if name is None or not str(name).strip():
        _tz = None
        return True
    try:
        _tz = ZoneInfo(str(name))
    except (ZoneInfoNotFoundError, KeyError):
        return False
    return True


def get_tz() -> datetime.tzinfo:
    return _tz if _tz is not None else datetime.timezone.utc


def now() -> datetime.datetime:
    return datetime.datetime.now(tz=get_tz())


def today() -> datetime.date:
    return now().date()
