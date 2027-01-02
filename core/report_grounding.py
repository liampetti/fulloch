"""Deterministic date and evidence checks for Deep Think reports."""

from __future__ import annotations

import re
from calendar import month_abbr
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from urllib.parse import urljoin, urlsplit

from utils import local_time
from utils.number_words import number_words

FLIGHT_REQUEST = re.compile(r"\b(?:flights?|airfares?)\b", re.I)
QUOTE_REQUEST = re.compile(
    r"(?i:\b(?:quot(?:e|ed|es)|stock prices?|share prices?|exchange rates?)\b)"
    r"|\b[A-Z][A-Z0-9.:-]{0,15}\s+(?i:shares|stock)\b"
    r"|\b(?i:my|our)\s+\$?[\w.:-]+\s+(?i:shares|stock)\b"
)
UPCOMING = re.compile(r"\b(?:upcoming|coming up|next (?!year\b|month\b|week\b))", re.I)
F1_REQUEST = re.compile(r"\b(?:formula\s*1|f1)\b", re.I)
ROLLING_HISTORY = re.compile(r"\b(?:last|past)\s+(\d{1,3}|[a-z-]+)\s+days?\b", re.I)
ENTITY_ID = re.compile(
    r"\b(?:light|switch|sensor|binary_sensor|climate|cover|lock|fan|vacuum|media_player|weather)"
    r"\.[a-z0-9_]+\b",
    re.I,
)
HOME_ROOM_DEVICE = re.compile(r"\b(?:my|the)\s+([\w -]+?)\s+(lights?|switch(?:es)?|sensors?)\b", re.I)
_HOME_AREA = re.compile(r"\b(?:upstairs|downstairs|front yard|back ?yard|(?:my|our) (?:house|home))\b", re.I)
_AREA_MEASUREMENT = re.compile(r"\b(?:temperatures?|humidity)\b", re.I)
# Analysis intent that turns a bare "my house/home" mention into a household
# data request ("do a deep analysis of my house") instead of public research.
_HOME_ANALYSIS = re.compile(
    r"\b(?:analy[sz]\w*|deep|report\w*|overview|audit|review|insight\w*|monitor\w*|trend\w*|"
    r"usage|energy|power|electric\w*|devic\w*|automation\w*|efficien\w*|improv\w*|pattern\w*|"
    r"problem\w*|safety|security|comfort|summary|investigat\w*|behaviou?r\w*)\b", re.I,
)
CLIMATE_DEVICE = re.compile(
    r"\b(?:a/?c|air[- ]?con(?:dition(?:er|ing)?)?|hvac|heat pumps?|thermostats?|"
    r"furnaces?|(?:mini[- ])?splits?|split systems?|climate)\b", re.I,
)
_CLIMATE_ACTIVITY = re.compile(
    r"\b(?:run(?:s|ning|time)?|ran|cycl(?:e[sd]?|ing)|duty cycle|compressor|activity|usage|"
    r"how (?:often|long)|been on|switch(?:ed|es)? on|turn(?:ed|s)? on)\b", re.I,
)
_NUMBERS = {number_words(n): n for n in range(1, 32)}
_MONTHS = {name.upper(): number for number, name in enumerate(month_abbr) if name}
_RACE_RANGE = re.compile(r"^(\d{1,2})(?:\s+([A-Z]{3}))?\s*[-–]\s*(\d{1,2})\s+([A-Z]{3})$", re.I)


def requests_climate_history(question: str) -> bool:
    return bool(CLIMATE_DEVICE.search(question) and _CLIMATE_ACTIVITY.search(question))


def is_home_request(question: str, *, home_scopes: Iterable[str] = ()) -> bool:
    """Keep explicit household queries out of the public retrieval pipeline."""
    room = HOME_ROOM_DEVICE.search(question)
    climate = requests_climate_history(question)
    home_measurement = _AREA_MEASUREMENT.search(question) or climate
    known_scope = home_measurement and any(
        re.search(rf"(?<!\w){re.escape(scope)}(?!\w)", question, re.I)
        for scope in home_scopes if scope.strip()
    )
    return bool(
        ENTITY_ID.search(question)
        or home_measurement and (_HOME_AREA.search(question) or known_scope)
        or _HOME_AREA.search(question) and _HOME_ANALYSIS.search(question)
        or climate and re.search(r"\b(?:my|our)\b", question, re.I)
        or room and (
            room[0].casefold().startswith("my ")
            or re.search(
                r"\b(?:room|hallway|kitchen|bathroom|bedroom|garage|office|garden|porch|basement|patio)\b",
                room[1], re.I,
            )
        )
        or re.search(r"\b(?:my home assistant|entity history)\b", question, re.I)
        or re.search(r"\bhome assistant\b", question, re.I)
        and re.search(r"\b(?:history|recorded states|recorder)\b", question, re.I)
    )


def history_window(question: str, as_of: datetime) -> tuple[datetime, datetime] | None:
    if match := ROLLING_HISTORY.search(question):
        value = match[1].casefold()
        days = int(value) if value.isdecimal() else _NUMBERS.get(value, 0)
        if 0 < days <= 366:
            return as_of - timedelta(days=days), as_of
    return None


def evidence_date(*values: object) -> date | None:
    """Use explicit dates from the supplied fields; never substitute retrieval time."""
    for value in values:
        if not isinstance(value, str):
            continue
        try:
            return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).date()
        except ValueError:
            pass
        dates = local_time.extract_dates(value)
        if len(dates) == 1:
            return date.fromisoformat(dates[0])
    return None


@dataclass(frozen=True)
class Race:
    name: str
    start: date
    end: date
    url: str
    location: str
    round_number: int


def f1_calendar_entries(html: bytes, year: int, today: date) -> list[Race]:
    from bs4 import BeautifulSoup

    entries = {}
    soup = BeautifulSoup(html, "html.parser")
    for link in soup.select(f'a[href^="/en/racing/{year}/"]'):
        lines = list(link.stripped_strings)
        round_match = re.fullmatch(r"ROUND (\d+)", lines[0]) if lines else None
        if round_match is None or "Chequered Flag" in lines:
            continue
        path = link["href"]
        title = next((line for line in lines if "GRAND PRIX" in line.upper()), None)
        for line in lines:
            match = _RACE_RANGE.fullmatch(line)
            if not match:
                continue
            day, month, end_day, end_month = match.groups()
            end_month_number = _MONTHS.get(end_month.upper())
            start_month_number = _MONTHS.get(month.upper()) if month else end_month_number
            if not start_month_number or not end_month_number:
                continue
            try:
                start = date(year, start_month_number, int(day))
                end = date(year + (end_month_number < start_month_number), end_month_number, int(end_day))
            except ValueError:
                continue
            if start <= end and end >= today and (title or path not in entries):
                location = lines[lines.index(title) - 1] if title else lines[1]
                name = title or f"{location} Grand Prix"
                entries[path] = Race(name, start, end, f"https://www.formula1.com{path}", location,
                                     int(round_match[1]))
            break
    return sorted(entries.values(), key=lambda event: (event.start, event.end))


def read_public_page(url: str) -> bytes | None:
    """Fetch bounded HTML from an already selected public source."""
    import requests

    try:
        with requests.get(url, stream=True, timeout=12, allow_redirects=False) as response:
            response.raise_for_status()
            if not response.ok or response.is_redirect:
                return None
            html = bytearray()
            for chunk in response.iter_content(65536):
                html.extend(chunk)
                if len(html) > 5_000_000:
                    return None
            return bytes(html)
    except requests.RequestException:
        return None


def next_f1_race(today: date) -> Race | None:
    """Pick the first weekend not yet finished on the official calendar."""
    for year in (today.year, today.year + 1):
        url = f"https://www.formula1.com/en/racing/{year}"
        if (html := read_public_page(url)) and (races := f1_calendar_entries(html, year, today)):
            return races[0]
    return None


def recent_issuer_releases(html: bytes, page: str, today: date) -> list[tuple[str, str, date]]:
    """Select dated same-site press-release links for financial and leadership updates."""
    from bs4 import BeautifulSoup

    site = urlsplit(page).hostname
    results = {}
    soup = BeautifulSoup(html, "html.parser")
    for link in soup.find_all("a", href=True):
        title = " ".join(link.stripped_strings)
        if not re.search(r"\b(?:CEO|board|leadership|financial results|earnings)\b", title, re.I):
            continue
        url = urljoin(page, link["href"])
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.hostname != site or url == page:
            continue
        enclosing = link.parent
        for _ in range(4):
            if enclosing is None:
                break
            text = enclosing.get_text(" ", strip=True)
            if len(text) > 650:
                break
            when = evidence_date(text)
            if when is not None:
                if today - timedelta(days=35) <= when <= today:
                    results[url] = (title, url, when)
                break
            enclosing = enclosing.parent
    return sorted(results.values(), key=lambda item: item[2], reverse=True)[:3]
