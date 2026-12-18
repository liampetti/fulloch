"""Bounded, read-only trip shopping through SerpApi's Google travel engines."""

import json
import logging
import re
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from itertools import islice, product
from typing import Any
from urllib.parse import urlencode
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import airportsdata
import requests
from dateutil.easter import easter

import utils.local_time as local_time
from utils.local_time import today as local_today
from utils.locale import household_locale
from utils.response_language import response as localized_response

from ._serpapi import api_key as _api_key
from ._serpapi import failure, public_url, sourced_result, text
from .thinking_context import get_artifact, get_artifacts
from .thinking_playbooks import thinking_playbook
from .tool_registry import ThinkingResult, tool

API_URL = "https://serpapi.com/search.json"
TIMEOUT_S = 10
MAX_OFFERS = 5
_MONTHS = {
    name: index
    for index, name in enumerate(
        (
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ),
        1,
    )
}
_NAMED_DATE_RE = re.compile(
    r"\b(?P<day>\d{1,2})(?:st|nd|rd|th)?\s*(?:of\s+)?"
    r"(?P<month>" + "|".join(_MONTHS) + r")(?:\s+(?P<year>20\d{2}))?\b",
    re.IGNORECASE,
)

logger = logging.getLogger(__name__)

def _available() -> bool:
    return bool(_api_key())


def _date(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(localized_response("travel_param_date", field=_travel_field(name)))
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        raise ValueError(localized_response("travel_param_date", field=_travel_field(name))) from None


def _travel_field(name: str) -> str:
    if name in {"return_date", "check_in", "check_out", "adults", "children"}:
        return localized_response(f"travel_field_{name}")
    return name


_PLACEHOLDER_VALUES = frozenset(
    {"origin", "destination", "departure_date", "return_date", "date", "city", "airport"}
)


@lru_cache(maxsize=1)
def _airports() -> dict:
    return airportsdata.load("IATA")


def _resolve_airport(value: object, field: str) -> tuple[str, str] | None:
    if not isinstance(value, str) or not value.strip():
        return None
    query = " ".join(value.split()).strip()
    if query.lower() in _PLACEHOLDER_VALUES:
        return None
    airports = _airports()
    direct = airports.get(query.upper())
    if isinstance(direct, dict):
        return query.upper(), str(direct.get("city") or direct.get("name") or query)
    if re.fullmatch(r"[A-Za-z]{3}", query):
        return query.upper(), query.upper()
    query_lower = query.lower()
    candidates = [
        airport
        for airport in airports.values()
        if isinstance(airport, dict)
        and (
            str(airport.get("city") or "").lower() == query_lower
            or str(airport.get("subd") or "").lower() == query_lower
        )
        and airport.get("iata")
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda airport: _airport_rank(airport, query_lower))
    airport = candidates[0]
    return str(airport["iata"]), str(airport.get("city") or airport.get("name") or query)


def _airport_rank(airport: dict, query_lower: str) -> tuple[bool, bool, str]:
    return (
        "international" not in str(airport.get("name") or "").lower(),
        not str(airport.get("name") or "").lower().startswith(query_lower),
        str(airport.get("iata")),
    )


def _home_airport() -> str | None:
    """Resolve an airport from the timezone's own city and airport metadata."""
    timezone_name = str(getattr(local_time.get_tz(), "key", "") or "")
    if "/" not in timezone_name:
        return None
    city = timezone_name.rsplit("/", 1)[1].replace("_", " ").lower()
    candidates = [
        airport
        for airport in _airports().values()
        if isinstance(airport, dict)
        and airport.get("iata")
        and str(airport.get("tz") or "") == timezone_name
        and str(airport.get("city") or "").lower() == city
    ]
    if not candidates:
        return None
    return str(min(candidates, key=lambda airport: _airport_rank(airport, city))["iata"])


def _home_city() -> str | None:
    """Return the city segment of a configured IANA timezone when available."""
    timezone_name = str(getattr(local_time.get_tz(), "key", "") or "")
    if "/" not in timezone_name:
        return None
    return timezone_name.rsplit("/", 1)[1].replace("_", " ")


def _future_departure_date(value: object) -> str | None:
    if not isinstance(value, str) or value.strip().lower() in _PLACEHOLDER_VALUES:
        return None
    try:
        requested = date.fromisoformat(value.strip())
    except ValueError:
        return None
    return requested.isoformat()


def _next_year_same_day(value: date, years: int) -> date:
    """Keep the requested month/day where possible; 29 February becomes 28."""
    target_year = value.year + years
    try:
        return value.replace(year=target_year)
    except ValueError:
        return value.replace(year=target_year, day=28)


def _future_trip_suggestion(departure: str, return_date: str | None) -> tuple[str, str | None]:
    """Propose the closest same-calendar future trip without silently using it."""
    depart = date.fromisoformat(departure)
    returning = date.fromisoformat(return_date) if return_date else None
    years = 1
    while True:
        suggested_depart = _next_year_same_day(depart, years)
        suggested_return = (
            _next_year_same_day(returning, years) if returning is not None else None
        )
        if suggested_return is not None and suggested_return <= suggested_depart:
            suggested_return = _next_year_same_day(returning, years + 1)
        if suggested_depart > local_today():
            return suggested_depart.isoformat(), suggested_return.isoformat() if suggested_return else None
        years += 1


def _split_compound_route(origin: object, destination: object) -> tuple[object, object]:
    """Accept a common `Hamburg-Sydney` route form without guessing place names."""
    if not isinstance(origin, str) or str(destination or "").strip():
        return origin, destination
    match = re.fullmatch(r"\s*(.+?)\s*(?:->|—|–|-)\s*([A-Za-z][A-Za-z .'-]+)\s*", origin)
    if not match:
        return origin, destination
    left, right = match.group(1).strip(), match.group(2).strip()
    return (left, right) if _resolve_airport(left, "origin") and _resolve_airport(right, "destination") else (origin, destination)


@lru_cache(maxsize=1)
def _named_places() -> dict[str, tuple[str, str]]:
    candidates: dict[str, list[dict]] = {}
    for airport in _airports().values():
        if not isinstance(airport, dict) or not airport.get("iata"):
            continue
        for field in ("city", "subd"):
            name = str(airport.get(field) or "").strip()
            if len(name) < 3:
                continue
            candidates.setdefault(name.lower(), []).append(airport)
    places = {}
    for name, airports in candidates.items():
        airport = min(airports, key=lambda item: _airport_rank(item, name))
        places[name] = (str(airport["iata"]), str(airport.get("city") or airport.get("name") or name))
    return places


def _locations_in_request(request: str) -> list[tuple[str, str]]:
    matches = []
    for name, resolved in _named_places().items():
        found = re.search(rf"\b{re.escape(name)}\b", request, re.IGNORECASE)
        if found is not None:
            matches.append((found.start(), resolved))
    matches.sort(key=lambda item: item[0])
    locations = []
    seen = set()
    for _position, location in matches:
        if location[0] not in seen:
            locations.append(location)
            seen.add(location[0])
    return locations


def _representative_departure_date(request: str) -> str:
    explicit_dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", request)
    if explicit_dates:
        resolved = _future_departure_date(explicit_dates[0])
        if resolved is not None:
            return resolved
    today = local_today()
    if re.search(r"\bnext year\b", request, re.IGNORECASE):
        year = today.year + 1
        if re.search(r"\beaster\b", request, re.IGNORECASE):
            return easter(year).isoformat()
        return date(year, today.month, today.day).isoformat()
    if re.search(r"\btomorrow\b", request, re.IGNORECASE):
        return (today + timedelta(days=1)).isoformat()
    return (today + timedelta(days=14)).isoformat()


def _request_trip_dates(request: str, *, today: date | None = None) -> tuple[str, str | None] | None:
    """Resolve a bounded natural-language flight-date range without an LLM guess.

    A trailing relative qualifier applies to an entire date range: "17 January
    to 3 March next year" therefore means 2027 for both dates, rather than a
    past January followed by a future March.
    """
    matches = list(_NAMED_DATE_RE.finditer(request))
    iso_dates = re.findall(r"\b20\d{2}-\d{2}-\d{2}\b", request)
    if iso_dates:
        try:
            dates = [date.fromisoformat(value) for value in iso_dates[:2]]
        except ValueError:
            return None
    elif matches:
        today = today or local_today()
        if re.search(r"\bnext year\b", request, re.IGNORECASE):
            default_year = today.year + 1
        elif re.search(r"\bthis year\b", request, re.IGNORECASE):
            default_year = today.year
        else:
            default_year = today.year
        dates = []
        for match in matches[:2]:
            try:
                dates.append(
                    date(
                        int(match.group("year") or default_year),
                        _MONTHS[match.group("month").lower()],
                        int(match.group("day")),
                    )
                )
            except ValueError:
                return None
        # With no stated year, use the next occurrence of the requested range.
        while dates and dates[0] <= today:
            dates[0] = _next_year_same_day(dates[0], 1)
    else:
        return None
    if not dates:
        return None
    departure = dates[0]
    returning = dates[1] if len(dates) > 1 else None
    if returning is not None:
        while returning <= departure:
            returning = _next_year_same_day(returning, 1)
    return departure.isoformat(), returning.isoformat() if returning else None


def resolve_flight_request(
    request: str, *, today: date | None = None,
) -> tuple[str, str, str, str | None] | None:
    """Resolve the route and dates for a simple fixed-date flight request."""
    locations = _locations_in_request(request)
    dates = _request_trip_dates(request, today=today)
    if len(locations) < 2 or dates is None:
        return None
    return locations[0][0], locations[1][0], *dates


def _is_travel_request(request: str) -> bool:
    if re.search(
        r"\b(flight|plane|travel|trip|itinerary|airport|layover|stopover|hotel|holiday|vacation)\b",
        request,
        re.IGNORECASE,
    ):
        return True
    if re.search(r"\b(go|leave|arrive|get)\b.*\b(to|from|somewhere|away|there)\b", request, re.IGNORECASE):
        return True
    return len(_locations_in_request(request)) >= 2 and bool(
        re.search(r"\b(then|after|before|possible|doable|same day)\b", request, re.IGNORECASE)
    )


thinking_playbook(
    name="travel planning",
    triggers=(),
    capabilities=("plan_travel", "search_flights_for_request", "search_flights", "assess_itinerary", "search_hotels"),
    matcher=_is_travel_request,
    fallback_capability="plan_travel",
)


def _positive(value: Any, name: str, maximum: int = 9) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(localized_response("travel_param_integer", field=_travel_field(name))) from None
    if not 0 <= number <= maximum:
        raise ValueError(localized_response("travel_param_range", field=_travel_field(name), maximum=maximum))
    return number


def _normalise_labeled_flight_args(
    origin: str,
    destination: str,
    departure_date: str,
    return_date: str | None,
    adults: int,
    children: int,
    cabin_class: str,
    max_stops: int,
) -> tuple[str, str, str, str | None, int, int, str, int]:
    """Recover the model's occasional ["origin", "HND", ...] positional form."""
    raw = (origin, destination, departure_date, return_date, adults, children, cabin_class, max_stops)
    values = {
        str(key).strip().lower(): value
        for key, value in zip(raw[::2], raw[1::2], strict=False)
        if isinstance(key, str)
    }
    required = {"origin", "destination", "departure_date"}
    if not required <= values.keys():
        return origin, destination, departure_date, return_date, adults, children, cabin_class, max_stops
    return (
        values["origin"],
        values["destination"],
        values["departure_date"],
        values.get("return_date"),
        values.get("adults", 1),
        values.get("children", 0),
        values.get("cabin_class", "economy"),
        values.get("max_stops", 2),
    )


def _search(params: dict[str, Any]) -> dict:
    key = _api_key()
    if not key:
        return {
            "error": localized_response("travel_not_configured")
        }
    try:
        response = requests.get(API_URL, params={**params, "api_key": key}, timeout=TIMEOUT_S)
        status_code = getattr(response, "status_code", 200)
        if status_code in {401, 403}:
            return {"error": localized_response("travel_auth_failed")}
        if status_code >= 400:
            try:
                provider_error = str(response.json().get("error") or "").strip()
            except (AttributeError, ValueError):
                provider_error = ""
            safe_params = {name: value for name, value in params.items() if name != "api_key"}
            logger.warning(
                "Travel search provider rejected request (HTTP %d, params=%r, error=%s)",
                status_code,
                safe_params,
                provider_error or "unavailable",
            )
            detail = f": {provider_error}" if provider_error else "."
            return {"error": localized_response("travel_provider_rejected", detail=detail)}
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Travel search request failed error_type=%s", type(exc).__name__)
        return {"error": localized_response("travel_unavailable")}
    if not isinstance(payload, dict):
        return {"error": localized_response("travel_invalid_response")}
    if payload.get("error"):
        if "api key" in str(payload["error"]).lower():
            logger.warning("Travel search provider returned an authentication error payload")
            return {"error": localized_response("travel_auth_failed")}
        logger.warning("Travel search provider returned an error payload; provider detail withheld")
        return {"error": localized_response("travel_failed")}
    return payload


def _flight_summary(item: dict) -> str:
    legs = item.get("flights") or []
    first = legs[0] if legs else {}
    last = legs[-1] if legs else {}
    departure = _airport(first.get("departure_airport"), "origin")
    arrival = _airport(last.get("arrival_airport"), "destination")
    airline = first.get("airline") or localized_response("travel_carrier_unavailable")
    duration = item.get("total_duration")
    duration_text = (localized_response("travel_duration", duration=duration) if isinstance(duration, int)
                     else localized_response("travel_duration_unavailable"))
    stops = max(len(legs) - 1, 0)
    price = item.get("price")
    price_text = str(price) if price is not None else localized_response("travel_price_unavailable")
    return localized_response("travel_flight_summary", carrier=airline, departure=_schedule_text(departure),
                              arrival=_schedule_text(arrival), stops=stops, duration=duration_text, price=price_text)


def _offset_text(value: datetime) -> str | None:
    offset = value.utcoffset()
    if offset is None:
        return None
    total_seconds = int(offset.total_seconds())
    sign = "+" if total_seconds >= 0 else "-"
    hours, remainder = divmod(abs(total_seconds), 3600)
    return f"{sign}{hours:02d}:{remainder // 60:02d}"


@lru_cache(maxsize=1024)
def _airport_timezone(airport_id: str) -> str | None:
    airport = _airports().get(airport_id.upper())
    timezone_name = airport.get("tz") if isinstance(airport, dict) else None
    return str(timezone_name) if timezone_name else None


def _airport(value: object, fallback: str) -> dict:
    value = value if isinstance(value, dict) else {}
    airport_id = str(value.get("id") or fallback)
    local_time = str(value.get("time") or "")
    utc_time = None
    timezone_offset = None
    timezone_name = _airport_timezone(airport_id)
    try:
        parsed = datetime.fromisoformat(local_time.replace("Z", "+00:00"))
        if parsed.tzinfo is None and timezone_name is not None:
            try:
                parsed = parsed.replace(tzinfo=ZoneInfo(timezone_name))
            except ZoneInfoNotFoundError:
                timezone_name = None
        timezone_offset = _offset_text(parsed)
        if timezone_offset is not None:
            utc_time = parsed.astimezone(timezone.utc).isoformat()
    except ValueError:
        pass
    return {
        "id": airport_id,
        "name": str(value.get("name") or value.get("id") or fallback),
        "time": local_time,
        "timezone": timezone_name,
        "timezone_offset": timezone_offset,
        "utc_time": utc_time,
    }


def _schedule_text(airport: dict) -> str:
    local_time = airport.get("time") or localized_response("travel_time_unavailable")
    timezone_offset = airport.get("timezone_offset")
    return localized_response("travel_schedule", airport=airport.get('id', 'airport'), time=local_time,
                              offset=f" ({timezone_offset})" if timezone_offset else "")


def _schedule_datetime(value: object, name: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an ISO timestamp with a UTC offset.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"{name} must be an ISO timestamp with a UTC offset.") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name} must include a UTC offset.")
    return parsed


def _schedule_value(record: dict, field: str) -> object:
    value = record.get(field)
    if isinstance(value, dict):
        return value.get("utc_time") or value.get("local_time") or value.get("time")
    return value


def _schedule_error(message: str) -> str:
    """Translate known validation errors without changing chronology decisions."""
    match = re.fullmatch(r"(.+) must (be an ISO timestamp with a UTC offset|include a UTC offset)\.", message)
    if not match:
        return message
    field, problem = match.groups()
    window = re.fullmatch(r"stop window (\d+) (start|end)", field)
    leg = re.fullmatch(r"leg (\d+) (departure|arrival)", field)
    if window:
        field = localized_response(f"itinerary_field_window_{window.group(2)}", index=window.group(1))
    elif leg:
        field = localized_response(f"itinerary_field_{leg.group(2)}", index=leg.group(1))
    key = "itinerary_timestamp_invalid" if problem.startswith("be ") else "itinerary_offset_missing"
    return localized_response(key, field=field)


def _evaluate_itinerary(legs: list, windows: list) -> str:
    if len(windows) != len(legs) + 1:
        return localized_response("itinerary_windows_count")
    parsed_windows = []
    for index, window in enumerate(windows, 1):
        if not isinstance(window, dict):
            return localized_response("itinerary_window_object", index=index)
        try:
            start = _schedule_datetime(window.get("start"), f"stop window {index} start")
            end = _schedule_datetime(window.get("end"), f"stop window {index} end")
        except ValueError as exc:
            return _schedule_error(str(exc))
        if end < start:
            return localized_response("itinerary_window_order", index=index)
        parsed_windows.append((start, end, str(window.get("location") or f"stop {index}")))

    parsed_legs = []
    for index, leg in enumerate(legs, 1):
        if not isinstance(leg, dict):
            return localized_response("itinerary_leg_object", index=index)
        try:
            departure = _schedule_datetime(_schedule_value(leg, "departure"), f"leg {index} departure")
            arrival = _schedule_datetime(_schedule_value(leg, "arrival"), f"leg {index} arrival")
        except ValueError as exc:
            return _schedule_error(str(exc))
        if arrival < departure:
            return localized_response("itinerary_leg_arrival_before_departure", index=index)
        parsed_legs.append((departure, arrival))

    failures = []
    for index, (departure, arrival) in enumerate(parsed_legs):
        source_start, _, source_name = parsed_windows[index]
        _, destination_end, destination_name = parsed_windows[index + 1]
        if departure < source_start:
            failures.append(localized_response("itinerary_early_departure", index=index + 1, place=source_name,
                                               actual=departure.isoformat(), bound=source_start.isoformat()))
        if arrival > destination_end:
            failures.append(localized_response("itinerary_late_arrival", index=index + 1, place=destination_name,
                                               actual=arrival.isoformat(), bound=destination_end.isoformat()))
        if index and departure < parsed_legs[index - 1][1]:
            failures.append(localized_response("itinerary_leg_departure_before_arrival", index=index + 1, previous=index))
    if failures:
        return localized_response("itinerary_not_feasible", failures="\n- ".join(failures))
    return localized_response("itinerary_feasible")


def _flight_artifact(item: dict, params: dict, departure_date: str, return_date: str | None) -> dict:
    """Return the small, token-free record used by the completed plan card."""
    legs = [leg for leg in (item.get("flights") or []) if isinstance(leg, dict)]
    first, last = (legs[0], legs[-1]) if legs else ({}, {})
    segments = []
    airlines = []
    for leg in legs:
        airline = str(leg.get("airline") or "")
        if airline and airline not in airlines:
            airlines.append(airline)
        segments.append(
            {
                "airline": airline or "Carrier unavailable",
                "flight_number": str(leg.get("flight_number") or ""),
                "departure": _airport(leg.get("departure_airport"), params["departure_id"]),
                "arrival": _airport(leg.get("arrival_airport"), params["arrival_id"]),
                "duration_minutes": leg.get("duration") if isinstance(leg.get("duration"), int) else None,
            }
        )
    return {
        "type": "flight_search",
        "route": {"origin": params["departure_id"], "destination": params["arrival_id"]},
        "departure_date": departure_date,
        "return_date": return_date,
        "travellers": params["adults"] + params["children"],
        "cabin": {1: "Economy", 2: "Premium economy", 3: "Business", 4: "First"}[params["travel_class"]],
        "currency": params["currency"],
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "offer": {
            "price": item.get("price") if isinstance(item.get("price"), (int, float, str)) else None,
            "duration_minutes": item.get("total_duration") if isinstance(item.get("total_duration"), int) else None,
            "stops": max(len(legs) - 1, 0),
            "airlines": airlines,
            "departure": _airport(first.get("departure_airport"), params["departure_id"]),
            "arrival": _airport(last.get("arrival_airport"), params["arrival_id"]),
            "segments": segments,
        },
    }


def _offer_matches_request(item: object, departure_id: str, arrival_id: str, departure_date: str) -> bool:
    """Require provider schedules to match the requested leg before reporting them."""
    if not isinstance(item, dict):
        return False
    legs = [leg for leg in item.get("flights") or [] if isinstance(leg, dict)]
    if not legs:
        return False
    first, last = legs[0], legs[-1]
    departure = first.get("departure_airport")
    arrival = last.get("arrival_airport")
    if not isinstance(departure, dict) or not isinstance(arrival, dict):
        return False
    if str(departure.get("id") or "").upper() != departure_id.upper():
        return False
    if str(arrival.get("id") or "").upper() != arrival_id.upper():
        return False
    return str(departure.get("time") or "")[:10] == departure_date


def _round_trip_offer(outbound: dict, inbound: dict, params: dict) -> dict:
    """Pair provider-selected outbound and inbound legs into one priced option."""
    outbound_offer = _flight_artifact(outbound, params, "", None)["offer"]
    inbound_offer = _flight_artifact(inbound, params, "", None)["offer"]
    return {
        # Google Flights supplies the fare after an outbound selection. Preserve
        # it as provider-quoted rather than deriving a sum of independent legs.
        "price": inbound.get("price") if isinstance(inbound.get("price"), (int, float, str)) else None,
        "currency": params["currency"],
        "outbound": outbound_offer,
        "inbound": inbound_offer,
    }


def _round_trip_summary(offer: dict) -> str:
    outbound = offer.get("outbound") if isinstance(offer.get("outbound"), dict) else {}
    inbound = offer.get("inbound") if isinstance(offer.get("inbound"), dict) else {}
    outbound_departure = outbound.get("departure") if isinstance(outbound.get("departure"), dict) else {}
    outbound_arrival = outbound.get("arrival") if isinstance(outbound.get("arrival"), dict) else {}
    inbound_departure = inbound.get("departure") if isinstance(inbound.get("departure"), dict) else {}
    inbound_arrival = inbound.get("arrival") if isinstance(inbound.get("arrival"), dict) else {}
    carriers = []
    for leg in (outbound, inbound):
        for airline in leg.get("airlines") or []:
            if str(airline) not in carriers:
                carriers.append(str(airline))
    return localized_response(
        "travel_round_trip_summary", carrier=", ".join(carriers) or localized_response("travel_carrier_unavailable"),
        out_departure=_schedule_text(outbound_departure), out_arrival=_schedule_text(outbound_arrival),
        back_departure=_schedule_text(inbound_departure), back_arrival=_schedule_text(inbound_arrival),
        price=f"{offer.get('price', 'unavailable')} {offer.get('currency', '')}".strip(),
    )


def _already_retrieved_flight_search(
    origin: str,
    destination: str,
    departure_date: str,
    return_date: str | None,
    travellers: int,
    cabin: str,
) -> bool:
    """Avoid spending a second provider call on equivalent resolved constraints."""
    journey_type = "round_trip" if return_date is not None else "one_way"
    for record in get_artifacts():
        data = record.get("data")
        if not isinstance(data, dict) or data.get("type") != "flight_search":
            continue
        route = data.get("route")
        if (
            isinstance(route, dict)
            and route.get("origin") == origin
            and route.get("destination") == destination
            and data.get("departure_date") == departure_date
            and data.get("return_date") == return_date
            and data.get("travellers") == travellers
            and data.get("cabin") == cabin
            and data.get("journey_type", "one_way") == journey_type
        ):
            return True
    return False


@tool(
    name="search_flights_for_request",
    description=(
        "Planning-worker-only flight search for a natural-language fixed-date request. "
        "It resolves a city pair and relative date range deterministically before retrieving "
        "read-only Google Flights results."
    ),
    available=_available,
    deep_think_only=True,
    thinking_outcome=True,
)
def search_flights_for_request(request: str) -> str:
    """Resolve a simple natural-language flight request before its typed search."""
    if not isinstance(request, str) or not request.strip():
        return ThinkingResult(
            localized_response("travel_origin_destination_dates"),
            status="needs_input",
            scope="A natural-language flight request is required.",
        )
    locations = _locations_in_request(request)
    dates = _request_trip_dates(request)
    if len(locations) < 2:
        return ThinkingResult(
            localized_response("travel_origin_destination"),
            status="needs_input",
            scope="Both flight endpoints are required.",
        )
    if dates is None:
        return ThinkingResult(
            localized_response("travel_departure_date"),
            status="needs_input",
            scope="The requested flight dates could not be resolved.",
        )
    departure, returning = dates
    return search_flights(locations[0][0], locations[1][0], departure, returning)


@tool(
    name="search_flights",
    description=(
        "Planning-worker-only flight search. Requires a destination and departure_date; when exactly one "
        "endpoint is omitted, the household's timezone-derived home airport is used. "
        "return_date is optional for a one-way search. Use IATA airport/city codes and ISO dates. "
        "Results are read-only, not bookings."
    ),
    available=_available,
    deep_think_only=True,
    thinking_outcome=True,
)
def search_flights(
    origin: str = "",
    destination: str = "",
    departure_date: str = "",
    return_date: str | None = None,
    adults: int = 1,
    children: int = 0,
    cabin_class: str = "economy",
    max_stops: int = 2,
) -> str:
    """Return bounded, normalized one-way or round-trip offers without booking links."""
    (
        origin,
        destination,
        departure_date,
        return_date,
        adults,
        children,
        cabin_class,
        max_stops,
    ) = _normalise_labeled_flight_args(
        origin, destination, departure_date, return_date, adults, children, cabin_class, max_stops
    )
    origin, destination = _split_compound_route(origin, destination)
    locale = household_locale()
    home_city = _home_city()
    home_airport = _home_airport()
    inferred_home_endpoint = False
    if home_city or home_airport:
        if not str(origin or "").strip() and str(destination or "").strip():
            origin = home_city or home_airport
            inferred_home_endpoint = True
        elif str(origin or "").strip() and not str(destination or "").strip():
            destination = home_city or home_airport
            inferred_home_endpoint = True
    if (
        not isinstance(origin, str)
        or not origin.strip()
        or not isinstance(destination, str)
        or not destination.strip()
    ):
        return ThinkingResult(localized_response("travel_endpoints_required"), status="needs_input", scope="Both flight endpoints are required.")
    resolved_origin = _resolve_airport(origin, "origin")
    resolved_destination = _resolve_airport(destination, "destination")
    if resolved_origin is None or resolved_destination is None:
        return ThinkingResult(
            localized_response("travel_invalid_endpoints"),
            status="needs_input",
            scope="At least one flight endpoint could not be resolved.",
            recovery={
                "kind": "identifier_resolution",
                "fields": [field for field, value in (("origin", resolved_origin), ("destination", resolved_destination)) if value is None],
                "requires_user": False,
                "suggested_actions": ["external_information", "plan_travel"],
            },
        )
    depart = _future_departure_date(departure_date)
    if depart is None:
        return ThinkingResult(localized_response("travel_departure_invalid"), status="needs_input", scope="A future ISO departure date is required.")
    try:
        returning = _date(return_date, "return_date") if return_date is not None else None
        adults, children = _positive(adults, "adults"), _positive(children, "children")
    except ValueError as exc:
        return ThinkingResult(str(exc), status="needs_input", scope="The requested flight dates or passenger counts are invalid.")
    if depart <= local_today().isoformat() or (returning is not None and returning <= local_today().isoformat()):
        suggested_depart, suggested_return = _future_trip_suggestion(depart, returning)
        date_text = (
            f"{suggested_depart} to {suggested_return}"
            if suggested_return is not None
            else suggested_depart
        )
        return ThinkingResult(
            localized_response("travel_past_dates", dates=date_text),
            status="needs_input",
            scope="The requested fixed flight dates have already passed.",
            recovery={
                "kind": "confirmation",
                "requires_user": True,
                "proposal": {"departure_date": suggested_depart, "return_date": suggested_return},
                "resume_action": {
                    "intent": "search_flights",
                    "args": [origin, destination, suggested_depart, suggested_return, adults, children, cabin_class, max_stops],
                },
            },
        )
    if returning is not None and returning <= depart:
        return ThinkingResult(localized_response("travel_return_invalid"), status="needs_input", scope="The requested return date is invalid.")
    if adults < 1:
        return ThinkingResult(localized_response("travel_adult_required"), status="needs_input", scope="At least one adult is required.")
    try:
        travel_class = {"economy": 1, "premium_economy": 2, "business": 3, "first": 4}[cabin_class]
        stops = min(max(int(max_stops), 0), 2) + 1
    except (KeyError, TypeError, ValueError):
        return ThinkingResult(localized_response("travel_cabin_stops_invalid"), status="needs_input", scope="The requested cabin class or stop limit is invalid.")
    canonical_origin = (
        home_airport if inferred_home_endpoint and origin == home_city and home_airport else resolved_origin[0]
    )
    canonical_destination = (
        home_airport if inferred_home_endpoint and destination == home_city and home_airport else resolved_destination[0]
    )
    cabin = {1: "Economy", 2: "Premium economy", 3: "Business", 4: "First"}[travel_class]
    if _already_retrieved_flight_search(
        canonical_origin, canonical_destination, depart, returning, adults + children, cabin
    ):
        return ThinkingResult(
            localized_response("travel_duplicate_search"),
            status="rejected",
            scope="The same resolved route, dates, travellers, and cabin already have retrieved flight evidence.",
        )
    params = {
        "engine": "google_flights",
        "departure_id": origin if inferred_home_endpoint and origin == home_city else resolved_origin[0],
        "arrival_id": destination if inferred_home_endpoint and destination == home_city else resolved_destination[0],
        "outbound_date": depart,
        "type": 1 if returning is not None else 2,
        "adults": adults,
        "children": children,
        "travel_class": travel_class,
        "stops": stops,
        "currency": locale.currency,
        "hl": "en",
    }
    if returning is not None:
        params["return_date"] = returning
    first = _search(params)
    departures = first.get("best_flights") or first.get("other_flights") or []
    if inferred_home_endpoint and home_city and home_airport and (first.get("error") or not departures):
        params = {
            **params,
            **({"departure_id": home_airport} if origin == home_city else {"arrival_id": home_airport}),
        }
        first = _search(params)
    if first.get("error"):
        return ThinkingResult(str(first["error"]), status="unavailable", scope="The flight provider did not return schedule evidence.")
    departures = first.get("best_flights") or first.get("other_flights") or []
    if not departures:
        return ThinkingResult(localized_response("travel_flights_empty"), status="rejected", scope="No retrieved offer matched the requested flight constraints.", next_actions=("search_flights",))
    selected_outbound = next((item for item in departures if isinstance(item, dict)), None)
    if selected_outbound is None:
        return ThinkingResult(localized_response("travel_flights_empty"), status="rejected", scope="No retrieved offer matched the requested flight constraints.", next_actions=("search_flights",))
    if not _offer_matches_request(
        selected_outbound, canonical_origin, canonical_destination, depart
    ):
        return ThinkingResult(
            localized_response("travel_outbound_mismatch"),
            status="unavailable",
            scope="The provider's outbound schedule could not be verified against the requested flight leg.",
        )
    token = selected_outbound.get("departure_token")
    if returning is not None and not isinstance(token, str):
        return ThinkingResult(
            localized_response("travel_outbound_not_selectable"),
            status="unavailable",
            scope="A complete round-trip fare could not be retrieved from the provider response.",
        )
    result = _search({**params, "departure_token": token}) if returning is not None else first
    if result.get("error"):
        return ThinkingResult(str(result["error"]), status="unavailable", scope="The flight provider did not return schedule evidence.")
    offers = (result.get("best_flights") or result.get("other_flights") or [])[:MAX_OFFERS]
    if not offers:
        return ThinkingResult(localized_response("travel_flights_empty"), status="rejected", scope="No retrieved offer matched the requested flight constraints.", next_actions=("search_flights",))
    if returning is not None:
        evidence_offers = [
            _round_trip_offer(selected_outbound, item, params)
            for item in offers
            if _offer_matches_request(item, canonical_destination, canonical_origin, returning)
        ]
        if not evidence_offers:
            return ThinkingResult(
                localized_response("travel_return_mismatch"),
                status="unavailable",
                scope="A complete round-trip fare could not be verified against both requested flight legs.",
            )
        text = localized_response("travel_round_trip_title") + "\n" + "\n".join(
            f"{index}. {_round_trip_summary(offer)}"
            for index, offer in enumerate(evidence_offers, 1)
        )
    else:
        evidence_offers = [
            _flight_artifact(item, params, depart, None)["offer"]
            for item in offers
            if _offer_matches_request(item, canonical_origin, canonical_destination, depart)
        ]
        if not evidence_offers:
            return ThinkingResult(
                localized_response("travel_schedule_mismatch"),
                status="unavailable",
                scope="The provider's flight schedules could not be verified against the requested leg.",
            )
        text = localized_response("travel_flights_title") + "\n" + "\n".join(
            f"{index}. {_flight_summary(item)}"
            for index, item in enumerate(offers, 1)
            if isinstance(item, dict) and _offer_matches_request(item, canonical_origin, canonical_destination, depart)
        )
    artifact = {
        "type": "flight_search",
        "journey_type": "round_trip" if returning is not None else "one_way",
        "route": {"origin": canonical_origin, "destination": canonical_destination},
        "departure_date": depart,
        "return_date": returning,
        "travellers": params["adults"] + params["children"],
        "cabin": cabin,
        "currency": params["currency"],
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "offers": evidence_offers,
        # Retain the old single-offer shape for existing report-card consumers.
        "offer": evidence_offers[0],
    }
    route_origin_name = home_city if inferred_home_endpoint and origin == home_city else resolved_origin[1]
    route_destination_name = (
        home_city if inferred_home_endpoint and destination == home_city else resolved_destination[1]
    )
    return ThinkingResult(
        localized_response("travel_resolved_route", date=depart, origin=route_origin_name,
                           origin_code=canonical_origin, destination=route_destination_name,
                           destination_code=canonical_destination, results=text),
        evidence={
            "journey_type": artifact["journey_type"],
            "route": {"origin": canonical_origin, "destination": canonical_destination},
            "departure_date": depart,
            "return_date": returning,
            "currency": params["currency"],
            "travellers": artifact["travellers"],
            "cabin": artifact["cabin"],
            "offers": evidence_offers,
        },
        scope=(
            f"Up to {len(evidence_offers)} retrieved {'round-trip' if returning is not None else 'one-way'} offers "
            f"for {canonical_origin} to {canonical_destination} on {depart}."
        ),
        next_actions=("search_flights", "plan_travel"),
        artifact=artifact,
    )


@tool(
    name="plan_travel",
    description=(
        "Plan a natural-language multi-stop trip. Resolves named places, selects a representative future date, "
        "and retrieves each adjacent flight leg with timezone-aware schedule data."
    ),
    available=_available,
    deep_think_only=True,
    thinking_outcome=True,
)
def plan_travel(request: str) -> str:
    """Run the travel tool's complete evidence path for an ordered itinerary."""
    if not isinstance(request, str) or not request.strip():
        return ThinkingResult(localized_response("travel_plan_places"), status="needs_input", scope="An ordered multi-stop travel request is required.")
    stops = _locations_in_request(request)
    home_city = _home_city()
    home = _resolve_airport(home_city, "home") if home_city else None
    if len(stops) == 1 and home is not None:
        # A lone destination ordinarily means a trip from home; retain the
        # reverse direction when the request explicitly starts from that city.
        city = re.escape(stops[0][1])
        stops = [stops[0], home] if re.search(rf"\bfrom\s+{city}\b", request, re.IGNORECASE) else [home, stops[0]]
    if len(stops) < 2:
        return ThinkingResult(localized_response("travel_home_unknown"), status="needs_input", scope="At least one travel endpoint is required and no home airport default is available.")
    departure_date = _representative_departure_date(request)

    results = []
    legs = []
    leg_offers = []
    leg_contexts = []
    artifact = None
    for index, ((origin, _location), (destination, _next_location)) in enumerate(
        zip(stops, stops[1:], strict=False), 1
    ):
        origin_arg = "" if home is not None and origin == home[0] else origin
        destination_arg = "" if home is not None and destination == home[0] else destination
        result = search_flights(origin_arg, destination_arg, departure_date)
        if isinstance(result, ThinkingResult) and result.thinking_status != "evidence":
            return result
        flight_artifact = getattr(result, "artifact", None)
        if not isinstance(flight_artifact, dict):
            return ThinkingResult(localized_response("travel_schedule_missing"), status="unavailable", scope="At least one itinerary leg had no schedule artifact.")
        offer = flight_artifact.get("offer")
        if not isinstance(offer, dict):
            return ThinkingResult(localized_response("travel_schedule_incomplete"), status="unavailable", scope="At least one itinerary leg had an incomplete schedule artifact.")
        legs.append({"departure": offer.get("departure"), "arrival": offer.get("arrival")})
        offers = result.evidence.get("offers") if isinstance(result.evidence, dict) else None
        if not isinstance(offers, list) or not offers:
            return ThinkingResult(localized_response("travel_offers_missing"), status="unavailable", scope="At least one itinerary leg had no bounded offer list.")
        leg_offers.append(offers)
        leg_contexts.append(
            {
                key: flight_artifact.get(key)
                for key in ("route", "departure_date", "currency", "retrieved_at")
            }
        )
        results.append(localized_response("travel_plan_leg", index=index, result=result))
        artifact = artifact or flight_artifact

    text = localized_response("travel_plan_result", date=departure_date, legs="\n".join(results))
    plan_artifact = {
        "type": "travel_plan",
        "request": request,
        "legs": legs,
        "leg_offers": leg_offers,
        "leg_contexts": leg_contexts,
        "representative": artifact,
    }
    return ThinkingResult(
        text,
        evidence={"departure_date": departure_date, "legs": legs, "offers_per_leg": [len(items) for items in leg_offers]},
        scope=f"Retrieved one representative offer for each of {len(legs)} itinerary legs.",
        next_actions=("assess_itinerary", "search_flights", "search_hotels"),
        artifact=plan_artifact,
    )


def _assess_itinerary_legs(legs: list) -> str:
    """Check retrieved leg chronology without asking the worker to reconstruct schedules."""
    parsed = []
    for index, leg in enumerate(legs, 1):
        try:
            departure = _schedule_datetime(_schedule_value(leg, "departure"), f"leg {index} departure")
            arrival = _schedule_datetime(_schedule_value(leg, "arrival"), f"leg {index} arrival")
        except ValueError as exc:
            return str(exc)
        if arrival < departure:
            return f"Leg {index} arrives before it departs."
        if parsed and departure < parsed[-1][1]:
            return f"Leg {index} departs before leg {index - 1} arrives."
        parsed.append((departure, arrival))
    return "Retrieved itinerary is chronologically feasible between its flight legs."


def _display_itinerary_assessment(assessment: str) -> str:
    """Translate presentation only; feasibility decisions remain structured separately."""
    if assessment == "Retrieved itinerary is chronologically feasible between its flight legs.":
        return localized_response("itinerary_chronology_feasible")
    if assessment == "No chronologically compatible itinerary exists among the retrieved offer combinations.":
        return localized_response("itinerary_no_combination")
    match = re.fullmatch(r"Leg (\d+) arrives before it departs\.", assessment)
    if match:
        return localized_response("itinerary_leg_arrival_before_departure", index=match.group(1))
    match = re.fullmatch(r"Leg (\d+) departs before leg (\d+) arrives\.", assessment)
    if match:
        return localized_response("itinerary_leg_departure_before_arrival", index=match.group(1), previous=match.group(2))
    return _schedule_error(assessment)


def _best_retrieved_itinerary(leg_offers: list) -> list | None:
    """Return the first chronologically compatible bounded offer combination."""
    if not isinstance(leg_offers, list) or not leg_offers or any(
        not isinstance(offers, list) or not offers for offers in leg_offers
    ):
        return None
    for offers in islice(product(*leg_offers), 125):
        legs = [
            {"departure": offer.get("departure"), "arrival": offer.get("arrival")}
            for offer in offers
            if isinstance(offer, dict)
        ]
        if len(legs) == len(leg_offers) and "feasible" in _assess_itinerary_legs(legs).lower():
            return legs
    return None


@tool(
    name="assess_itinerary",
    description="Assess a plan_travel Artifact reference using its retrieved schedules. Do not pass schedule JSON.",
    available=_available,
    deep_think_only=True,
    thinking_outcome=True,
)
def assess_itinerary(artifact_id: str) -> str:
    record = get_artifact(artifact_id)
    data = record.get("data") if isinstance(record, dict) else None
    legs = data.get("legs") if isinstance(data, dict) else None
    if not isinstance(legs, list):
        return ThinkingResult(
            localized_response("travel_artifact_unavailable"), status="needs_input", scope="A valid travel-plan artifact reference is required."
        )
    leg_offers = data.get("leg_offers") if isinstance(data, dict) else None
    best_legs = _best_retrieved_itinerary(leg_offers) if leg_offers is not None else legs
    assessment = _assess_itinerary_legs(best_legs) if isinstance(best_legs, list) else "No chronologically compatible itinerary exists among the retrieved offer combinations."
    request = data.get("request") if isinstance(data, dict) else ""
    if isinstance(request, str) and re.search(
        r"\b(breakfast|lunch|dinner|morning|afternoon|evening|appointment|meeting|event)\b",
        request,
        re.IGNORECASE,
    ):
        return ThinkingResult(
            localized_response("itinerary_preliminary", assessment=_display_itinerary_assessment(assessment)),
            evidence={"artifact_id": artifact_id, "legs_checked": len(legs), "activity_windows_checked": False, "schedule_assessment": assessment},
            scope="This preliminary result covers bounded retrieved flight combinations, not the requested activity windows.",
            next_actions=("search_flights",),
        )
    status = "evidence" if "feasible" in assessment.lower() else "rejected"
    return ThinkingResult(
        _display_itinerary_assessment(assessment),
        status=status,
        evidence={"artifact_id": artifact_id, "legs_checked": len(legs), "combination_checked": best_legs is not None},
        scope="Only bounded retrieved flight combinations were checked; requested activity windows need additional evidence.",
        next_actions=("search_flights",),
    )


def evaluate_itinerary(legs_json: str, windows_json: str) -> str:
    """Legacy deterministic helper retained for direct callers and tests only."""
    try:
        legs = json.loads(legs_json)
        windows = json.loads(windows_json)
    except (TypeError, json.JSONDecodeError):
        return localized_response("itinerary_invalid_json")
    if not isinstance(legs, list) or not isinstance(windows, list):
        return localized_response("itinerary_not_arrays")
    return _evaluate_itinerary(legs, windows)


def is_travel_exploration(request: str) -> bool:
    return bool(re.search(
        r"\b(?:where (?:can|could|should) (?:i|we) (?:fly|travel)|"
        r"(?:explore|suggest|find|compare) .{0,60}\b(?:destinations|weekend getaways)|"
        r"(?:cheap|affordable|flexible) (?:destinations|weekend trips|getaways))\b",
        request, re.I,
    ))


@tool(
    description="Google Travel Explore destinations, flexible or fixed ISO trip dates. max_fare caps airfare only.",
    available=_available, deep_think_only=True, thinking_outcome=True,
)
def explore_destinations(
    origin: str, month: int = 0, duration: str = "weekend", max_fare: float | None = None,
    adults: int = 1, nonstop: bool = False, outbound_date: str = "", return_date: str = "",
) -> str:
    departure = _resolve_airport(origin, "origin")
    durations = {"weekend": 1, "week": 2, "two weeks": 3}
    today = local_time.today()
    fixed_dates = None
    try:
        adults = _positive(adults, "adults")
        if (departure is None or type(month) is not int or not (month == 0 or
                1 <= month <= 12 and (month - today.month) % 12 < 6)):
            raise ValueError
        if not (adults and isinstance(duration, str) and duration in durations and isinstance(nonstop, bool)):
            raise ValueError
        if max_fare is not None and (type(max_fare) not in (int, float) or not 0 < max_fare <= 100000):
            raise ValueError
        if outbound_date or return_date:
            start, end = date.fromisoformat(outbound_date), date.fromisoformat(return_date)
            if month or start < today or end <= start:
                raise ValueError
            fixed_dates = (start, end)
    except (TypeError, ValueError):
        return failure("needs_input", "Supply a departure airport or city, a month within six months, "
                       "or a fixed pair of ISO trip dates; the airfare limit is optional.")

    locale = household_locale()
    params = {
        "engine": "google_travel_explore", "departure_id": departure[0],
        "travel_mode": 1, "type": 1, "adults": adults,
        "stops": 0 if nonstop else 2, "hl": "en", "gl": (locale.territory or "US").lower(),
        "currency": locale.currency,
    }
    if fixed_dates:
        params.update(outbound_date=fixed_dates[0].isoformat(), return_date=fixed_dates[1].isoformat())
    else:
        params.update(month=month, travel_duration=durations[duration])
    if max_fare is not None:
        params["max_price"] = max_fare
    data = _search(params)
    if data.get("error"):
        return failure("unavailable", "Google Travel Explore did not return usable estimates.")
    sources = []
    destinations = data.get("destinations")
    for item in destinations if isinstance(destinations, list) else []:
        if not isinstance(item, dict):
            continue
        name = text(item.get("name"))
        airport = item.get("destination_airport")
        airport = text(airport.get("code")) if isinstance(airport, dict) else ""
        fare, stops = item.get("flight_price"), item.get("number_of_stops")
        try:
            start, end = date.fromisoformat(item.get("start_date")), date.fromisoformat(item.get("end_date"))
        except (TypeError, ValueError):
            continue
        if (not name or not re.fullmatch(r"[A-Z]{3}", airport) or start < today or end <= start
                or fixed_dates and (start, end) != fixed_dates or month and start.month != month
                or type(fare) not in (int, float) or not 0 < fare <= 100000
                or max_fare is not None and fare > max_fare or nonstop and (type(stops) is not int or stops != 0)):
            continue
        url = public_url(item.get("link"))
        evidence = (f"{name} ({airport}), {start} to {end}: estimated airfare {fare:g} {locale.currency} "
                    f"as displayed for the search of {adults} adult(s).")
        sources.append({
            "title": f"Explore: {name}, {start}–{end}", "url": url, "evidence": evidence,
            "origin": departure[0], "destination": name, "destination_airport": airport, "adults": adults,
            "start_date": str(start), "end_date": str(end), "currency": locale.currency,
            "estimated_airfare": fare, "nonstop": nonstop,
        })
        if len(sources) == 3:
            break
    return sourced_result("Google Travel Explore", f"Flexible flights from {departure[0]}", sources,
                          note="Airfare estimates only. Confirm flights and hotels for the suggested dates.")


@tool(
    name="search_hotels",
    description="Google Hotels offers. Confirm location, ISO check-in/out dates and guest counts first.",
    available=_available,
    thinking_outcome=True,
)
def search_hotels(
    location: str, check_in: str, check_out: str, adults: int = 1, children: int = 0
) -> str:
    """Return bounded, normalized accommodation options without booking actions."""
    if not isinstance(location, str) or not location.strip():
        return ThinkingResult(localized_response("travel_hotel_location_required"), status="needs_input", scope="A hotel-search location is required.")
    try:
        check_in, check_out = _date(check_in, "check_in"), _date(check_out, "check_out")
        adults, children = _positive(adults, "adults"), _positive(children, "children")
    except ValueError as exc:
        return ThinkingResult(str(exc), status="needs_input", scope="The requested hotel dates or guest counts are invalid.")
    if check_out <= check_in:
        return ThinkingResult(localized_response("travel_hotel_dates_invalid"), status="needs_input", scope="The requested hotel dates are invalid.")
    if adults < 1:
        return ThinkingResult(localized_response("travel_adult_required"), status="needs_input", scope="At least one adult is required.")
    result = _search(
        {
            "engine": "google_hotels",
            "q": location.strip(),
            "check_in_date": check_in,
            "check_out_date": check_out,
            "adults": adults,
            "children": children,
            "currency": household_locale().currency,
            "hl": "en",
        }
    )
    if result.get("error"):
        return ThinkingResult(str(result["error"]), status="unavailable", scope="The hotel provider did not return offers.")
    properties = (result.get("properties") or [])[:MAX_OFFERS]
    if not properties:
        return ThinkingResult(localized_response("travel_hotels_empty"), status="rejected", scope="No retrieved hotel offer matched the requested location and dates.", next_actions=("search_hotels",))
    lines = []
    offers = []
    sources = []
    for index, item in enumerate(properties, 1):
        if not isinstance(item, dict):
            continue
        rate = item.get("total_rate")
        total = (text(rate.get("lowest")) if isinstance(rate, dict) else "") or "price unavailable"
        rating = item.get("overall_rating", "rating unavailable")
        address = item.get("address") or "address unavailable"
        name = text(item.get("name"))
        if not name:
            continue
        line = localized_response(
            "travel_hotel_summary", index=index,
            name=name,
            total=localized_response("travel_price_unavailable") if total == "price unavailable" else total,
            rating=localized_response("travel_no_rating") if rating == "rating unavailable" else rating,
            address=localized_response("travel_no_address") if address == "address unavailable" else address,
            cancellation=localized_response("travel_free_cancellation" if item.get("free_cancellation") else "travel_cancellation_unknown"),
        )
        lines.append(line)
        offers.append({"name": name, "total": total, "rating": rating, "address": str(address), "free_cancellation": bool(item.get("free_cancellation"))})
        url = public_url(item.get("link")) or "https://www.google.com/travel/hotels?" + urlencode({
            "q": f"{name}, {location.strip()}", "checkin": check_in, "checkout": check_out,
        })
        sources.append({"title": name, "url": url, "host": "Google Hotels", "evidence": (
            f"{check_in} to {check_out}, {adults} adults and {children} children. {line}"
        ), "retrieved_at": local_time.now().isoformat(timespec="seconds")})
    if not offers:
        return failure("rejected", "Google Hotels returned no identified properties.")
    return ThinkingResult(
        localized_response("travel_hotels_title") + "\n" + "\n".join(lines),
        evidence={"location": location.strip(), "check_in": check_in, "check_out": check_out,
                  "offers": offers, "sources": sources},
        scope=f"Up to {len(offers)} retrieved hotel offers in {location.strip()} for {check_in} to {check_out}.",
        next_actions=("search_hotels",),
        artifact={"type": "hotel_search", "location": location.strip(), "check_in": check_in,
                  "check_out": check_out, "offers": offers, "sources": sources[:3]},
    )
