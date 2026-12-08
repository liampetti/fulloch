"""Capability-based Home Assistant measurements and historical summaries."""

import datetime as dt
import math
import re

import utils.local_time as local_time

from . import ha_client as client
from .ha_state import _fetch_history_states, _history_intervals, _parse_history_start
from .tool_registry import ArtifactText

_OUTSIDE = {"outside", "outdoor", "outdoors", "exterior"}
_OUTDOOR_AREA_WORDS = _OUTSIDE | {"yard", "backyard", "garden", "patio", "balcony", "porch"}
_MEASUREMENT_WORD = re.compile(r"\b(temperature)s?\b|\b(humidity)\b", re.I)


def mentioned_measurements(question: str) -> list[tuple[str, str]]:
    """Find registered areas/floors named in a temperature or humidity clause."""
    if not client.HA_TOKEN or not _MEASUREMENT_WORD.search(question):
        return []
    client._ensure_loaded()
    scopes = {
        name.casefold(): name
        for name in (*client._AREA_MAP.values(), *client._FLOOR_MAP.values())
        if name.strip()
    }
    if not scopes:
        return []
    names = "|".join(map(re.escape, sorted(scopes, key=len, reverse=True)))
    scope_pattern = re.compile(rf"(?<!\w)(?:{names})(?!\w)", re.I)
    requests = []
    for clause in re.split(r"[.!?;\n]", question):
        measurements = {match.group().casefold().rstrip("s") for match in _MEASUREMENT_WORD.finditer(clause)}
        if len(measurements) == 1:
            measurement = measurements.pop()
            requests.extend((scopes[match.group().casefold()], measurement) for match in scope_pattern.finditer(clause))
    return list(dict.fromkeys(requests))


def _scope_entities(scope: str) -> tuple[list[str], str]:
    if scope.lower().strip() in {"home", "house", "whole home", "whole house"}:
        return list(client._ENTITY_METADATA), ""
    if scope.lower().strip() in _OUTSIDE:
        ids = []
        for area_id, name in client._AREA_MAP.items():
            words = set(re.findall(r"[^\W_]+", f"{area_id} {name}".lower()))
            if words & _OUTDOOR_AREA_WORDS:
                ids.extend(client._area_entities(area_id))
        # Named outdoor entities are also useful when HA has no area assigned.
        for eid, meta in client._ENTITY_METADATA.items():
            words = set(re.findall(r"[^\W_]+", f"{eid} {meta.get('friendly_name', '')}".replace("_", " ").lower()))
            if words & _OUTDOOR_AREA_WORDS:
                ids.append(eid)
        return list(dict.fromkeys(ids)), ""
    area = client._resolve_area(scope)
    floor = client._resolve_floor(scope) if area is None else None
    if area is None and floor is None:
        return [], f"I couldn't find the area or floor {scope!r} in Home Assistant."
    return (client._area_entities(area) if area else client._floor_entities(floor)), ""


def _candidates(scope: str, measurement: str) -> tuple[list[str], str]:
    """Select all matching, voice-enabled sensors within an area or floor."""
    ids, error = _scope_entities(scope)
    if error:
        return [], error
    classified = client._ENTITY_CAPABILITIES.get(f"sensor:{measurement}", set())
    return [
        eid for eid in ids
        if eid not in client._DENIED_ENTITIES
        and eid in classified
    ], ""


def _ranked_best(ids: list[str], scope: str, measurement: str) -> list[str]:
    """Prefer labelled sources, then exact location-and-measurement names.

    Equal candidates remain visible rather than relying on HA registration order.
    """
    if not ids:
        return []
    scope_words = re.findall(r"[^\W_]+", scope.lower())
    if scope.lower().strip() in _OUTSIDE:
        scope_words = ["outside"]
    aliases = {"temperature": {"temperature", "temp"}, "humidity": {"humidity"}}

    def score(eid):
        name = client._ENTITY_METADATA.get(eid, {}).get("friendly_name") or client._friendly_for(eid)
        words = re.findall(r"[^\W_]+", str(name).replace("_", " ").lower())
        if scope.lower().strip() in _OUTSIDE:
            words = ["outside" if word in _OUTSIDE else word for word in words]
        exact = any(words == scope_words + [term] or words == [term] + scope_words
                    for term in aliases.get(measurement, {measurement}))
        return (eid in client._PREFERRED_ENTITIES, exact)

    highest = max(map(score, ids))
    return [eid for eid in ids if score(eid) == highest]


@client.tool(
    name="get_area_capability_states",
    description=(
        "Get live states for all sensors of a type in an area or floor. "
        "Use a Home Assistant sensor device class such as motion, illuminance, "
        "battery, power, energy, door, or connectivity. Use scope 'home' for the whole house. For temperature and humidity "
        "use get_area_measurements instead. Reports individual entity names and states."
    ),
)
def get_area_capability_states(scope: str, capability: str) -> str:
    """Read classified numeric and binary sensor states in an area or floor."""
    capability = capability.lower().strip()
    if not capability.replace("_", "").isalnum():
        return "Please specify a sensor type."
    ids, error = _scope_entities(scope)
    if error:
        return error
    matching = (
        client._ENTITY_CAPABILITIES.get(f"sensor:{capability}", set())
        | client._ENTITY_CAPABILITIES.get(f"binary_sensor:{capability}", set())
    )
    readings = []
    for eid in ids:
        if eid not in matching or eid in client._DENIED_ENTITIES:
            continue
        state = client._get_state(eid)
        if not state or state.get("state") in (None, "", "unknown", "unavailable"):
            continue
        attrs = state.get("attributes") or {}
        unit = attrs.get("unit_of_measurement") or ""
        readings.append(f"{attrs.get('friendly_name') or client._friendly_for(eid)}: {state['state']} {unit}".strip())
    if not readings:
        return f"No available {capability} sensors found in {scope}."
    return f"{capability.capitalize()} readings in {scope}: " + "; ".join(readings) + "."


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _unit(attrs: dict, measurement: str) -> str | None:
    unit = str(attrs.get("unit_of_measurement") or "").strip()
    if measurement == "temperature" and unit in {"°C", "°F"}:
        return unit
    if measurement == "humidity" and unit == "%":
        return unit
    return None


@client.tool(
    name="get_area_measurements",
    description=(
        "Get current temperature or humidity readings from sensors in a Home Assistant "
        "area or floor. Use for 'upstairs temperature' or 'office humidity'; pass the "
        "area/floor or 'outside', not a guessed climate entity. Prefer labelled or "
        "closest named sensors; report equally plausible sources rather than guessing."
    ),
)
def get_area_measurements(scope: str, measurement: str = "temperature") -> str:
    """Read all matching temperature or humidity sensors in a room or floor."""
    measurement = measurement.lower().strip()
    if measurement not in {"temperature", "humidity"}:
        return "Supported measurements are temperature and humidity."
    ids, error = _candidates(scope, measurement)
    if error:
        return error
    readings = []
    for eid in ids:
        state = client._get_state(eid)
        if not state:
            continue
        attrs = state.get("attributes") or {}
        value = _number(state.get("state"))
        unit = _unit(attrs, measurement)
        if value is not None and unit:
            readings.append((eid, f"{attrs.get('friendly_name') or client._friendly_for(eid)}: {value:g} {unit}"))
    best = set(_ranked_best([eid for eid, _ in readings], scope, measurement))
    readings = [(eid, text) for eid, text in readings if eid in best]
    if not readings:
        if measurement == "temperature":
            scope_ids, _ = _scope_entities(scope)
            climate_ids = [eid for eid in scope_ids if eid.startswith("climate.")]
            for eid in climate_ids:
                if eid in client._DENIED_ENTITIES:
                    continue
                state = client._get_state(eid) or {}
                if state.get("state") in {"unknown", "unavailable"}:
                    continue
                attrs = state.get("attributes") or {}
                value = _number(attrs.get("current_temperature"))
                unit = attrs.get("temperature_unit")
                if value is not None:
                    suffix = f" {unit}" if unit in {"°C", "°F"} else " (unit not reported)"
                    readings.append((eid, f"{attrs.get('friendly_name') or client._friendly_for(eid)}: {value:g}{suffix} (climate current reading)"))
        if not readings:
            return f"No available {measurement} sensor readings found in {scope}."
    return f"{measurement.capitalize()} readings in {scope}: " + "; ".join(text for _, text in readings) + "."


def _history_summary(records: list, start: dt.datetime, end: dt.datetime) -> tuple | None:
    """Time-weight a state series; unknown intervals do not count as coverage."""
    total = weighted = 0.0
    values = []
    for record, seconds in _history_intervals(records, start, end):
        if (value := _number(record.get("state"))) is not None:
            total += seconds
            weighted += value * seconds
            values.append(value)
    if not total:
        return None
    window_seconds = (end.astimezone(dt.timezone.utc) - start.astimezone(dt.timezone.utc)).total_seconds()
    return weighted / total, min(values), max(values), min(1.0, total / window_seconds)


@client.tool(
    name="get_area_measurement_history",
    description=(
        "Calculate historical temperature or humidity per sensor in an HA area or floor. "
        "Use for average, minimum or maximum questions such as 'average upstairs "
        "temperature last week' or 'how cold downstairs last night'. period is "
        "'last_week' for the previous seven days or 'last_night' for yesterday "
        "18:00 to today 06:00, in the configured local timezone. Explicit ISO date or datetime "
        "start and end bounds override period. Reports estimated "
        "known-state coverage assuming readings remain valid until the next change."
    ),
)
def get_area_measurement_history(
    scope: str, measurement: str = "temperature", period: str = "last_week", *,
    start: str | None = None, end: str | None = None,
    report_details: bool = False,
) -> str:
    """Calculate per-sensor time-weighted averages and ranges from HA history."""
    measurement = measurement.lower().strip()
    if measurement not in {"temperature", "humidity"}:
        return "Supported measurements are temperature and humidity."
    now = local_time.now()
    explicit_window = start is not None or end is not None
    if explicit_window:
        if not start or not end:
            return "Provide both a start and an end for an explicit measurement history window."
        try:
            start_dt, _, _ = _parse_history_start(start)
            end_dt, end_of_day, date_only = _parse_history_start(end)
        except (TypeError, ValueError):
            return "Use ISO dates or datetimes for the measurement history window."
        end_dt = min(end_of_day if date_only else end_dt, now)
    elif period == "last_week":
        start_dt, end_dt = now - dt.timedelta(days=7), now
    elif period == "last_night":
        today = now.date()
        start_dt = dt.datetime.combine(today - dt.timedelta(days=1), dt.time(18), local_time.get_tz())
        end_dt = min(dt.datetime.combine(today, dt.time(6), local_time.get_tz()), now)
    else:
        return "Supported periods are last_week and last_night. Ask for a supported period."
    if start_dt >= end_dt:
        return "The measurement history window must end after it starts."
    ids, error = _candidates(scope, measurement)
    if error:
        return error
    ids = _ranked_best(ids, scope, measurement)
    readings = []
    missing = []
    for eid in ids:
        meta = client._ENTITY_METADATA.get(eid, {})
        name = meta.get("friendly_name") or client._friendly_for(eid)
        unit = _unit(meta, measurement)
        if not unit:
            missing.append(name)
            continue
        try:
            records = _fetch_history_states(eid, start_dt, end_dt)
        except Exception:
            missing.append(name)
            continue
        summary = _history_summary(records, start_dt, end_dt)
        if not summary:
            missing.append(name)
            continue
        avg, low, high, coverage = summary
        text = f"{name}: time-weighted average {avg:.1f} {unit}, minimum {low:g} {unit}, maximum {high:g} {unit}"
        if report_details:
            text += f", observed range {high - low:.2f} {unit}"
        readings.append(f"{text}, estimated known-state coverage {coverage:.0%}")
    window = f"{start_dt.isoformat(timespec='minutes')} to {end_dt.isoformat(timespec='minutes')}"
    if not readings:
        period_label = window if explicit_window else period.replace("_", " ")
        return f"No usable recorded {measurement} history found in {scope} for {period_label}."
    outdoor = report_details and set(re.findall(r"[^\W_]+", scope.casefold())) & _OUTDOOR_AREA_WORDS
    area_label = f"{scope} (outdoor)" if outdoor else scope
    result = f"{measurement.capitalize()} history in {area_label}, {window}: " + "; ".join(readings) + "."
    if missing:
        result += " No usable history for: " + ", ".join(missing) + "."
    return ArtifactText(result, {"type": "area_measurement_history"}) if report_details else result
