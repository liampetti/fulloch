"""Compile bounded suggestions into reviewable card actions. Never execute them."""

import re
from datetime import date

import yaml

from utils import local_time

PROPOSAL_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": ["automation", "calendar", "todo"]},
        **{key: {"type": "string"} for key in ("entity", "operation", "time", "date", "text")},
    },
    "required": ["type"],
}

INSTRUCTIONS = """
An optional card.proposal object describes ONE draft for the user to review.
For automation_suggestion use {"type":"automation","entity":"exact light, fan
or switch name from evidence","operation":"turn_off","time":"23:30"}.
Only daily turn_on or turn_off at HH:MM are supported. Never supply YAML.
For event use {"type":"calendar","text":"title","date":"YYYY-MM-DD","time":"HH:MM"}
(time optional), or propose a task on event/insight with {"type":"todo","text":"task"}.
Omit proposal when unsure. Never include these changes in card.actions.
"""


def clock(value):
    return isinstance(value, str) and bool(re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value))


def prepare(spec, evidence):
    """Require exact unambiguous HA targets; an unusable draft leaves an insight."""
    draft = spec.get("proposal")
    if not isinstance(draft, dict) or any(
        key not in PROPOSAL_SCHEMA["properties"] or not isinstance(value, str)
        or len(value) > 200 for key, value in draft.items()
    ):
        return None
    kind = draft.get("type")
    text = draft.get("text", "").strip()
    when = draft.get("time")
    if kind == "todo" and text and spec["kind"] in {"insight", "event"}:
        return {"type": "add_todo", "item": text}
    if kind == "calendar" and spec["kind"] == "event" and 0 < len(text) <= 120:
        try:
            day = date.fromisoformat(draft.get("date", ""))
        except ValueError:
            return None
        if day >= local_time.today() and (when is None or clock(when)):
            return {"type": "add_calendar_event", "summary": text, "date": day.isoformat(), "time": when}
    if kind != "automation" or spec["kind"] != "automation_suggestion":
        return None
    from tools import ha_client

    operation = draft.get("operation")
    name = draft.get("entity", "").strip().casefold()
    if not name or operation not in ("turn_on", "turn_off") or not clock(when):
        return None
    if not any(e["source"] in {"get_entity_history", "get_home_overview", "get_energy_overview"}
               and re.search(r"(?<![\w.])" + re.escape(name) + r"(?!\w)", e["detail"].casefold())
               for e in evidence):
        return None
    entities = ha_client.list_entities()
    matches = [row for row in entities
               if name in {row["entity_id"], row["name"].casefold()}]
    if len(matches) != 1 or matches[0]["denied"]:
        return None
    entity = matches[0]["entity_id"]
    if name != entity and any(
        name != other and name in other and other in e["detail"].casefold()
        for other in (row["name"].casefold() for row in entities)
        for e in evidence
    ):
        return None
    if not re.fullmatch(r"(light|fan|switch)\.[a-z0-9_]+", entity):
        return None
    config = {
        "alias": f"Fulloch {entity} {operation} {when}",
        "trigger": [{"platform": "time", "at": when + ":00"}],
        "action": [{"service": f"{entity.split('.')[0]}.{operation}", "target": {"entity_id": entity}}],
    }
    return {"type": "create_automation", "automation_yaml": yaml.safe_dump(config, sort_keys=False)}
