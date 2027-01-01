"""Short-lived successful turns → reviewed Home Assistant scripts and scenes."""

import re
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from . import insight_data
from .satellite_context import current_conversation_id, current_satellite_id

_recent = {}


class Draft(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    phrase: str = Field(pattern=r"^[\w][\w -]{1,59}$")
    kind: Literal["script", "scene"] = "script"


def _key():
    return insight_data.directory(), current_satellite_id.get(), current_conversation_id.get()


def capture(steps):
    """Never learn a partial or failed sequence, relative adjustments or toggles."""
    from server.household import household_enabled

    if household_enabled():
        return
    key = _key()
    _recent.pop(key, None)
    sequence = []
    for outcome in steps:
        if not outcome or not outcome.success or outcome.code != "service_called":
            return
        args = outcome.values
        domain, operation = args.get("domain"), args.get("service")
        if domain not in ("light", "fan", "switch") or operation not in ("turn_on", "turn_off"):
            return
        data = args.get("data") or {}
        targets = args.get("entity_id")
        for entity in targets if isinstance(targets, list) else [targets]:
            if not isinstance(entity, str) or not re.fullmatch(domain + r"\.[a-z0-9_]+", entity):
                return
            try:
                _check_data(entity, operation.split("_")[-1], data)
            except ValueError:
                return
            sequence.append({"service": f"{domain}.{operation}", "target": {"entity_id": entity},
                             **({"data": data} if data else {})})
    if 1 <= len(sequence) <= 12:
        if len(_recent) >= 64:
            _recent.pop(next(iter(_recent)))
        _recent[key] = time.monotonic(), sequence


def prepare(draft):
    stamp, sequence = _recent.pop(_key(), (0, []))
    if not sequence or time.monotonic() - stamp > 300:
        raise ValueError("First complete a supported device request in this conversation.")
    name = draft.phrase.strip()
    if draft.kind == "scene":
        entities = {}
        for step in sequence:
            entity = step["target"]["entity_id"]
            if entity in entities:
                raise ValueError("Use a script for repeated targets.")
            entities[entity] = {"state": step["service"].split("_")[-1], **step.get("data", {})}
        config = {"name": name, "entities": entities}
    else:
        config = {"alias": name, "sequence": sequence}
    return insight_data.put("routines", {"kind": draft.kind, "phrases": [name], "config": config,
                                         "state": "draft"})


def _checked(row):
    from tools.ha_automation import allowed_target

    if not re.fullmatch(r"[a-f0-9]{32}", row["id"]) or row["kind"] not in ("script", "scene"):
        raise ValueError("Invalid routine identifier.")
    config = row["config"]
    if row["kind"] == "scene":
        entities = config["entities"]
        if set(config) != {"name", "entities"} or not 1 <= len(entities) <= 12:
            raise ValueError("Invalid scene.")
        for target, state in entities.items():
            if not allowed_target(target) or state["state"] not in ("on", "off"):
                raise ValueError("Invalid or blocked scene target.")
            _check_data(target, state["state"], {k: v for k, v in state.items() if k != "state"})
    else:
        if set(config) != {"alias", "sequence"} or not 1 <= len(config["sequence"]) <= 12:
            raise ValueError("Invalid script.")
        for step in config["sequence"]:
            target = step["target"]["entity_id"]
            if (not allowed_target(target) or set(step["target"]) != {"entity_id"}
                    or set(step) - {"target", "service", "data"}
                    or step["service"] not in {target.split(".")[0] + ".turn_" + op for op in ("on", "off")}):
                raise ValueError("Invalid or blocked script step.")
            _check_data(target, step["service"].split("_")[-1], step.get("data", {}))


def _check_data(target, state, data):
    if data != {} and (not isinstance(data, dict) or not target.startswith("light.")
                       or state != "on" or set(data) != {"brightness"}
                       or type(data["brightness"]) is not int or not 0 <= data["brightness"] <= 255):
        raise ValueError("Invalid brightness setting.")


def _path(row):
    return f"/api/config/{row['kind']}/config/fulloch_{row['id']}"


def _verify(row):
    from tools import ha_client

    response = ha_client._get(_path(row))
    response.raise_for_status()
    result = response.json()
    key = "fulloch_" + row["id"]
    if result.get("id", key) != key or {k: v for k, v in result.items() if k != "id"} != row["config"]:
        raise ValueError("Configuration changed.")
    if row["kind"] == "script":
        return "script.fulloch_" + row["id"]
    states = ha_client._get("/api/states")
    states.raise_for_status()
    entity, = [s["entity_id"] for s in states.json() if s["entity_id"].startswith("scene.")
               and s.get("attributes", {}).get("id") == "fulloch_" + row["id"]]
    return entity


def manage(identifier, operation, phrase=""):
    from tools import ha_client

    from .notification_actions import create_automations_enabled

    with insight_data.lock:
        row = next((r for r in insight_data.records("routines") if r["id"] == identifier), None)
        if not row:
            raise ValueError("Routine not found.")
        if operation == "forget":
            return insight_data.put("routines", None, identifier)
        if operation == "alias" and row["state"] == "ready" and len(row["phrases"]) < 8:
            row["phrases"].append(Draft(phrase=phrase).phrase.strip())
            return insight_data.put("routines", row, identifier)
        install = operation == "install" and row["state"] == "draft"
        if not install and not (operation == "verify" and row["state"] == "uncertain"):
            raise ValueError("Routine is not pending.")
        if not create_automations_enabled() or not ha_client.HA_TOKEN:
            raise ValueError("Enable automation creation and configure Home Assistant first.")
        try:
            _checked(row)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid saved routine.") from exc
        row["state"] = "uncertain"
        insight_data.put("routines", row, identifier)
    try:
        if install:
            ha_client._post(_path(row), json=row["config"]).raise_for_status()
        row["entity"] = _verify(row)
    except Exception as exc:
        raise ValueError("Installation uncertain. Inspect HA, then verify without resubmitting.") from exc
    with insight_data.lock:
        current = next((r for r in insight_data.records("routines") if r["id"] == identifier), None)
        if not current or current["state"] != "uncertain":
            raise ValueError("Routine changed during verification. Check Home Assistant.")
        row["state"] = "ready"
        return insight_data.put("routines", row, identifier)


def command(prompt):
    from server.household import household_enabled
    from tools import ha_client

    text = prompt.strip().rstrip(".!?")
    match = re.fullmatch(r"remember that as (?:a (script|scene) called )?(.+)", text, re.I)
    run = re.fullmatch(r"run routine (.+)", text, re.I)
    if not (match or run) or household_enabled():
        return None
    if match:
        try:
            prepare(Draft(phrase=match[2], kind=(match[1] or "script").lower()))
        except ValueError:
            return "Use a short name after a successful light, fan or switch command within five minutes."
        return "Review the proposed routine in Insights before installing it."
    rows = [r for r in insight_data.records("routines") if r["state"] == "ready"
            and run[1].casefold() in {p.casefold() for p in r["phrases"]}]
    if len(rows) != 1:
        return "Choose a unique installed routine in Insights."
    row = rows[0]
    try:
        _checked(row)
        if _verify(row) != row["entity"]:
            raise ValueError("Target changed.")
    except Exception:
        return "I couldn't verify the routine. Check Home Assistant."
    if row not in insight_data.records("routines"):
        return "Routine changed during verification. Review it in Insights."
    if row["kind"] == "scene":
        return str(ha_client._call_service("scene", "turn_on", row["entity"]))
    # HA registers script.<config key> as a service. The similarly named
    # entity can be renamed and its old ID reassigned to a different script.
    if not ha_client.HA_TOKEN or row["entity"] in ha_client.get_denylist():
        return "This script is unavailable for voice control."
    try:
        ha_client._post(f"/api/services/script/fulloch_{row['id']}", json={}).raise_for_status()
    except Exception:
        return "Script execution uncertain. Check Home Assistant before retrying."
    return "OK"
