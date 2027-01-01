"""Saved, read-only investigations. Only successful observations advance the baseline."""

import json
import logging
import math
import re
import time
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from core import insight_data, notifications
from core.satellite_context import current_user_identity
from utils import local_time, prompts

logger = logging.getLogger(__name__)
COLLECTION = "following"


class Watch(BaseModel):
    question: str = Field(min_length=3, max_length=250)
    hours: int = Field(default=24, ge=1, le=720)
    expires: date | None = None
    sensor: str = Field(default="", pattern=r"^(sensor\.[a-z0-9_]{1,100})?$")
    room: str = Field(default="", pattern=r"^[a-z0-9_]{0,80}$")
    above: float | None = Field(default=None, allow_inf_nan=False)
    below: float | None = Field(default=None, allow_inf_nan=False)
    notify: bool = True
    external: bool = Field(default=False, strict=True)
    currency: Literal["", "£", "$", "€"] = ""


def _validate_source(watch):
    if watch.external and (watch.sensor or watch.room):
        raise ValueError("An external query cannot include a local sensor or room.")
    if watch.currency and (not watch.external or (watch.above is None and watch.below is None)):
        raise ValueError("Select external search and one price threshold.")
    if watch.room and not watch.sensor:
        raise ValueError("Room checks require an exact sensor.")
    if watch.above is not None or watch.below is not None:
        if not (watch.sensor or watch.currency) or (watch.above is not None and watch.below is not None):
            raise ValueError("Choose a sensor or currency and a single numeric threshold.")


def save(watch, identifier=""):
    from .proactive import web_allowed

    if watch.external and not web_allowed():
        raise ValueError("Enable proactive web access before authorising this query.")
    _validate_source(watch)
    if len(watch.question.strip()) < 3 or (watch.expires and watch.expires < local_time.today()):
        raise ValueError("Enter a question and a current or future end date.")
    with insight_data.lock:
        paused = bool(identifier and any(
            row["id"] == identifier and row.get("paused", True) for row in insight_data.records(COLLECTION)
        ))
        return insight_data.put(COLLECTION, {
            **watch.model_dump(mode="json"), "paused": paused, "due": 0, "history": [],
        }, identifier, limit=20)


def expired(row):
    return bool(row["expires"] and row["expires"] < local_time.today().isoformat())


def change(identifier, operation):
    with insight_data.lock:
        row = next((r for r in insight_data.records(COLLECTION) if r["id"] == identifier), None)
        if not row or operation not in {"pause", "resume", "check", "delete"}:
            raise ValueError("Unknown investigation or operation.")
        if operation == "delete":
            return insight_data.put(COLLECTION, None, identifier)
        row["paused"] = operation == "pause"
        if not row["paused"]:
            row["due"] = 0
        return insight_data.put(COLLECTION, row, identifier)


def watches():
    """Skip broken records without erasing them when other checks are updated."""
    for row in insight_data.records(COLLECTION):
        try:
            watch = Watch.model_validate(row)
            _validate_source(watch)
            # Older local checks predate optional rooms and external monitoring.
            saved = {"room": "", "external": False, "currency": "", **row}
            if (watch.model_dump(mode="json") != {k: saved[k] for k in Watch.model_fields}
                    or type(row["paused"]) is not bool or not isinstance(row["history"], list)
                    or type(row["due"]) not in (float, int) or not math.isfinite(row["due"])):
                raise ValueError("Invalid investigation state")
        except (KeyError, ValueError, OverflowError):
            logger.warning("Skipping invalid saved investigation")
            continue
        yield row


def active_watches():
    from .proactive import web_allowed

    return (w for w in watches() if not w["paused"] and not expired(w)
            and (not w.get("external") or web_allowed()))


def due():
    return min((w for w in active_watches() if w["due"] <= time.time()),
               key=lambda w: w["due"], default=None)


def command(prompt, *, voice=False):
    """Explicit local-only commands; no model can opt into external lookups."""
    from server.household import household_enabled

    if household_enabled() and not current_user_identity.get():
        return None
    text = prompt.strip().rstrip(".?!")
    if household_enabled() and voice and re.fullmatch(
        r"list saved investigations|(?:pause|resume|delete) investigation .+|follow .+ every \d{1,3} (?:hours?|days?)",
        text, re.I,
    ):
        return "Manage personal investigations on your unlocked dashboard."
    match = re.fullmatch(r"follow (.+) every (\d{1,3}) (hours?|days?)", text, re.I)
    if match:
        hours = int(match[2]) * (24 if match[3].lower().startswith("day") else 1)
        try:
            save(Watch(question=match[1], hours=hours))
        except ValueError:
            return "Check the question, interval and investigation limit in Insights."
        return "Saved in Insights. Checks run when proactive mode is enabled and idle."
    if text.casefold() == "list saved investigations":
        return "; ".join(w["question"] for w in watches()) or "No saved investigations."
    match = re.fullmatch(r"(pause|resume|delete) investigation (.+)", text, re.I)
    if match:
        rows = [w for w in watches() if w["question"].casefold() == match[2].casefold()]
        if len(rows) != 1:
            return "Please select the investigation in Insights."
        change(rows[0]["id"], match[1].lower())
        return "Updated your saved investigations."

    # Self-learning review R6: what the loop learned stays inspectable and
    # forgettable by voice, no dashboard required.
    match = re.fullmatch(r"(?:forget|delete|remove) (?:the |my )?playbook(?:s)? about (.+)", text, re.I)
    if match:
        from . import personal_guidance

        trigger = personal_guidance.forget_playbook(match[1])
        if not trigger:
            return "I don't have a playbook about that."
        return f'Forgot the playbook about "{trigger}".'
    if re.fullmatch(r"list (?:your |the )?playbooks|what playbooks do you know", text, re.I):
        from . import personal_guidance

        names = personal_guidance.playbook_list()
        return "; ".join(names) or "I haven't learned any playbooks yet."
    # Memory (facts) stays listable and forgettable by voice too.
    match = re.fullmatch(r"(?:forget|delete|remove) (?:the |my )?facts? about (.+)", text, re.I)
    if match:
        from tools import notes

        from . import fact_suggestions

        query = match[1].strip()
        doomed = [f for f in notes.list_facts()
                  if notes.fact_is_current(f["text"]) and fact_suggestions.related(query, f["text"])]
        if not doomed:
            return "I don't have any facts about that."
        for fact in reversed(doomed):  # by index, highest first: earlier indices don't shift
            notes.delete_fact(fact["index"])
        count = len(doomed)
        return f"Forgot {count} fact{'s' if count > 1 else ''} about {query}."
    if re.fullmatch(r"list (?:your |the )?facts?(?: you know)?|what facts do you know", text, re.I):
        from tools import notes

        rows = [f for f in notes.list_facts() if notes.fact_is_current(f["text"])]
        return "; ".join(f["text"] for f in rows) or "I haven't learned any facts yet."
    return None


def observe(engine, row):
    """Return (stable value, display text, source, alert condition) or None."""
    if row.get("external"):
        from .external_watch import observe as external_observation

        return external_observation(row)
    if row["sensor"]:
        from tools import ha_client

        sensor = row["sensor"]
        if sensor in ha_client.get_denylist():
            return None
        if row.get("room") and sensor not in ha_client._area_entities(row["room"], "sensor"):
            return None
        state = ha_client._get_state(sensor) or {}
        value = str(state.get("state", ""))[:180]
        if state.get("state") is None or value in {"", "unknown", "unavailable"}:
            return None
        if row["above"] is not None or row["below"] is not None:
            number = float(value)
            if not math.isfinite(number):
                return None
            met = number > row["above"] if row["above"] is not None else number < row["below"]
            return str(met), value, sensor, met
        return value, value, sensor, True

    from tools.capabilities import tool_registry

    from .proactive import RUN_BUDGET_S, _extract_json, remote_model_allowed, scoped_tools

    client = engine._serving_client(engine._assistant)
    if not client or (engine._serving_model_is_remote(client) and not remote_model_allowed()):
        return None
    tools = scoped_tools() & tool_registry.registered_names()
    system = prompts.get_proactive_system_prompt(
        seed=row["question"], lookback="since the previous check",
        directions="Answer only the saved question. Prior observation: " + json.dumps(row.get("last")),
        tools=tool_registry.describe_tools(set(tools)), max_calls=10, today=local_time.today().isoformat())
    evidence = []
    deadline = time.monotonic() + RUN_BUDGET_S
    history, _, _ = engine._tool_loop(client, system, tools, deadline, evidence)
    if not evidence or engine._cancelled() or time.monotonic() >= deadline:
        return None
    result = _extract_json(client.generate(
        system_prompt=system + prompts.FOLLOWING_EXCERPT_INSTRUCTION,
        user_prompt=prompts.FOLLOWING_EXCERPT_USER_PROMPT, history=history,
        response_schema={"type": "object", "properties": {"quote": {"type": "string"}}, "required": ["quote"]},
        max_new_tokens=180, temperature=0, cancel_check=engine._cancelled, output_policy="research",
        generation_timeout=90))
    quote = (result or {}).get("quote")
    if isinstance(quote, str) and 12 <= len(quote.strip()) <= 300:
        for name, _, observation in evidence:
            if quote in observation:
                return re.sub(r"\s+", " ", quote.strip().casefold()), quote, name, True
    return None


def run_due(engine):
    """Select the oldest due check across enabled scopes and bind its owner."""
    from server.household import household_enabled, identity_for_user

    owners = [None]
    if household_enabled():
        from server.profile_store import list_enabled_profiles

        owners.extend(identity for p in list_enabled_profiles() if (identity := identity_for_user(p.user_id)))
    candidates = []
    for owner in owners:
        token = current_user_identity.set(owner)
        try:
            if row := due():
                candidates.append((owner, row))
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("Skipping unreadable investigation collection")
        finally:
            current_user_identity.reset(token)
    if candidates and engine.claim_saved_run():
        owner, row = min(candidates, key=lambda pair: pair[1]["due"])
        token = current_user_identity.set(owner)
        try:
            run(engine, row)
        finally:
            current_user_identity.reset(token)


def run(engine, row):
    from server.household import household_enabled, identity_for_user

    from .proactive import web_allowed

    identity = current_user_identity.get()

    def still_authorised():
        if row.get("external") and not web_allowed():
            return False
        if identity and (not household_enabled() or identity_for_user(identity.user_id) != identity):
            return False
        return not row["paused"] and not expired(row) and row in insight_data.records(COLLECTION)

    # A check may have been revoked between selection and dispatch. This
    # matters especially for web queries, which cannot be recalled.
    if engine._cancelled() or not still_authorised():
        return
    try:
        result = observe(engine, row)
    except Exception as exc:
        logger.warning("Saved investigation failed: %s", type(exc).__name__)
        result = None
    if engine._cancelled():
        return
    with insight_data.lock:
        if not still_authorised():
            return  # edited, paused or removed in flight
        now = time.time()
        status = "No reliable observation"
        if result:
            value, text, source, alert = result
            changed = row.get("baseline") != value
            status = "Changed" if "baseline" in row and changed else "First observation" if changed else "Unchanged"
            threshold = row["above"] is not None or row["below"] is not None
            if row["notify"] and alert and changed and ("baseline" in row or threshold):
                previous = row.get("last", "No previous reading")
                notifications.get_store().create_card(
                    kind="insight", title=row["question"], body=f"{text}\nPrevious: {previous}",
                    evidence=[{"source": source, "detail": text}],
                    actions=([{"type": "dismiss"}] if row.get("external")
                             else [{"type": "read_aloud"}, {"type": "dismiss"}]))
            row.update(baseline=value, last=text)
        row["history"] = [{"at": now, "status": status, "value": result[1] if result else ""}, *row["history"]][:12]
        row["due"] = now + row["hours"] * 3600
        insight_data.put(COLLECTION, row, row["id"])
