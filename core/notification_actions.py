"""The single decision path for notification card actions.

The dashboard HTTP route and the spoken agent tools (tools/notifications.py)
both resolve, execute and record card actions through this module, so the
recorded decision is identical whichever path the user took — the plan's
"both paths end at the same endpoint" requirement, satisfied in-process:
one executor, one store write, one outcome message.

Fulloch never acts without permission: every action here comes from a card
the user saw and explicitly confirmed (tap, or a spoken proposal answered
with an instruction that satisfies ``core.action_requests``). The allow-list
lives in ``core.notifications.ALLOWED_ACTIONS`` and nothing outside it can
reach this module.
"""

import logging
import re
from datetime import datetime

from .satellite_context import current_satellite_id

logger = logging.getLogger("fulloch.notifications.actions")


def _clean_str(value, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())[:limit]


def save_automation_draft(card: dict, yaml_text: str) -> str:
    """Draft-and-guide fallback: save the YAML to the vault, never touch HA.

    HA's documented REST API cannot create automations. The UI-managed config
    endpoint works in practice but is undocumented, so in-app creation is
    opt-in (``proactive.create_automations``) and verified by read-back;
    only definite non-creation uses this path.
    """
    from tools import notes_root
    from tools.notes_storage import write_atomic

    base = notes_root.get_notes_root() / "fulloch-automations"
    base.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", card.get("title", "").lower()).strip("-")[:48] or "automation"
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    path = base / f"{stamp}-{slug}.yaml"
    write_atomic(path, yaml_text, prefix=".automation-")
    try:
        shown = str(path.relative_to(notes_root.get_notes_root()))
    except ValueError:
        shown = str(path)
    return (
        f"Saved the automation draft to {shown}. Nothing was created in Home "
        "Assistant yet: open Settings → Automations & Scenes → Create "
        "automation, switch on 'Edit in YAML', paste the draft, then save."
    )


def create_automations_enabled() -> bool:
    """Whether confirmed automation cards may create the automation in HA."""
    try:
        from tools._config import config

        raw = config.get("proactive")
        return isinstance(raw, dict) and raw.get("create_automations") is True
    except Exception:
        return False


def _investigation_card(card: dict) -> bool:
    from .proactive import INVESTIGATION_TOOLS

    return any(e["source"] in INVESTIGATION_TOOLS for e in card.get("evidence", []))


def execute_card_action(
    assistant, card: dict, action: dict, *, store=None, satellite_id: str | None = None
) -> str:
    """Run one allow-listed action and return the outcome message.

    Raises ValueError for bad payloads, RuntimeError when the assistant is
    busy — callers map those to 422/409 (HTTP) or a spoken error (tools).
    """
    kind = action["type"]
    if kind == "read_aloud":
        text = action.get("text") or f"{card['title']}. {card['body']}".strip(". ")
        if not text:
            raise ValueError("Nothing to read aloud on this card.")
        # Single-speaker targeting, like the chat's /replay: a tap names the
        # satellite the viewer connected; a spoken request falls back to the
        # satellite that asked. Only a caller with no context at all keeps
        # the legacy household-wide broadcast.
        assistant.speak_proactive(text, satellite_id=satellite_id or current_satellite_id.get())
        return "Read it aloud."
    if kind == "open_report":
        # The dashboard navigates; the server only records the decision.
        return "Opening the report."
    if kind == "run_deep_think":
        task = action.get("task") or card["title"]
        proactive = _investigation_card(card)
        if proactive:
            job = assistant.run_thinking_task(task, origin_source="proactive")
        else:
            job = assistant.run_thinking_task(task)
        job_id = job.get("id") if isinstance(job, dict) else None
        if proactive and store and job_id:
            store.record_research(card["id"], job_id, task)
        return f"Deep Think queued for: {task}" + (f" (job {job_id[:8]})" if job_id else "")
    if kind == "add_calendar_event":
        from tools.ha_calendar import create_calendar_event

        return create_calendar_event(
            action["summary"], action["date"],
            time=action.get("time"), end_time=action.get("end_time"),
        )
    if kind == "add_todo":
        from tools.ha_calendar import add_todo_item

        return add_todo_item(action["item"])
    if kind == "create_automation":
        yaml_text = action["automation_yaml"]
        if create_automations_enabled():
            from tools.ha_automation import create_automation_from_yaml

            created, message = create_automation_from_yaml(card, yaml_text)
            if created:
                return message
            if created is None:
                return f"Installation uncertain: {message}. Check Home Assistant before retrying."
            logger.info("Automation creation fell back to a vault draft: %s", message)
        return save_automation_draft(card, yaml_text)
    raise ValueError(f"Unknown action type: {kind}")


def resolve_action(
    card: dict, requested: str, *, task: str | None = None, text: str | None = None
) -> dict:
    """The allow-listed action `requested` on this card, with overrides applied.

    Raises ValueError when the request is not allow-listed, the card does not
    offer it, or (for reports) the card carries no report link.
    """
    from . import notifications as store_mod

    if requested not in store_mod.ALLOWED_ACTIONS:
        raise ValueError("action type is not allowed")
    action = next((a for a in card.get("actions", []) if a["type"] == requested), None)
    if action is None:
        raise ValueError("this card does not offer that action")
    action = dict(action)
    if requested == "open_report" and not card.get("report_url"):
        raise ValueError("this card has no report link")
    if requested == "run_deep_think" and task and not _investigation_card(card):
        cleaned = _clean_str(task, 300)
        if cleaned:
            action["task"] = cleaned
    if requested == "read_aloud" and text:
        cleaned = _clean_str(text, 800)
        if cleaned:
            action["text"] = cleaned
    return action


def run_card_action(
    store, assistant, card: dict, requested: str,
    *, task: str | None = None, text: str | None = None,
    satellite_id: str | None = None,
) -> dict:
    """Validate, execute and record one card action — the single decision path.

    The dashboard route and the spoken tools both call this, so a card
    records the same decision either way. Raises ValueError (bad payload),
    RuntimeError (expired/busy) or OSError (storage) for the caller to map.
    """
    if card.get("status") in {"dismissed", "expired"}:
        raise RuntimeError(f"this card is {card['status']}")
    action = resolve_action(card, requested, task=task, text=text)
    if action["type"] == "remember_fact":
        return {"result": store.approve_fact(card["id"], edited=text)}
    if action["type"] in ("save_playbook", "save_correction"):
        # Guidance saves go through the store's locked recheck, exactly like
        # a fact approval: the card is re-validated live, never from a copy.
        return {"result": store.approve_guidance(card["id"])}
    if action["type"] == "open_report":
        store.mark_seen(card["id"])
        return {"result": "Opening the report.", "report_url": card["report_url"]}
    if action["type"] == "dismiss":
        # Dismissing is a record change only — no world-changer, nothing to
        # execute. The dashboard has the same route; the voice path lands here.
        store.dismiss(card["id"])
        return {"result": "Dismissed."}
    from .notifications import WRITES, has_write

    if requested in WRITES:
        store.claim_write(card["id"], action)
        result = execute_card_action(
            assistant, card, action, store=store, satellite_id=satellite_id
        )
        outcome = getattr(result, "operation_outcome", None)
        if outcome and outcome.code in {"ha_timeout", "ha_unreachable", "ha_service_error"}:
            result = "Submission uncertain. Check Home Assistant before retrying."
        store.record_write_result(card["id"], str(result))
        return {"result": result}
    result = execute_card_action(assistant, card, action, store=store, satellite_id=satellite_id)
    if has_write(card) and requested not in WRITES:
        store.mark_seen(card["id"])
    else:
        store.mark_done(card["id"])
    return {"result": result}
