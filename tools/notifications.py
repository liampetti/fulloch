"""Spoken-path access to the notification inbox (Phase 4 voice check-ins).

A proactive voice check-in proposes ("want me to read them, or would you
rather look in the app?") with the microphone open; the answer routes
through the normal agent path and these tools. World-changing actions go
through ``core.notification_actions.run_card_action`` — the same executor
the dashboard's card buttons use — so the recorded decision is identical
whichever path the user took.

Reading a card is the one delivery difference: the dashboard speaks via
``speak_proactive`` (outside any turn), while the spoken path returns the
card content to the agent, whose own turn reply reads it aloud. The store
decision (seen for fact suggestions, done otherwise) is recorded the same way.
"""

import threading
import time

from core.satellite_context import (
    current_conversation_id,
    current_satellite_id,
    get_current_assistant,
)

from .tool_registry import tool

_MAX_LIST = 20
_BODY_SNIPPET = 240
_reviews = {}
_review_lock = threading.Lock()


def _reviewed(store, card_id, *, record=False):
    """Bind 'that fact' to a recent read on this conversation and satellite."""
    key = (store, current_conversation_id.get(), current_satellite_id.get())
    with _review_lock:
        now = time.monotonic()
        for old, (_, deadline) in list(_reviews.items()):
            if deadline <= now:
                del _reviews[old]
        if record:
            _reviews[key] = (card_id, now + 300)
        return key in _reviews and _reviews[key][0] == card_id


def _store():
    from core import notifications

    return notifications.get_store()


def _card_line(card: dict) -> str:
    body = " ".join((card.get("body") or "").split()) if _can_read(card) else "Review in Insights."
    if len(body) > _BODY_SNIPPET:
        body = body[:_BODY_SNIPPET].rstrip() + "…"
    actions = ", ".join(str(a.get("type", "")) for a in card.get("actions", []))
    report = " | report link available" if card.get("report_url") else ""
    snippet = f" — {body}" if body else ""
    return f"- id={card['id']} [{card['kind']}] {card['title']}{snippet} | actions: {actions}{report}"


def _can_read(card):
    from core.notifications import has_write

    return has_write(card) or any(a["type"] == "read_aloud" for a in card["actions"])


def _lookup(notification_id: str):
    """(card, error_message) — error_message is None when the card is usable."""
    from core.satellite_context import current_user_identity

    if current_user_identity.get():
        return None, "Review personal Insights on your unlocked dashboard."
    store = _store()
    card = store.get(notification_id)
    if card is None:
        return None, (
            f"No notification card with id {notification_id}. "
            "Use list_notifications to see the current ids."
        )
    if card["status"] in {"dismissed", "expired"}:
        return None, f"That notification is {card['status']} and can no longer be used."
    return card, None


@tool(
    name="list_notifications",
    description=(
        "List the user's notification cards (insights, reports, automation "
        "suggestions) newest first, with their ids and the actions each one "
        "offers. Use when the user asks what Fulloch found out, or wants to "
        "hear about or act on their notifications."
    ),
)
def list_notifications(limit: int = 8) -> str:
    from core.satellite_context import current_user_identity

    if current_user_identity.get():
        return "Review personal Insights on your unlocked dashboard."
    store = _store()
    cards, unread = store.list_cards()
    if not cards:
        return "There are no notification cards yet."
    try:
        count = max(1, min(int(limit), _MAX_LIST))
    except (TypeError, ValueError):
        count = 8
    header = (
        f"{len(cards)} notification cards, {unread} unread:"
        if unread else f"{len(cards)} notification cards (all read):"
    )
    return header + "\n" + "\n".join(_card_line(c) for c in cards[:count])


@tool(
    name="read_notification",
    description=(
        "Get the full content of one notification card so you can read it to "
        "the user. Call list_notifications first to find the card id. Only "
        "use it when the user asked to hear a notification."
    ),
)
def read_notification(notification_id: str) -> str:
    assistant = get_current_assistant()
    if assistant is None:
        return "Fulloch's assistant is not running right now."
    card, error = _lookup(notification_id)
    if error:
        return error
    store = _store()
    if not _can_read(card):
        return "Review this notification in Insights."
    # The read itself is delivered by this turn's own reply; the decision is
    # recorded exactly like the dashboard's read_aloud button records it.
    from core.notifications import has_write

    if has_write(card):
        store.mark_seen(notification_id)
        _reviewed(store, notification_id, record=True)
    else:
        store.mark_done(notification_id)
    body = " ".join((card.get("body") or "").split())
    content = f"'{card['title']}'" + (f" — {body}" if body else "")
    for action in card["actions"]:
        if action["type"] == "create_automation":
            content += f" Proposed daily automation: {action['automation_yaml']}"
        elif action["type"] == "add_todo":
            content += f" Proposed todo: {action['item']}"
        elif action["type"] == "add_calendar_event":
            content += f" Proposed event: {action['summary']} on {action['date']} {action.get('time', 'all day')}"
    return f"Notification card {content}. Read this to the user now."


@tool(
    name="act_on_notification",
    description=(
        "Perform one action offered by a notification card: create_automation, "
        "add_calendar_event, add_todo, run_deep_think, remember_fact (save "
        "the last fact read via read_notification verbatim), save_playbook or "
        "save_correction (approve a learning proposal) or dismiss. Call "
        "list_notifications first to find the card id and its available "
        "actions. Only use it after the user explicitly asked for it or "
        "confirmed the card's suggestion out loud."
    ),
)
def act_on_notification(notification_id: str, action_type: str, task: str = "") -> str:
    assistant = get_current_assistant()
    if assistant is None:
        return "Fulloch's assistant is not running right now."
    card, error = _lookup(notification_id)
    if error:
        return error
    from core.notification_actions import run_card_action
    from core.notifications import WRITES

    if action_type in WRITES and not _reviewed(_store(), notification_id):
        return "That action could not be completed. Please ask me to read the proposal first, then confirm the specific action."
    try:
        outcome = run_card_action(_store(), assistant, card, action_type, task=task or None)
    except (ValueError, RuntimeError, OSError) as exc:
        return f"That action could not be completed: {exc}"
    return outcome["result"]
