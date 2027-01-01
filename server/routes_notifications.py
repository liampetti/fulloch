"""Dashboard routes for the notification (Insights) card inbox.

Cookie auth is inherited from the dashboard middleware; every route here
additionally requires the assistant to be READY because acting on a card is
assistant-backed. Card *creation* happens outside HTTP (Deep Think hook,
proactive engine) or through the authenticated test injector below.

Action execution is delegated to ``core.notification_actions`` — the same
executor the spoken agent tools use — so tap and voice record an identical
decision.
"""

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from core import following, insight_data, personal_guidance, proactive, routines
from core.notification_actions import run_card_action

from .lifecycle import AppContext

logger = logging.getLogger("fulloch.notifications.routes")

_RUN_REASONS = {
    "disabled": "Enable investigations in Settings → Proactive Learning and restart Fulloch.",
    "stopped": "The Insights scheduler is offline. Restart Fulloch to start it.",
    "quiet_hours": "Quiet hours are in effect.",
    "daily_cap": "Today’s shared run budget is used up.",
    "models_warming": "Models are still loading.",
    "no_model": "No model is ready.",
    "no_tools": "No read-only investigation tools are registered.",
    "remote_model": "Investigations require a local model.",
    "busy": "Waiting for Fulloch to be idle.",
    "queued": "Investigation queued.",
    "running": "An investigation is running.",
}


class NotificationActionRequest(BaseModel):
    type: str
    task: Optional[str] = None
    text: Optional[str] = None
    # Read-aloud targets exactly one satellite, like /replay: the dashboard
    # connects a playback speaker and names it. Omitted keeps the legacy
    # household-wide broadcast.
    satellite_id: Optional[str] = Field(default=None, min_length=1, max_length=256)


class NotificationTestRequest(BaseModel):
    kind: str = "insight"


def register_notification_routes(
    app: FastAPI,
    context: AppContext,
    *,
    require_ready: Callable[[], None],
) -> None:
    from core import notifications as store_mod

    store = store_mod.get_store(Path(context.config_path).parent / "notifications.json")

    def _broadcast(card: dict) -> None:
        from .household import household_enabled

        if household_enabled():
            return
        emit = context.sse_broadcast
        if emit is None:
            return
        emit({
            "role": "notification",
            "ts": time.time(),
            "card": card,
            "unread": store.unread_count(),
        })

    store.set_listener(_broadcast)

    def inactive_status():
        settings = proactive.ProactiveEngine._settings()
        return {
            "reason": "stopped" if settings["enabled"] else "disabled",
            "last_run": None, "next_run": None, "runs_today": 0,
            "daily_limit": settings["max_runs_per_day"],
            "recent_runs": [],
        }

    @app.get("/notifications/proactive")
    def proactive_status():
        require_ready()
        engine = getattr(context.assistant, "_proactive_engine", None)
        status = engine.status() if engine else inactive_status()
        try:
            active = sum(1 for _ in following.active_watches())
        except (OSError, ValueError):
            active = None
        return {**status, "message": _RUN_REASONS.get(status["reason"], ""), "active_saved": active}

    @app.post("/notifications/proactive/run", status_code=202)
    def run_investigation():
        from core.satellite_context import current_user_identity

        require_ready()
        if current_user_identity.get():
            raise HTTPException(403, "Start general investigations from Household Insights.")
        engine = getattr(context.assistant, "_proactive_engine", None)
        reason = engine.request_run() if engine else inactive_status()["reason"]
        if reason:
            raise HTTPException(409, _RUN_REASONS[reason])
        return {"queued": True}

    @app.post("/notifications/playbooks")
    def save_playbook(entry: personal_guidance.Playbook, identifier: str = ""):
        require_ready()
        try:
            return personal_guidance.save("playbooks", entry, identifier)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/notifications/corrections")
    def save_correction(entry: personal_guidance.Correction, identifier: str = ""):
        require_ready()
        try:
            return personal_guidance.save_correction(entry, identifier)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    def check_collection(collection):
        require_ready()
        if collection not in {"playbooks", "corrections"} or not personal_guidance.available():
            raise HTTPException(403, "Unlock a profile to manage preferences.")

    @app.get("/notifications/preferences/{collection}")
    def preferences(collection: str):
        check_collection(collection)
        return insight_data.records(collection)

    @app.post("/notifications/preferences/{collection}/{identifier}/delete")
    def remove_preference(collection: str, identifier: str):
        check_collection(collection)
        try:
            return insight_data.put(collection, None, identifier)
        except ValueError as error:
            raise HTTPException(404, str(error)) from error

    @app.get("/notifications/routines")
    def list_routines():
        require_ready()
        return insight_data.records("routines")

    @app.post("/notifications/routines/{identifier}/{operation}")
    def manage_routine(identifier: str, operation: str, phrase: str = ""):
        from server.household import household_enabled

        require_ready()
        if household_enabled():
            raise HTTPException(403, "Use HA to manage household routines.")
        try:
            return routines.manage(identifier, operation, phrase)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/notifications/following")
    def following_list():
        from core.proactive import web_allowed

        require_ready()
        return {"items": [{**row, "expired": following.expired(row)} for row in following.watches()],
                "web_enabled": web_allowed(),
                "enabled": bool(getattr(context.assistant, "_proactive_engine", None))}

    @app.post("/notifications/following")
    def save_watch(watch: following.Watch, identifier: str = ""):
        require_ready()
        try:
            return following.save(watch, identifier)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/notifications/following/{identifier}/{operation}")
    def manage_watch(identifier: str, operation: str):
        require_ready()
        try:
            return following.change(identifier, operation)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    def _get_or_404(notification_id: str) -> dict:
        card = store_mod.get_store().get(notification_id)
        if card is None:
            raise HTTPException(status_code=404, detail="notification not found")
        return card

    @app.get("/notifications")
    def list_notifications(summary: bool = False) -> dict:
        from core.satellite_context import current_user_identity

        from .household import household_enabled

        store = store_mod.get_store()
        if summary:
            return {"unread": store.unread_count()}
        cards, unread = store.list_cards()
        if household_enabled():
            private = current_user_identity.get() is not None
            if private:
                for card in cards:
                    card["actions"] = [a for a in card["actions"] if a["type"] != "read_aloud"]
            return {"cards": cards, "unread": unread, "scope": "Personal" if private else "Household"}
        return {"cards": cards, "unread": unread}

    @app.post("/notifications/test")
    def inject_test_card(req: NotificationTestRequest) -> dict:
        """Authenticated sample-card injector for UI development."""
        require_ready()
        kind = req.kind if req.kind in store_mod.KINDS else "insight"
        fact = kind == "fact_suggestion"
        sample = "I prefer black coffee in the morning."
        card = store_mod.get_store().create_card(
            kind=kind,
            title="Sample: remember this fact?" if fact else "Sample insight: the guest AC ran 40% longer this week",
            body=sample if fact else "This is a test card so you can try the Insights panel. "
                 "Nothing in your home was changed.",
            evidence=[{"source": "test", "ref": "notifications.test", "detail": "injected sample"}],
            actions=[{"type": "read_aloud"}, {"type": "remember_fact", "fact": sample}, {"type": "dismiss"}]
            if fact else [{"type": "read_aloud"}, {"type": "dismiss"}],
            fingerprint=f"test:{kind}:{datetime.now().strftime('%Y%m%d%H')}",
        )
        if card is None:
            raise HTTPException(status_code=422, detail="could not build a test card")
        return {"card": card}

    @app.post("/notifications/{notification_id}/read")
    def mark_read(notification_id: str) -> dict:
        require_ready()
        _get_or_404(notification_id)
        store_mod.get_store().mark_seen(notification_id)
        return {"ok": True}

    @app.post("/notifications/{notification_id}/dismiss")
    def dismiss_card(notification_id: str) -> dict:
        require_ready()
        _get_or_404(notification_id)
        if not store_mod.get_store().dismiss(notification_id):
            raise HTTPException(status_code=409, detail="already dismissed or expired")
        return {"ok": True}

    @app.post("/notifications/{notification_id}/action")
    def run_action(notification_id: str, req: NotificationActionRequest) -> dict:
        from core.satellite_context import current_user_identity

        require_ready()
        if current_user_identity.get() and req.type in {"read_aloud", "create_automation"}:
            raise HTTPException(403, "Private Insights cannot broadcast or install household automations.")
        card = _get_or_404(notification_id)
        try:
            outcome = run_card_action(
                store_mod.get_store(), context.assistant, card, req.type, task=req.task,
                text=req.text, satellite_id=req.satellite_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except OSError as exc:
            logger.warning("notification action failed: %s", exc)
            raise HTTPException(status_code=500, detail="the action could not be completed") from exc
        return {"ok": True, **outcome}
