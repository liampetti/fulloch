"""Token-authenticated HTTP API for the Home Assistant integration only."""

import asyncio
import json
import logging
import queue
import secrets
import threading
import time

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from core import notifications as store_mod

from .credentials_store import get_credential
from .household import household_enabled
from .lifecycle import AppContext

logger = logging.getLogger(__name__)

_KEEPALIVE_SECONDS = 15
_SSE_SUBSCRIBER_QUEUE_SIZE = 100
_PROACTIVE_REQUEST_LIMIT = 2


class _TextRequest(BaseModel):
    text: str
    satellite_id: str | None = None


class _MicRequest(BaseModel):
    enabled: bool


class _ThinkingRequest(BaseModel):
    task: str


class _SatelliteRequest(BaseModel):
    satellite_id: str | None = None


def _tokens() -> list[str]:
    """Return only explicitly configured integration tokens, never satellite tokens."""
    value = get_credential("integration_tokens")
    if isinstance(value, list):
        return [str(token).strip() for token in value if str(token).strip()]
    return []


def create_integration_app(context: AppContext) -> FastAPI:
    """Build the deliberately small API consumed by the HACS integration."""
    app = FastAPI(title="Fulloch Integration API", docs_url=None, redoc_url=None, openapi_url=None)
    subscribers: list[queue.Queue] = []
    subscribers_lock = threading.Lock()
    proactive_slots = threading.BoundedSemaphore(_PROACTIVE_REQUEST_LIMIT)
    last_utterance = ""
    last_response = ""
    history_lock = threading.Lock()

    @app.middleware("http")
    async def require_integration_token(request: Request, call_next):
        authorization = request.headers.get("authorization", "")
        scheme, _, supplied = authorization.partition(" ")
        tokens = _tokens()
        if scheme.lower() != "bearer" or not supplied or not any(
            secrets.compare_digest(supplied, token) for token in tokens
        ):
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
        return await call_next(request)

    def on_turn(event: dict) -> None:
        nonlocal last_utterance, last_response
        if event.get("type") == "assistant.state":
            return
        if household_enabled() and event.get("user_id"):
            # A turn queued under a profile identity is private household
            # content; the HA integration only ever sees household turns.
            return
        role = event.get("role")
        content = event.get("content", "")
        with history_lock:
            if role == "user":
                last_utterance = content
            elif role == "assistant":
                last_response = content
        with subscribers_lock:
            dead = []
            for subscriber in subscribers:
                try:
                    subscriber.put_nowait(event)
                except queue.Full:
                    dead.append(subscriber)
                except Exception:
                    dead.append(subscriber)
            for subscriber in dead:
                subscribers.remove(subscriber)

    def start_proactive(text: str, *, satellite_id: str | None = None, emit_event: bool = True) -> bool:
        if not proactive_slots.acquire(blocking=False):
            return False

        def run() -> None:
            try:
                if satellite_id is None and emit_event:
                    context.assistant.speak_proactive(text)
                else:
                    context.assistant.speak_proactive(text, satellite_id=satellite_id, emit_event=emit_event)
            finally:
                proactive_slots.release()

        threading.Thread(target=run, daemon=True, name="integration-proactive").start()
        return True

    # Notification mirroring (Phase 4 HA surface): the store's integration
    # slot feeds the same subscriber queues, so /stream clients (the HACS
    # integration's SSE listener) see cards as they are created.
    notification_store = store_mod.get_store()

    def mirrored_card(card: dict) -> dict:
        if card["kind"] == "fact_suggestion":
            return {key: card[key] for key in ("id", "kind", "status", "created", "title")}
        return card

    def on_notification(card: dict) -> None:
        if household_enabled():
            # Cards carry no owner yet; until every producer supports
            # ownership, household mode keeps them out of the integration.
            return
        event = {"type": "notification_created", "card": mirrored_card(card), "unread": notification_store.unread_count()}
        with subscribers_lock:
            dead = []
            for subscriber in subscribers:
                try:
                    subscriber.put_nowait(event)
                except queue.Full:
                    dead.append(subscriber)
                except Exception:
                    dead.append(subscriber)
            for subscriber in dead:
                subscribers.remove(subscriber)

    notification_store.set_integration_listener(on_notification)

    context.on_attach(lambda assistant: assistant.register_turn_listener(on_turn))

    def require_ready() -> None:
        if context.assistant is None or not context.lifecycle.is_ready():
            raise HTTPException(status_code=503, detail="assistant not ready (setup or model load in progress)")

    def thinking_assistant():
        require_ready()
        if not getattr(context.assistant, "thinking_enabled", False):
            raise HTTPException(status_code=409, detail="deliberate thinking is disabled")
        return context.assistant

    def targets(identifier: str | None, *, single: bool = False) -> list[str]:
        """Accept a connection ID or the stable native device ID."""
        sessions = {
            sid: sat for sid, sat in list(context.assistant.satellites.items())
            if sid != "dashboard-text"
        }
        if not identifier or identifier.lower() == "all":
            if single:
                raise HTTPException(status_code=400, detail="a single satellite is required")
            if not sessions:
                raise HTTPException(status_code=404, detail="no satellites connected")
            return list(sessions)
        matches = [sid for sid, sat in sessions.items() if sid == identifier or sat.device_id == identifier]
        if not matches:
            raise HTTPException(status_code=404, detail="satellite not connected")
        if len(matches) != 1:
            raise HTTPException(status_code=409, detail="satellite identifier is ambiguous")
        return matches

    @app.get("/status")
    def status() -> JSONResponse:
        payload = context.lifecycle.snapshot()
        if context.assistant is None or not context.lifecycle.is_ready():
            payload.update({
                "state": "idle", "mic_enabled": False, "last_utterance": "", "last_response": "",
                "conversation_owner_id": None,
            })
        else:
            with history_lock:
                payload.update({
                    "state": context.assistant.get_state(),
                    "mic_enabled": context.assistant.audio_capture.mic_globally_enabled,
                    "last_utterance": last_utterance,
                    "last_response": last_response,
                    "thinking_job": context.assistant.active_thinking_task(skip_private=True),
                    "conversation_owner_id": context.assistant.conversation_owner_id,
                    "satellites": [
                        {"id": sid, "device_id": sat.device_id, "label": sat.label,
                         "muted": sat.user_muted, "conversation_mode": sat.conversation_mode,
                         "recognise_speakers": sat.recognise_speakers}
                        for sid, sat in list(context.assistant.satellites.items())
                        if sid != "dashboard-text"
                    ],
                })
        return JSONResponse(payload)

    @app.post("/speak")
    def speak(req: _TextRequest) -> dict:
        require_ready()
        text = req.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="empty text")
        satellite_id = targets(req.satellite_id, single=True)[0] if req.satellite_id and req.satellite_id.lower() != "all" else None
        if not start_proactive(text, satellite_id=satellite_id):
            raise HTTPException(status_code=429, detail="too many pending speech requests")
        return {"ok": True}

    @app.post("/chat")
    def chat(req: _TextRequest) -> dict:
        require_ready()
        return {"answer": context.assistant.handle_text_turn(req.text)}

    @app.get("/notifications")
    def list_notifications() -> JSONResponse:
        """The notification inbox, for HA automations and dashboards.

        Read-only: acting on a card stays on the dashboard/voice paths, which
        require an explicit user decision.
        """
        if household_enabled():
            # Cards can originate from one person's private conversation and
            # carry no owner yet; suppress until the producers do.
            return JSONResponse({"cards": [], "unread": 0})
        cards, unread = notification_store.list_cards()
        return JSONResponse({"cards": [mirrored_card(card) for card in cards], "unread": unread})

    @app.post("/mic")
    def mic(req: _MicRequest) -> dict:
        require_ready()
        context.assistant.audio_capture.mic_globally_enabled = req.enabled
        return {"ok": True, "mic_enabled": req.enabled}

    @app.post("/satellite/{action}")
    def satellite_action(action: str, req: _SatelliteRequest) -> dict:
        require_ready()
        if action not in {
            "activate_wakeword", "interrupt", "activate_conversation", "stop_conversation",
            "mute", "unmute", "replay",
        }:
            raise HTTPException(status_code=404, detail="unknown satellite action")
        if action == "replay":
            ids = targets(req.satellite_id)
            with history_lock:
                text = last_response
            if not text:
                raise HTTPException(status_code=409, detail="no response to replay")
            target = ids[0] if len(ids) == 1 else None
            if not start_proactive(text, satellite_id=target, emit_event=False):
                raise HTTPException(status_code=429, detail="too many pending speech requests")
            return {"ok": True}
        ids = targets(req.satellite_id, single=action == "activate_conversation")
        assistant = context.assistant
        if action == "activate_wakeword":
            if not assistant.audio_capture.mic_globally_enabled:
                raise HTTPException(status_code=409, detail="global microphone is muted")
            muted = [sid for sid in ids if assistant.satellites[sid].user_muted]
            if muted:
                raise HTTPException(status_code=409, detail=f"satellite microphone is muted: {', '.join(muted)}")
        for sid in ids:
            if action == "interrupt":
                assistant.interrupt_satellite(sid)
            elif action == "activate_wakeword":
                ok, message = assistant.activate_satellite_listening(sid)
                if not ok:
                    raise HTTPException(status_code=409, detail=message)
            elif action in ("mute", "unmute"):
                ok, message = assistant.set_satellite_user_muted(sid, action == "mute")
                if not ok:
                    raise HTTPException(status_code=409, detail=message)
            else:
                enabled = action == "activate_conversation"
                if not enabled and assistant.satellites[sid].conversation_mode:
                    assistant.request_stop(sid)
                ok, message = assistant.set_satellite_conversation_mode(sid, enabled)
                if not ok:
                    raise HTTPException(status_code=409, detail=message)
                assistant.send_satellite_control(sid, {
                    "type": "conversation_mode.changed", "enabled": enabled,
                    "owner": enabled, "message": message,
                })
        return {"ok": True, "satellite_ids": ids}

    @app.post("/thinking/run")
    def run_thinking(req: _ThinkingRequest) -> dict:
        try:
            job = thinking_assistant().run_thinking_task(req.task)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"job_id": job["id"], "status": job["status"]}

    def _private_job(job_id: str) -> bool:
        """True when the job belongs to a profile and must stay off this API."""
        jobs = getattr(context.assistant, "thinking_jobs", None) if context.assistant else None
        return bool(jobs and jobs.owner_of(job_id))

    @app.get("/thinking/{job_id}")
    def thinking_status(job_id: str) -> JSONResponse:
        if _private_job(job_id):
            raise HTTPException(status_code=404, detail="thinking job not found")
        job = thinking_assistant().thinking_task_status(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="thinking job not found")
        return JSONResponse(job)

    @app.post("/thinking/{job_id}/cancel")
    def cancel_thinking(job_id: str) -> dict:
        if _private_job(job_id):
            raise HTTPException(status_code=404, detail="thinking job not found")
        if not thinking_assistant().cancel_thinking_task(job_id):
            raise HTTPException(status_code=404, detail="thinking job cannot be cancelled")
        return {"ok": True}

    @app.get("/stream")
    async def stream(request: Request) -> StreamingResponse:
        subscriber: queue.Queue = queue.Queue(maxsize=_SSE_SUBSCRIBER_QUEUE_SIZE)
        with subscribers_lock:
            subscribers.append(subscriber)

        async def events():
            try:
                next_keepalive = time.monotonic() + _KEEPALIVE_SECONDS
                while not await request.is_disconnected():
                    try:
                        event = subscriber.get_nowait()
                    except queue.Empty:
                        now = time.monotonic()
                        if now >= next_keepalive:
                            yield ": keepalive\n\n"
                            next_keepalive = now + _KEEPALIVE_SECONDS
                        await asyncio.sleep(0.1)
                    else:
                        yield f"data: {json.dumps(event)}\n\n"
            finally:
                with subscribers_lock:
                    if subscriber in subscribers:
                        subscribers.remove(subscriber)

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def start_integration_api(context: AppContext, host: str, port: int) -> threading.Thread:
    """Launch the plain-HTTP integration API on a daemon thread."""
    server = uvicorn.Server(
        uvicorn.Config(
            create_integration_app(context), host=host, port=port, log_level="warning", access_log=False
        )
    )
    thread = threading.Thread(target=server.run, daemon=True, name="integration-api-uvicorn")
    thread.start()
    logger.info("Integration API listening on http://%s:%s", host, port)
    return thread
