"""Dashboard chat/status, history/SSE and assistant-backed management routes."""

import asyncio
import html
import json
import logging
import os
import queue
import re
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from math import inf, nextafter
from pathlib import Path
from typing import Literal, Optional

import requests
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from openai import BadRequestError
from pydantic import BaseModel, Field
from ruamel.yaml.error import YAMLError
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect
from starlette.staticfiles import StaticFiles

from core.chat_attachments import ImageTurnBusy
from core.language_learning import (
    LearningSettings,
    learning_phrases,
    tutor_reply,
    tutor_speech,
)
from core.learning_languages import LANGUAGES, SPEECH_BACKENDS, Language, voice_languages
from core.learning_stickers import CATALOGUE
from core.satellite_context import current_conversation_id
from core.tts_session import TtsSession

from .chat_attachments import prepare_chat_image, read_image_form
from .config_store import read_config
from .lifecycle import LOG_BUFFER, AppContext

_SERVER_DIR = Path(__file__).resolve().parent
_LOGO_PATH = _SERVER_DIR.parent / "fulloch.png"
_PARLOCH_PATH = _SERVER_DIR.parent / "parloch.png"
_ANIMATION_PATH = _SERVER_DIR.parent / "utils" / "fulloch_animate.png"
_ANIMATION_FILES = StaticFiles(directory=_ANIMATION_PATH.parent, check_dir=False)
_SERVER_INSTANCE_ID = uuid.uuid4().hex
logger = logging.getLogger(__name__)
HISTORY_LIMIT = 200
SUBSCRIBER_IDLE_KEEPALIVE_S = 15
SSE_SUBSCRIBER_QUEUE_SIZE = 100
PROACTIVE_REQUEST_LIMIT = 2
CONVERSATION_TITLE_UPDATE_CHARS = 100
LEARNING_IDLE_SECONDS = 180

_DOCUMENT_ALLOWED_TAGS = {
    "a", "blockquote", "br", "code", "del", "details", "div", "em", "figcaption", "figure",
    "h1", "h2", "h3", "h4", "h5", "h6", "hr", "img", "kbd", "li", "ol", "p", "pre",
    "s", "small", "span", "strong", "summary", "table", "tbody", "td", "th", "thead", "tr",
    "ul",
}
_DOCUMENT_ALLOWED_ATTRIBUTES = {"a": {"href", "title"}, "img": {"alt", "height", "src", "title", "width"}}


def _render_markdown_document(markdown_text: str) -> str:
    """Convert Markdown to a small, safe HTML subset for the document viewer."""
    try:
        from markdown import markdown

        rendered = markdown(markdown_text, extensions=["extra", "sane_lists"])
    except ImportError:  # Keep an older install readable until its dependencies are updated.
        rendered = f"<pre>{html.escape(markdown_text)}</pre>"

    from bs4 import BeautifulSoup

    soup = BeautifulSoup(rendered, "html.parser")
    for tag in soup.find_all(["embed", "form", "iframe", "object", "script", "style"]):
        tag.decompose()
    for tag in soup.find_all(True):
        if tag.name not in _DOCUMENT_ALLOWED_TAGS:
            tag.unwrap()
            continue
        allowed = _DOCUMENT_ALLOWED_ATTRIBUTES.get(tag.name, set())
        for attribute in list(tag.attrs):
            if attribute not in allowed:
                del tag.attrs[attribute]
        if tag.name in {"a", "img"}:
            url = tag.get("href") or tag.get("src") or ""
            if url.lower().lstrip().startswith(("javascript:", "data:")):
                if tag.name == "a":
                    tag.attrs.pop("href", None)
                else:
                    tag.decompose()
                    continue
        if tag.name == "a" and tag.get("href"):
            tag["target"] = "_blank"
            tag["rel"] = "noopener noreferrer"
    return str(soup)


def _document_html(title: str, markdown_text: str) -> str:
    """Build a standalone, readable document page without dashboard chrome."""
    body = _render_markdown_document(markdown_text)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} · Fulloch</title><style>
:root {{ color-scheme: light dark; font-family: system-ui, sans-serif; }}
body {{ margin: 0; background: #f8faf9; color: #19231e; }}
main {{ max-width: 860px; margin: 0 auto; padding: clamp(24px, 6vw, 72px) clamp(18px, 4vw, 42px); }}
article {{ font-size: 1.05rem; line-height: 1.7; }}
h1, h2, h3 {{ line-height: 1.2; margin-top: 1.8em; }} h1 {{ margin-top: 0; }}
a {{ color: #087f72; }} pre, code {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
pre {{ overflow-x: auto; padding: 1rem; border-radius: 8px; background: #eaf0ec; }}
code {{ padding: .12em .3em; border-radius: 4px; background: #eaf0ec; }} pre code {{ padding: 0; background: none; }}
blockquote {{ margin-left: 0; padding-left: 1rem; border-left: 3px solid #49a38f; color: #425148; }}
table {{ display: block; width: 100%; max-width: 100%; overflow-x: auto; border-collapse: collapse; }} th, td {{ padding: .6rem; border: 1px solid #ccd8d1; text-align: left; }}
img {{ max-width: 100%; height: auto; }}
.document-action {{ position: fixed; top: 14px; right: 16px; width: 34px; height: 34px; display: grid; place-items: center; border: 0; border-radius: 7px; background: transparent; color: inherit; cursor: pointer; }}
.document-action:hover {{ background: #8882; }} .document-action:disabled {{ opacity: .5; cursor: wait; }}
.document-action svg {{ width: 19px; height: 19px; fill: none; stroke: currentColor; stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round; }}
#document-editor {{ box-sizing: border-box; width: 100%; min-height: 75vh; resize: vertical; border: 1px solid #8885; border-radius: 8px; padding: 16px; background: transparent; color: inherit; font: .95rem/1.6 ui-monospace, monospace; }}
#document-error {{ color: #c44; font-size: .9rem; }}
@media (prefers-color-scheme: dark) {{ body {{ background: #121a16; color: #e5eee8; }} pre, code {{ background: #202b25; }} blockquote {{ color: #b7c6bd; }} th, td {{ border-color: #3b4b42; }} a {{ color: #62c9af; }} }}
</style><script src="/static/js/document-viewer.js" defer></script></head><body>
<button class="document-action" id="document-action" type="button" aria-label="Edit document" title="Edit document">
<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m16 3 5 5L8 21H3v-5ZM14 5l5 5"/></svg></button>
<main><p id="document-error" role="alert" hidden></p><article id="document-content">{body}</article>
<textarea id="document-editor" aria-label="Markdown document" spellcheck="false" hidden>{html.escape(markdown_text)}</textarea>
</main></body></html>"""

# /status is polled frequently. Cache YAML parsing by path and mtime; edits
# invalidate automatically, including changes made by the settings routes.
_CONFIG_CACHE: dict = {"path": None, "mtime": None, "data": None}


def _read_config_cached(path: str) -> dict:
    """Return the cached config when its path and file mtime are unchanged."""
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return read_config(path)
    if (
        _CONFIG_CACHE["path"] == path
        and _CONFIG_CACHE["mtime"] == mtime
        and _CONFIG_CACHE["data"] is not None
    ):
        return _CONFIG_CACHE["data"]
    data = read_config(path)
    _CONFIG_CACHE["path"] = path
    _CONFIG_CACHE["mtime"] = mtime
    _CONFIG_CACHE["data"] = data
    return data


class SatelliteSettingRequest(BaseModel):
    enabled: bool


class ChatRequest(BaseModel):
    text: str
    ha_area: Optional[str] = Field(default=None, max_length=256)
    conversation_revision: int | None = Field(default=None, ge=0)


class LearningTurn(BaseModel):
    session: str = Field(min_length=1, max_length=64)
    text: str | None = Field(default=None, max_length=4000)
    turn_number: int | None = Field(default=None, ge=0)
    resume: bool = False


class StickerGoal(BaseModel):
    target: Language
    sticker: str | None = Field(max_length=64)


class LearningReplay(BaseModel):
    session: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=4000)
    language: str = Field(min_length=2, max_length=8)


class ExclusiveEnd(BaseModel):
    session: str = Field(min_length=1, max_length=64)


class SpeakRequest(BaseModel):
    text: str


class ReplayRequest(SpeakRequest):
    satellite_id: str = Field(min_length=1, max_length=256)


class MicRequest(BaseModel):
    enabled: bool


class StopRequest(BaseModel):
    # Defaults to the active turn owner when omitted.
    satellite_id: Optional[str] = None


class FactRequest(BaseModel):
    text: str


class NoteRequest(BaseModel):
    content: str


class DocumentSearchRequest(BaseModel):
    query: str = Field(max_length=500)


class ConversationSearchRequest(BaseModel):
    query: str = Field(max_length=500)
    offset: int = Field(default=0, ge=0)


class ConversationLoadRequest(BaseModel):
    current: Literal["save", "clear", "archive"]


class EntityDenyRequest(BaseModel):
    entity_id: str
    denied: bool


class EntitiesDenyRequest(BaseModel):
    entity_ids: list[str]
    denied: bool


class ThinkingTaskRequest(BaseModel):
    task: str


def register_chat_routes(
    app: FastAPI,
    context: AppContext,
    *,
    require_ready: Callable[[], None],
    static_dir: Path,
) -> None:
    """Own per-app history, subscribers and proactive slots; attach via context.

    The context remains live so first-run setup can attach the assistant after
    registration. Locks and queues belong to this app, never to the module.
    """
    from core.turn_history import CHAT_SESSION_TIMEOUT_S

    lifecycle = context.lifecycle
    from .conversations import NEW_CHAT_TITLE, ConversationStore, conversation_title

    store = ConversationStore(os.environ.get(
        "FULLOCH_CONVERSATION_DB", str(Path(context.config_path).parent / "conversations.sqlite3"),
    ))
    history_log, restored_context = store.active()
    active_chat_id = store.chat_id()
    active_is_learning = store.learning(active_chat_id) is not None
    reopened_at = None
    conversation_revision = 0
    history_lock = threading.RLock()
    conversation_gate = threading.Lock()
    pending_titles: dict[str, tuple[int, list[str]]] = {}
    title_worker_running = False
    subscribers: list[queue.Queue] = []
    browser_streams: dict[str, int] = {}
    subscribers_lock = threading.Lock()
    proactive_slots = threading.BoundedSemaphore(PROACTIVE_REQUEST_LIMIT)
    startup_greeting_seeded = bool(history_log)
    conversation_storage_healthy = True
    learn_enabled = False
    active_learning = None

    def browser_tab(request):
        tab = request.headers.get("x-fulloch-tab", "")
        return tab if re.fullmatch(r"[0-9a-f]{32}", tab) else None

    def exclusive_owner():
        if active_learning:
            return ("learn", active_learning["tab"], active_learning["id"], "Dashboard browser", None)
        assistant = context.assistant
        owner = getattr(assistant, "conversation_owner_id", None)
        if not isinstance(owner, str):
            return None
        reservation = getattr(assistant, "conversation_reservation", None)
        reserved = reservation() if callable(reservation) else None
        owner, token, tab = reserved if isinstance(reserved, tuple) else (owner, None, None)
        if isinstance(owner, str):
            sat = assistant.satellites.get(owner)
            if sat:
                return ("conversation", tab or getattr(sat, "browser_tab", None), token or owner,
                        sat.label or sat.ha_area_name or "Voice satellite", owner)
        return None

    def guard_chat(request):
        owner = exclusive_owner()
        if owner and (not owner[1] or owner[1] != browser_tab(request)):
            raise HTTPException(status_code=409, detail="Chat is in use in another session.")

    def require_learn_enabled():
        if not learn_enabled:
            raise HTTPException(status_code=403, detail="Language practice is disabled.")

    def stop_learning(session_id=None, *, tab=None):
        nonlocal active_learning
        with history_lock:
            session = active_learning
            if not session or (session_id and session["id"] != session_id) or (tab and session["tab"] != tab):
                return False
            active_learning = None
            if session["turn"]:
                session["turn"].stop()
            if session["timer"]:
                session["timer"].cancel()
            context.assistant.release_learning(session["id"])
            broadcast_event({"role": "exclusive_changed"})
            return True

    def arm_learning_idle(session, playback_seconds=0):
        if session["timer"]:
            session["timer"].cancel()

        def expire():
            with history_lock:
                if active_learning is session and session["timer"] is timer and not session["turn"]:
                    stop_learning(session["id"])

        timer = threading.Timer(LEARNING_IDLE_SECONDS + playback_seconds, expire)
        timer.daemon = True
        session["timer"] = timer
        timer.start()

    def reserve_learning(request):
        tab = browser_tab(request)
        if not tab:
            raise HTTPException(status_code=400, detail="Open the dashboard to start language practice.")
        session_id = uuid.uuid4().hex
        if not context.assistant.acquire_learning(session_id, tab):
            raise HTTPException(status_code=409, detail="End the current exclusive session before starting Learn.")
        return session_id, tab

    def activate_learning(session_id, tab):
        nonlocal active_learning
        active_learning = {
            "id": session_id, "tab": tab, "chat": active_chat_id, "timer": None, "turn": None,
            "pending": None, "notice": "", "unlocks": [],
        }
        arm_learning_idle(active_learning)
        assistant = context.assistant
        state = store.learning(active_chat_id)
        assistant.set_learning_phrases(session_id, learning_phrases(state))
        settings = state["settings"]
        if getattr(assistant, "_tts_backend", None) == "pocket-tts-pytorch" and supports_lesson(settings):
            try:
                assistant._tts_module.prepare_languages(settings["primary"], settings["target"])
            except OSError:
                logger.exception("Could not prepare Pocket TTS lesson languages")
        broadcast_event({"role": "exclusive_changed"})

    def assistant_context():
        history = getattr(context.assistant, "_history", None)
        satellite_histories = getattr(context.assistant, "_satellite_histories", {})
        visible_satellites = {event.get("satellite_id") for event in history_log if event.get("source") == "voice"}
        return {
            "dashboard": list(history[-50:]) if isinstance(history, list) else [],
            "satellites": {key: list(value[-50:]) for key, value in satellite_histories.items()
                           if isinstance(key, str) and key in visible_satellites and isinstance(value, list)}
            if isinstance(satellite_histories, dict) else {},
        }

    def apply_context(events, saved, *, restore_satellites=False):
        history = getattr(context.assistant, "_history", None)
        if not isinstance(history, list):
            return
        dashboard = saved.get("dashboard", []) if isinstance(saved, dict) else saved
        if not dashboard:
            dashboard = [{"role": event["role"], "content": event["content"]}
                         for event in events if event.get("role") in {"user", "assistant"}
                         and event.get("source") == "text" and isinstance(event.get("content"), str)]
        history[:] = dashboard[-50:]
        if restore_satellites and isinstance(saved, dict):
            satellite_histories = getattr(context.assistant, "_satellite_histories", None)
            if isinstance(satellite_histories, dict):
                restored_at = getattr(context.assistant, "_restored_voice_context", None)
                if not isinstance(restored_at, dict):
                    restored_at = {}
                for satellite_id, entries in saved.get("satellites", {}).items():
                    if isinstance(satellite_id, str) and isinstance(entries, list):
                        satellite_histories[satellite_id] = entries[-50:]
                        restored_at[satellite_id] = time.monotonic()
                context.assistant._restored_voice_context = restored_at
        if hasattr(context.assistant, "_laya_context"):
            context.assistant._laya_context = None

    def clear_voice_context():
        histories = getattr(context.assistant, "_satellite_histories", None)
        if isinstance(histories, dict):
            histories.clear()
        restored = getattr(context.assistant, "_restored_voice_context", None)
        if isinstance(restored, dict):
            restored.clear()
        for satellite in getattr(context.assistant, "satellites", {}).values():
            satellite.fastpath_light_context = None
            satellite.pending_light_clarification = None
        if hasattr(context.assistant, "_startup_greeting_response"):
            context.assistant._startup_greeting_response = None

    @contextmanager
    def manage_conversation():
        """Never replace context while a foreground turn is in progress."""
        from core.turn_arbiter import TurnArbiter

        assistant = context.assistant
        lock = getattr(assistant, "_turn_lock", None)
        acquired = False
        arbiter = getattr(assistant, "_turn_arbiter", None)
        reserved = False
        if not conversation_gate.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Wait for the current turn to finish")
        try:
            if isinstance(arbiter, TurnArbiter):
                if not arbiter.try_acquire("dashboard-management"):
                    raise HTTPException(status_code=409, detail="Wait for the current turn to finish")
                reserved = True
            elif isinstance(getattr(arbiter, "owner", None), str) and arbiter.owner:
                raise HTTPException(status_code=409, detail="Wait for the current turn to finish")
            if isinstance(lock, type(threading.Lock())):
                if not lock.acquire(blocking=False):
                    raise HTTPException(status_code=409, detail="Wait for the current turn to finish")
                acquired = True
            yield
        finally:
            if acquired:
                lock.release()
            if reserved:
                arbiter.release("dashboard-management")
            conversation_gate.release()

    def broadcast_event(event: dict) -> None:
        with subscribers_lock:
            dead = []
            for q in subscribers:
                try:
                    q.put_nowait(event)
                except queue.Full:
                    dead.append(q)
                except Exception:
                    dead.append(q)
            for q in dead:
                subscribers.remove(q)

    def generate_titles() -> None:
        nonlocal title_worker_running
        while True:
            with history_lock:
                if not pending_titles:
                    title_worker_running = False
                    return
                chat_id = next(iter(pending_titles))
                request = pending_titles[chat_id]
            message_chars, messages = request
            token = current_conversation_id.set(chat_id)
            try:
                try:
                    raw = context.assistant.generate_conversation_title(messages)
                except Exception:
                    logger.debug("Could not generate a conversation title", exc_info=True)
                    raw = None
                lines = raw.strip().splitlines() if isinstance(raw, str) else []
                title = " ".join(lines[0].strip("`\"' ").split())[:80].rstrip() if lines else ""
                with history_lock:
                    if pending_titles.get(chat_id) is not request:
                        continue
                    if not any(char.isalnum() for char in title) or title.casefold() == NEW_CHAT_TITLE.casefold():
                        current_title, _ = store.title_info(chat_id) or (None, 0)
                        if current_title and current_title != NEW_CHAT_TITLE:
                            continue
                        title = " ".join(messages[0].split())[:80].rstrip()
                    if store.set_title(chat_id, title, message_chars):
                        broadcast_event({
                            "role": "conversation_title", "conversation_id": chat_id,
                            "title": title, "revision": conversation_revision,
                        })
            except Exception:
                logger.exception("Could not save conversation title")
            finally:
                current_conversation_id.reset(token)
                with history_lock:
                    if pending_titles.get(chat_id) is request:
                        del pending_titles[chat_id]

    def queue_conversation_title() -> None:
        # Called with history_lock held, after the reply has been persisted.
        nonlocal title_worker_running
        assistant = context.assistant
        if getattr(assistant, "llm_enabled", True) is False or not callable(
            getattr(assistant, "generate_conversation_title", None)
        ):
            return
        messages = [event["content"].strip() for event in history_log
                    if event.get("role") == "user" and event.get("source") in {"text", "voice"}
                    and isinstance(event.get("content"), str) and event["content"].strip()]
        message_chars = sum(map(len, messages))
        if not messages:
            return
        if active_chat_id in pending_titles:
            previous_chars = pending_titles[active_chat_id][0]
        else:
            previous_chars = (store.title_info(active_chat_id) or (None, 0))[1]
        if previous_chars and message_chars - previous_chars < CONVERSATION_TITLE_UPDATE_CHARS:
            return
        if len(messages) > 6:
            messages = messages[:1] + messages[-5:]
        pending_titles[active_chat_id] = (message_chars, [text[:240] for text in messages])
        if not title_worker_running:
            title_worker_running = True
            threading.Thread(target=generate_titles, name="conversation-title", daemon=True).start()

    def on_turn(event: dict) -> None:
        nonlocal conversation_storage_healthy
        # Native lifecycle events have no chat role and aren't dashboard messages.
        if not event.get("role"):
            if event.get("type") == "satellites.changed":
                broadcast_event({"role": "exclusive_changed"})
            elif event.get("type") == "learn.transcript":
                on_learning_transcript(event)
            return
        with history_lock:
            chat_id = event.get("conversation_id")
            if event["role"] == "thinking" and not chat_id:
                return
            proactive_text = event["role"] == "assistant" and event.get("source") == "proactive"
            if chat_id and chat_id != active_chat_id:
                if proactive_text and store.title_info(chat_id) is None:
                    # The conversation it targeted is gone; keep the text in
                    # the active one instead of dropping it.
                    chat_id = None
                else:
                    try:
                        if store.append_archived(chat_id, event):
                            broadcast_event({"role": "conversation_history_changed"})
                    except Exception:
                        logger.exception("Could not persist an event for an archived conversation")
                    return
            event = {**event, "conversation_id": active_chat_id}
            if active_is_learning:
                if proactive_text:
                    # Learning owns the voice, so the announcement cannot be
                    # spoken. Persist it as text — live and across reloads —
                    # so it is readable when the lesson ends.
                    try:
                        store.append_learning(active_chat_id, [event], store.learning(active_chat_id))
                    except Exception:
                        logger.exception("Could not persist proactive speech during a lesson")
                        conversation_storage_healthy = False
                    history_log.append(event)
                    broadcast_event({**event, "revision": conversation_revision})
                return
            history_log.append(event)
            history_changed = False
            if event.get("role") != "reset":
                saved = assistant_context() if event.get("role") == "assistant" and event.get("source") in {"text", "voice"} else None
                try:
                    history_changed = store.append(event, saved)
                except Exception:
                    logger.exception("Could not persist the active conversation")
                    conversation_storage_healthy = False
            broadcast_event({
                **event, "revision": conversation_revision,
                **({"conversation_history_changed": True} if history_changed else {}),
            })
            if not conversation_storage_healthy:
                broadcast_event({"role": "conversation_storage_error", "ts": time.time(),
                                 "revision": conversation_revision})
            elif event["role"] == "assistant" and event.get("source") in {"text", "voice"}:
                queue_conversation_title()

    def conversation_changed(role):
        # Called with history_lock held, so no turn can be broadcast between
        # the transcript change and its notification.
        nonlocal active_chat_id, active_is_learning, conversation_revision
        nonlocal startup_greeting_seeded, conversation_storage_healthy, reopened_at
        active_chat_id = store.chat_id()
        active_is_learning = store.learning(active_chat_id) is not None
        reopened_at = time.time() if role == "conversation_loaded" else None
        conversation_revision += 1
        startup_greeting_seeded = True
        conversation_storage_healthy = True
        broadcast_event({"role": role, "ts": time.time(), "revision": conversation_revision})
        return {"ok": True, "revision": conversation_revision}

    def clear_chat():
        clear_voice_context()
        history_log.clear()
        apply_context([], [])

    def begin_chat_turn() -> str:
        """Roll over before a foreground turn reads or appends any chat context."""
        with history_lock:
            if active_is_learning or not conversation_storage_healthy:
                return active_chat_id
            last_request = next((
                event["ts"] for event in reversed(history_log)
                if event.get("role") == "user" and event.get("source") in {"text", "voice"}
                and not event.get("busy") and isinstance(event.get("ts"), (int, float))
            ), None)
            if last_request is None:
                return active_chat_id
            idle_seconds = time.time() - max(last_request, reopened_at or last_request)
            if idle_seconds <= CHAT_SESSION_TIMEOUT_S:
                return active_chat_id
            try:
                store.start_new(assistant_context())
            except Exception:
                logger.exception("Could not archive idle conversation %s", active_chat_id)
                return active_chat_id
            logger.info("Archived conversation %s after %.0fs of inactivity", active_chat_id, idle_seconds)
            clear_chat()
            conversation_changed("reset")
            return active_chat_id

    def _start_proactive(*args, **kwargs) -> bool:
        """Bound pending speech work rather than growing request threads."""
        if not proactive_slots.acquire(blocking=False):
            return False

        def run() -> None:
            try:
                context.assistant.speak_proactive(*args, **kwargs)
            finally:
                proactive_slots.release()

        threading.Thread(target=run, daemon=True, name="dashboard-proactive").start()
        return True

    def _seed_startup_greeting(assistant) -> None:
        nonlocal startup_greeting_seeded
        greeting = getattr(assistant, "greeting_text", "").strip() if assistant else ""
        if not greeting:
            return
        with history_lock:
            if startup_greeting_seeded or active_is_learning:
                return
            startup_greeting_seeded = True
            on_turn({"role": "assistant", "content": greeting, "ts": time.time(), "source": "startup"})

    def chat_events(chat_id):
        with history_lock:
            return list(history_log) if chat_id == active_chat_id else store.events_for_chat(chat_id)

    def _attach_turn_listener(assistant) -> None:
        nonlocal learn_enabled
        try:
            config = read_config(context.config_path)
        except (OSError, YAMLError) as error:
            logger.warning("Could not read language learning configuration: %s", error)
            config = {}
        learning_config = config.get("language_learning") if isinstance(config, dict) else None
        learn_enabled = isinstance(learning_config, dict) and learning_config.get("enabled") is True
        assistant._chat_id_provider = lambda: active_chat_id
        assistant._chat_events_provider = chat_events
        assistant._chat_turn_start = begin_chat_turn
        if history_log and not active_is_learning:
            apply_context(history_log, restored_context, restore_satellites=True)
        assistant.register_turn_listener(on_turn)
        _seed_startup_greeting(assistant)

    context.on_attach(_attach_turn_listener)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        # Keep users on setup/loading until the models and greeting are ready.
        ready = context.assistant is not None and lifecycle.is_ready()
        page = "index.html" if ready else "setup.html"
        html = (static_dir / page).read_text(encoding="utf-8")
        if ready:
            general = read_config(context.config_path).get("general") or {}
            prefs = {
                "theme": general.get("dashboard_theme", "auto"),
                "show_turn_details": general.get("dashboard_show_turn_details", False),
            }
            html = html.replace(
                "<script>\n  // Apply the configured appearance",
                f"<script>window.FULLOCH_DASHBOARD_PREFS = {json.dumps(prefs)};</script>\n<script>\n  // Apply the configured appearance",
            )
        return html

    @app.get("/logo.png")
    def logo(request: Request) -> FileResponse:
        # The canvas requests a specific sprite; the default follows live health.
        q = request.query_params.get("remote")
        remote = (q == "1") if q is not None else getattr(context.assistant, "endpoint_location", None) == "external"
        path = _PARLOCH_PATH if remote and _PARLOCH_PATH.is_file() else _LOGO_PATH
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-cache"})

    @app.get("/fulloch_animate.png")
    async def animation_sheet(request: Request) -> Response:
        response = await _ANIMATION_FILES.get_response(_ANIMATION_PATH.name, request.scope)
        response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/config")
    def get_config() -> JSONResponse:
        wakeword = getattr(context.assistant, "wakeword", "") or ""
        return JSONResponse({"wakeword": wakeword.title()})

    @app.get("/history")
    def get_history(state: bool = False) -> JSONResponse:
        _seed_startup_greeting(context.assistant)
        with history_lock:
            if state:
                title_info = store.title_info(active_chat_id)
                return JSONResponse({
                    "events": [event for event in history_log if event.get("role") != "reset"],
                    "active_id": active_chat_id if title_info else None,
                    "conversation_id": active_chat_id,
                    "title": (title_info[0] or conversation_title(history_log)) if title_info else None,
                    "revision": conversation_revision,
                    "persisted": conversation_storage_healthy,
                })
            return JSONResponse(list(history_log))

    def resolve_document(document_path: str) -> Path:
        """Resolve a visible Markdown document without exposing the filesystem."""
        from tools.notes_root import get_notes_root

        root = get_notes_root().resolve()
        path = (root / document_path).resolve()
        if (
            not path.is_relative_to(root)
            or path.suffix.lower() != ".md"
            or not path.is_file()
            or any(part.startswith(".") for part in path.relative_to(root).parts)
        ):
            raise HTTPException(status_code=404, detail="document not found")
        return path

    def document_response(path: Path) -> HTMLResponse:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as error:
            logger.warning("Unable to open document %s: %s", path, error)
            raise HTTPException(status_code=404, detail="document not found") from error
        return HTMLResponse(_document_html(path.stem.replace("-", " "), text))

    def visible_documents(root: Path) -> list[dict]:
        """List documents using the same resolved-path rules as the viewer."""
        documents = []
        try:
            candidates = root.rglob("*.md")
            for path in candidates:
                try:
                    resolved = path.resolve()
                    relative = resolved.relative_to(root)
                    if not resolved.is_file() or any(part.startswith(".") for part in relative.parts):
                        continue
                    documents.append({
                        "path": relative.as_posix(),
                        "title": resolved.stem.replace("-", " "),
                        "modified_at": resolved.stat().st_mtime,
                    })
                except (OSError, ValueError):
                    continue
        except OSError as error:
            logger.warning("Unable to list documents in %s: %s", root, error)
        documents.sort(key=lambda document: document["path"].casefold())
        return documents

    @app.get("/api/documents")
    def list_documents() -> JSONResponse:
        """Return Markdown documents that are available to Fulloch's notes tools."""
        from tools.notes_root import get_notes_root

        return JSONResponse({"documents": visible_documents(get_notes_root().resolve())})

    @app.post("/api/documents/search")
    def search_documents(req: DocumentSearchRequest) -> JSONResponse:
        from tools import notes
        from tools.notes_root import get_notes_root

        query = req.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="Search query is empty")
        root = get_notes_root().resolve()
        documents = {document["path"]: document for document in visible_documents(root)}
        if not documents:
            return JSONResponse({"results": []})
        try:
            matches = notes._get_index().search_documents(
                query, allowed_files=set(documents), k=50, min_score=notes.SEMANTIC_MIN_SCORE,
            )
        except Exception as error:
            logger.exception("Document semantic search failed")
            raise HTTPException(status_code=503, detail="Document search is unavailable") from error
        if get_notes_root().resolve() != root:
            raise HTTPException(status_code=409, detail="Documents folder changed; please search again")
        results = []
        for _score, chunk in matches:
            try:
                resolve_document(chunk.file)
            except HTTPException:
                continue
            document = documents.get(chunk.file)
            if document is not None:
                results.append({**document, "excerpt": notes._truncate_snippet(chunk.text, 240)})
        return JSONResponse({"results": results})

    @app.get("/documents/{document_path:path}")
    def get_document(document_path: str) -> HTMLResponse:
        return document_response(resolve_document(document_path))

    def save_document(path: Path, content: str) -> dict:
        from tools.notes import _after_write
        from tools.notes_storage import write_atomic

        try:
            write_atomic(path, content, prefix=".document-")
        except OSError as error:
            logger.warning("Unable to save document %s: %s", path, error)
            raise HTTPException(status_code=500, detail="Could not save the document.") from error
        _after_write(path)
        return {"html": _render_markdown_document(content)}

    @app.put("/documents/{document_path:path}")
    def update_document(document_path: str, req: NoteRequest) -> dict:
        return save_document(resolve_document(document_path), req.content)

    def resolve_report(note_id: str) -> Path:
        from core.thinking_reports import report_path

        try:
            path = report_path(note_id)
        except (OSError, RuntimeError, ValueError):
            path = None
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="report not found")
        return path

    @app.put("/reports/{note_id:path}")
    def update_report(note_id: str, req: NoteRequest) -> dict:
        return save_document(resolve_report(note_id), req.content)

    @app.get("/reports/{note_id:path}")
    def get_report(note_id: str) -> HTMLResponse:
        """Render reports from the dedicated reports directory in a new browser tab."""
        return document_response(resolve_report(note_id))

    @app.post("/reset")
    def reset_chat(request: Request) -> dict:
        require_ready()
        with manage_conversation(), history_lock:
            guard_chat(request)
            stop_learning()
            store.clear()
            pending_titles.pop(active_chat_id, None)
            clear_chat()
            # Keep the marker in the legacy /history response.
            history_log.append({"role": "reset", "ts": time.time()})
            conversation_changed("reset")
        return {"ok": True}

    @app.post("/conversations/new")
    def new_conversation(request: Request) -> dict:
        require_ready()
        with manage_conversation(), history_lock:
            guard_chat(request)
            if not conversation_storage_healthy:
                raise HTTPException(status_code=503, detail="The active conversation could not be fully persisted")
            store.start_new(assistant_context())
            stop_learning()
            clear_chat()
            return conversation_changed("reset")

    @app.get("/learn/stickers")
    def sticker_book(target: Language, request: Request) -> dict:
        require_ready()
        require_learn_enabled()
        with history_lock:
            guard_chat(request)
            return store.stickers(target, full=True)

    @app.post("/learn/goal")
    def sticker_goal(req: StickerGoal, request: Request) -> dict:
        require_ready()
        require_learn_enabled()
        with history_lock:
            guard_chat(request)
            try:
                store.set_sticker_goal(req.target, req.sticker)
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
            return {"ok": True}

    @app.get("/learn/sessions")
    def saved_lessons(request: Request, offset: int = Query(0, ge=0, le=2**63 - 1)) -> dict:
        require_ready()
        require_learn_enabled()
        with history_lock:
            guard_chat(request)
            return store.lessons(offset)

    @app.post("/learn/start")
    def start_learning(settings: LearningSettings, request: Request) -> dict:
        require_ready()
        require_learn_enabled()
        with manage_conversation(), history_lock:
            guard_chat(request)
            assistant = context.assistant
            available = voice_languages(assistant)
            if available and not {settings.primary, settings.target}.issubset(available):
                raise HTTPException(status_code=422, detail="Choose languages supported by the current speech models.")
            if not assistant.llm_enabled or getattr(assistant, "active_model", assistant.slm_model) is None:
                raise HTTPException(status_code=503, detail="Language practice needs an available AI model.")
            if not conversation_storage_healthy:
                raise HTTPException(status_code=503, detail="The active conversation could not be fully persisted.")
            reservation = reserve_learning(request)
            try:
                store.start_new(
                    assistant_context(), title=f"{LANGUAGES[settings.target]} practice",
                    learning={"settings": settings.model_dump(exclude_none=True), "task": "",
                              "completed": 0, "turn_number": 0},
                )
            except Exception:
                assistant.release_learning(reservation[0])
                raise
            clear_chat()
            change = conversation_changed("reset")
            activate_learning(*reservation)
            return {**change, "session": reservation[0]}

    @app.post("/learn/stop")
    def end_learning(req: ExclusiveEnd, request: Request) -> dict:
        tab = browser_tab(request)
        return {"ok": bool(tab and stop_learning(req.session, tab=tab))}

    @app.post("/learn/turn")
    def learning_turn(req: LearningTurn, request: Request) -> dict:
        require_ready()
        require_learn_enabled()
        with history_lock:
            session = active_learning
            if not session or session["tab"] != browser_tab(request) or session["id"] != req.session:
                raise HTTPException(status_code=409, detail="This learning session has ended or is open elsewhere.")
            text = (req.text or "").strip()
            work = begin_learning_turn(session, text, req.turn_number, resume=req.resume)
        return run_learning_turn(session, text, work, resume=req.resume) if work else {"ok": True}

    def _start_learning_speech(text: str, language: str, satellite_id: str) -> bool:
        """Replay one learning bubble without growing request threads."""
        if not proactive_slots.acquire(blocking=False):
            return False

        def run() -> None:
            try:
                if not context.assistant.speak_learning(text, language, satellite_id):
                    logger.info("Learning replay skipped: this backend cannot play %s", language)
            finally:
                proactive_slots.release()

        threading.Thread(target=run, daemon=True, name="learn-replay").start()
        return True

    @app.post("/learn/replay")
    def learning_replay(req: LearningReplay, request: Request) -> dict:
        require_ready()
        require_learn_enabled()
        with history_lock:
            session = active_learning
            if not session or session["tab"] != browser_tab(request) or session["id"] != req.session:
                raise HTTPException(status_code=409, detail="This learning session has ended or is open elsewhere.")
            sat = learning_satellite(session)
            if sat is None or sat.tts_sink is None:
                raise HTTPException(status_code=409, detail="Voice playback is not connected for this session.")
            text = (req.text or "").strip()
            if not text:
                raise HTTPException(status_code=400, detail="empty text")
            if req.language not in SPEECH_BACKENDS.get(getattr(context.assistant, "_tts_backend", None), ()):
                raise HTTPException(status_code=400, detail="unsupported language")
            if session["turn"] is not None:
                # A replay replaces whatever the tutor is speaking right now;
                # the bubbles are already saved, so stopping the turn only
                # cuts off the remaining speech.
                session["turn"].stop()
        if not _start_learning_speech(text, req.language, sat.id):
            raise HTTPException(status_code=429, detail="too many pending speech requests")
        return {"ok": True}

    def learning_satellite(session):
        return next(
            (sat for sat in context.assistant.satellites.copy().values() if sat.learning_session == session["id"]),
            None,
        )

    def begin_learning_turn(session, text, turn_number=None, *, resume=False):
        if session["turn"]:
            raise HTTPException(status_code=409, detail="Wait for the current practice turn to finish.")
        state = store.learning(session["chat"])
        if not state:
            raise HTTPException(status_code=409, detail="This learning chat no longer exists.")
        if turn_number is not None and turn_number != state.get("turn_number", 0):
            raise HTTPException(status_code=409, detail="This practice turn has already changed.")
        if resume and (text or not state["task"]):
            raise HTTPException(status_code=400, detail="Only an existing task can be replayed.")
        if not resume and not text and state["task"]:
            return None
        if text and not state["task"]:
            raise HTTPException(status_code=409, detail="Start the first practice task before answering.")
        turn = session["turn"] = TtsSession()
        session["notice"] = ""
        session["timer"].cancel()
        broadcast_event({"role": "exclusive_changed"})
        # Snapshot under the lock; the tutor fits this to the active model.
        return turn, state, history_log.copy()

    def on_learning_transcript(event):
        with history_lock:
            session = active_learning
            if not session or session["id"] != event["session"]:
                return
            sat = learning_satellite(session)
            if not sat or sat.id != event["satellite_id"] or sat.user_muted:
                return
            state = store.learning(session["chat"])
            if not state or not state["task"] or not learning_voice_available(state["settings"]):
                return
            session["pending"] = (event["text"][:4000], sat.id)
            if session["turn"]:
                session["turn"].stop()
            if sat.tts_sink is not None and (sat.tts_active.is_set() or sat.last_turn_end > time.monotonic()):
                context.assistant._tts_module.force_cancel_playback(sat.tts_sink)
                sat.last_turn_end = 0.0
            if not session["turn"]:
                start_pending_learning_voice(session)

    def start_pending_learning_voice(session):
        pending = session["pending"]
        session["pending"] = None
        sat = learning_satellite(session)
        if not pending or not sat or sat.id != pending[1] or sat.user_muted:
            return False
        text, _ = pending
        work = begin_learning_turn(session, text)

        def respond():
            try:
                run_learning_turn(session, text, work, voice=True)
            except HTTPException:
                pass  # The status card already shows the tutor error.

        threading.Thread(target=respond, name="learn-voice", daemon=True).start()
        return True

    def speak_turn(session, turn, sat, parts, settings):
        assistant = context.assistant
        if not sat or sat.tts_sink is None or turn.cancelled or not supports_lesson(settings):
            return
        # Stop the producer on disconnect before draining its bounded queue.
        sat.turn_session = turn
        try:
            all_spoken = assistant.satellites.get(sat.id) is sat and tutor_speech(assistant, sat, parts, turn)
        except Exception:  # noqa: BLE001 - the saved text remains available
            logger.exception("Practice speech synthesis failed")
            all_spoken = False
        finally:
            sat.turn_session = None
        if not all_spoken and not turn.cancelled:
            session["notice"] = "Some speech audio is unavailable in the selected language. Read the reply in chat."

    def run_learning_turn(session, text, work, *, voice=False, resume=False):
        assistant = context.assistant
        turn, state, events = work
        try:
            if turn.cancelled:
                return {"ok": False}
            if resume:
                parts = [(e["content"], e["language"]) for e in events
                         if e.get("source") == "learn" and e.get("role") == "assistant" and e.get("language")][-2:]
                speak_turn(session, turn, learning_satellite(session), parts, state["settings"])
                return {"ok": not turn.cancelled}
            try:
                reply = tutor_reply(assistant, state, events, text, lambda: turn.cancelled, voice=voice)
            except Exception as error:  # noqa: BLE001 - no normal assistant fallback
                if turn.cancelled:
                    return {"ok": False}
                logger.warning("Practice generation failed: %s", type(error).__name__)
                session["notice"] = "The tutor couldn't reply. Try again or stop practice."
                raise HTTPException(status_code=503, detail=session["notice"]) from error
            with history_lock:
                if active_learning is not session or turn.cancelled:
                    return {"ok": False}
                now = time.time()
                if history_log:
                    now = max(now, nextafter(history_log[-1]["ts"], inf))
                metadata = {"source": "learn", "conversation_id": session["chat"]}
                messages = []
                if text:
                    messages.append({
                        **metadata, "role": "user", "content": text,
                        "ts": now,
                        "input_mode": "voice" if voice else "text",
                    })
                    now = nextafter(now, inf)
                parts = reply.bubbles(state["settings"]["target"])
                if reply.opens_task:
                    state["task"] = reply.practice
                    state.setdefault("task_kind", "reply")
                if reply.outcome == "success":
                    state["completed"] += 1
                for part, language in parts:
                    messages.append({**metadata, "role": "assistant", "ts": now,
                                     "content": part, "language": language})
                    now = nextafter(now, inf)
                state["turn_number"] = state.get("turn_number", 0) + 1
                history_changed, awards = store.append_learning(
                    session["chat"], messages, state, outcome=reply.outcome,
                )
                # Ephemeral: reloading a saved chat starts with an empty notification list.
                session["unlocks"].extend(
                    {"id": key, "name": CATALOGUE[key].name, "reason": CATALOGUE[key].requirement}
                    for key in awards
                )
                assistant.set_learning_phrases(session["id"], learning_phrases(state))
                history_log.extend(messages)
                for event in messages:
                    broadcast_event({
                        **event, "revision": conversation_revision,
                        **({"conversation_history_changed": True}
                           if history_changed and event["role"] == "user" else {}),
                    })
                broadcast_event({"role": "exclusive_changed"})
                sat = learning_satellite(session)
            speak_turn(session, turn, sat, parts, state["settings"])
            return {"ok": not turn.cancelled}
        finally:
            with history_lock:
                if active_learning is session:
                    session["turn"] = None
                    if not start_pending_learning_voice(session):
                        sat = learning_satellite(session)
                        seconds = max(0, sat.last_turn_end - time.monotonic()) if sat else 0
                        arm_learning_idle(session, seconds)
                        broadcast_event({"role": "exclusive_changed"})

    def supports_lesson(settings):
        # Saved lessons can outlive a change of model stack. Resume by text
        # rather than losing the task or speaking in the wrong language.
        return {settings["primary"], settings["target"]}.issubset(voice_languages(context.assistant))

    def learning_voice_available(settings):
        assistant = context.assistant
        return getattr(assistant, "asr_pipe", None) is not None and (
            supports_lesson(settings) and assistant.audio_capture.mic_globally_enabled
        )

    @app.post("/exclusive/end")
    def end_exclusive(req: ExclusiveEnd) -> dict:
        require_ready()
        if not context.dashboard_password_hash:
            raise HTTPException(status_code=403, detail="Set a dashboard password to end another client's session.")
        with history_lock:
            owner = exclusive_owner()
            if not owner or owner[2] != req.session:
                raise HTTPException(status_code=409, detail="That exclusive session has already changed.")
            if owner[0] == "learn":
                return {"ok": stop_learning(req.session)}
            result = update_satellite_mode(owner[4], False, expected_token=owner[2])
            if not result["ok"]:
                raise HTTPException(status_code=409, detail=result["message"])
            return result

    @app.post("/conversations")
    def save_conversation(request: Request) -> dict:
        require_ready()
        with manage_conversation(), history_lock:
            guard_chat(request)
            if not conversation_storage_healthy:
                raise HTTPException(status_code=503, detail="The active conversation could not be fully persisted")
            try:
                saved = store.save(assistant_context())
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
            broadcast_event({"role": "conversation_history_changed"})
            return saved

    @app.get("/conversations")
    def list_conversations(offset: int = Query(0, ge=0)) -> dict:
        require_ready()
        return store.list(offset=offset)

    @app.get("/conversations/status")
    def conversation_status() -> dict:
        require_ready()
        return {"persisted": conversation_storage_healthy}

    @app.post("/conversations/search")
    def search_conversations(req: ConversationSearchRequest) -> dict:
        require_ready()
        query = req.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="Search query is empty")
        try:
            return store.list(offset=req.offset, query=query)
        except Exception as error:
            logger.exception("Conversation semantic search failed")
            raise HTTPException(status_code=503, detail="Conversation search is unavailable") from error

    @app.post("/conversations/{identifier}/load")
    def load_conversation(identifier: str, req: ConversationLoadRequest, request: Request) -> dict:
        nonlocal reopened_at
        require_ready()
        with manage_conversation(), history_lock:
            guard_chat(request)
            learning = store.learning(identifier)
            resume_learning = learn_enabled and learning is not None
            if resume_learning and active_learning and active_learning["chat"] == identifier:
                return {"ok": True, "revision": conversation_revision, "saved": None}
            if not resume_learning and req.current == "archive" and identifier == active_chat_id and store.title_info(identifier) is not None:
                reopened_at = time.time()
                return {"ok": True, "revision": conversation_revision, "saved": None}
            preserve_current = req.current != "clear"
            if preserve_current and not conversation_storage_healthy:
                raise HTTPException(status_code=503, detail="The active conversation could not be fully persisted")
            if resume_learning and active_learning:
                stop_learning()
            reservation = reserve_learning(request) if resume_learning else None
            try:
                loaded = store.load(identifier, save_context=assistant_context() if preserve_current else None,
                                    archive=req.current == "archive")
            except Exception as error:
                if reservation:
                    context.assistant.release_learning(reservation[0])
                if isinstance(error, ValueError):
                    raise HTTPException(status_code=400, detail=str(error)) from error
                raise
            if loaded is None:
                if reservation:
                    context.assistant.release_learning(reservation[0])
                raise HTTPException(status_code=404, detail="Conversation not found")
            if not preserve_current:
                pending_titles.pop(active_chat_id, None)
            events, saved, snapshot = loaded
            stop_learning()
            clear_voice_context()
            history_log[:] = events
            if learning:
                apply_context([], [])
            else:
                apply_context(events, saved, restore_satellites=True)
            change = conversation_changed("conversation_loaded")
            if reservation:
                activate_learning(*reservation)
            return {**(change if req.current == "archive" else {"ok": True}), "saved": snapshot}

    @app.delete("/conversations/{identifier}")
    def delete_conversation(identifier: str, request: Request) -> dict:
        require_ready()

        def delete_saved():
            if not store.delete(identifier):
                raise HTTPException(status_code=404, detail="Conversation not found")
            pending_titles.pop(identifier, None)
            broadcast_event({"role": "conversation_history_changed"})
            return {"ok": True}

        with history_lock:
            guard_chat(request)
            if identifier != active_chat_id:
                return delete_saved()
        with manage_conversation(), history_lock:
            guard_chat(request)
            if identifier != active_chat_id:
                return delete_saved()
            store.delete(identifier)
            stop_learning()
            pending_titles.pop(identifier, None)
            clear_chat()
            return conversation_changed("reset")

    @app.get("/ready")
    def ready() -> JSONResponse:
        """Liveness probe: serving setup/loading is healthy even before READY."""
        return JSONResponse({"ready": True})

    @app.get("/status")
    def get_status(request: Request) -> JSONResponse:
        payload = lifecycle.snapshot()
        payload["server_instance_id"] = _SERVER_INSTANCE_ID
        payload["auth_enabled"] = bool(context.dashboard_password_hash)
        cfg = _read_config_cached(context.config_path)
        general = cfg.get("general") or {}
        cert = general.get("dashboard_ssl_certfile")
        key = general.get("dashboard_ssl_keyfile")
        if cert and key and Path(cert).is_file() and Path(key).is_file():
            payload["dashboard_url"] = f"{request.url.scheme}://{request.url.netloc}"
        if context.downloader is not None and context.downloader.active:
            payload["download"] = context.downloader.snapshot()
        if context.assistant is None or not lifecycle.is_ready():
            payload.update({
                "state": "idle", "mic_enabled": False, "last_utterance": "", "last_response": "",
                "log": LOG_BUFFER.tail(),
            })
            return JSONResponse(payload)
        last_utterance = ""
        last_response = ""
        with history_lock:
            chat_id = active_chat_id
            owner = exclusive_owner()
            own_exclusive = bool(owner and owner[1] and owner[1] == browser_tab(request))
            learning = store.learning(chat_id) if active_is_learning else None
            if learning:
                learning["session"] = owner[2] if own_exclusive and owner[0] == "learn" else None
                learning["voice"] = learn_enabled and learning_voice_available(learning["settings"])
                if learning["voice"]:
                    # An explicit explanation may use a third, text-only language.
                    learning["replay_languages"] = sorted(SPEECH_BACKENDS[context.assistant._tts_backend])
                if learn_enabled and (not owner or own_exclusive):
                    settings = learning["settings"]
                    learning["stickers"] = store.stickers(
                        settings["target"], level=settings["level"], voice=learning["voice"],
                        scenario=learning.get("scenario"),
                    )
                if learning["session"]:
                    learning["unlocks"] = active_learning["unlocks"].copy()
                    learning["busy"] = bool(active_learning["turn"])
                    learning["notice"] = active_learning["notice"]
            for event in reversed(history_log):
                role = event.get("role")
                if role == "user" and not last_utterance:
                    last_utterance = event.get("content", "")
                elif role == "assistant" and not last_response:
                    last_response = event.get("content", "")
                if last_utterance and last_response:
                    break
        owner_id = context.assistant._turn_arbiter.owner
        owner_sat = context.assistant.satellites.get(owner_id) if owner_id else None
        location = getattr(context.assistant, "endpoint_location", None)
        cascade = getattr(context.assistant, "model_cascade", None)
        payload.update({
            "state": context.assistant.get_state(),
            "mic_enabled": context.assistant.audio_capture.mic_globally_enabled,
            "last_utterance": last_utterance,
            "last_response": last_response,
            "remote_llm": location == "external",
            "lan_llm": location == "lan",
            "endpoint_configured": (cascade.remote is not None if cascade is not None
                                    else getattr(context.assistant, "llm_backend", None) == "openai"),
            "model_cascade": cascade.status() if cascade is not None else [],
            "image_attachments": getattr(context.assistant, "supports_image_attachments", False) is True,
            "llm_unreachable": getattr(context.assistant, "remote_llm_unreachable", False) is True,
            "satellite_count": sum(1 for sid in context.assistant.satellites if sid != "dashboard-text"),
            "active_owner_id": owner_id,
            "active_owner_label": (owner_sat.label or owner_sat.ha_area_name) if owner_sat is not None else None,
            "last_turn_stats": context.assistant._last_turn_stats,
            "wakeword": {
                **getattr(context.assistant, "wakeword_metrics", {"status": "asr"}),
                **getattr(context.assistant.audio_capture, "wakeword_metrics", {}),
            },
            "asr_queue": (
                metrics
                if isinstance(metrics := getattr(context.assistant.audio_capture, "asr_queue_metrics", {}), dict)
                else {}
            ),
            "conversation_id": chat_id,
            "thinking_job": context.assistant.active_thinking_task(chat_id),
            "learn_enabled": learn_enabled,
            "learning_languages": LANGUAGES if learn_enabled or learning else {},
            "learning_voice_languages": voice_languages(context.assistant) if learn_enabled else [],
            "learning_tts_supported": getattr(context.assistant, "_tts_backend", None) in SPEECH_BACKENDS,
            "learning": learning,
            "exclusive": (
                {"mode": owner[0], "own": own_exclusive, "label": owner[3],
                 "session": owner[2] if own_exclusive or context.dashboard_password_hash else None,
                 "can_end": bool(context.dashboard_password_hash)}
                if owner else None
            ),
        })
        return JSONResponse(payload)

    @app.post("/speak")
    def speak(req: SpeakRequest) -> dict:
        require_ready()
        text = (req.text or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="empty text")
        if not _start_proactive(text):
            raise HTTPException(status_code=429, detail="too many pending speech requests")
        return {"ok": True}

    @app.post("/replay")
    def replay(req: ReplayRequest, request: Request) -> dict:
        require_ready()
        guard_chat(request)
        if active_is_learning:
            raise HTTPException(status_code=409, detail="Replay is unavailable in a learning chat.")
        text = (req.text or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="empty text")
        if not req.satellite_id.strip():
            raise HTTPException(status_code=400, detail="empty satellite id")
        if not _start_proactive(text=text, emit_event=False, satellite_id=req.satellite_id):
            raise HTTPException(status_code=429, detail="too many pending speech requests")
        return {"ok": True}

    @app.post("/mic")
    def set_mic(req: MicRequest) -> dict:
        # HA's mic switch is global, unlike per-satellite half-duplex muting.
        require_ready()
        context.assistant.audio_capture.mic_globally_enabled = req.enabled
        return {"ok": True, "mic_enabled": req.enabled}

    @app.post("/thinking/run")
    def run_thinking_task(req: ThinkingTaskRequest, request: Request) -> dict:
        require_ready()
        if not conversation_gate.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Wait for the current turn to finish")
        token = current_conversation_id.set(active_chat_id)
        try:
            guard_chat(request)
            if active_is_learning:
                raise HTTPException(status_code=409, detail="Thinking jobs are unavailable in a learning chat.")
            return context.assistant.run_thinking_task(req.task)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        finally:
            current_conversation_id.reset(token)
            conversation_gate.release()

    def current_chat_job(job_id: str) -> dict:
        status = context.assistant.thinking_task_status(job_id)
        if not isinstance(status, dict) or status.get("origin_conversation_id") != active_chat_id:
            raise HTTPException(status_code=404, detail="thinking job not found")
        return status

    @app.get("/thinking/{job_id}")
    def thinking_task_status(job_id: str) -> dict:
        require_ready()
        with history_lock:
            return current_chat_job(job_id)

    @app.post("/thinking/{job_id}/cancel")
    def cancel_thinking_task(job_id: str) -> dict:
        require_ready()
        with history_lock:
            current_chat_job(job_id)
            chat_id = active_chat_id
        # Cancellation publishes a turn event, so do not hold history_lock.
        if not context.assistant.cancel_thinking_task(job_id):
            raise HTTPException(status_code=404, detail="thinking job not found or already finished")
        status = context.assistant.thinking_task_status(job_id)
        return {"ok": True, "job": status} if chat_id == active_chat_id else {"ok": True}

    @app.post("/stop")
    def stop_turn(request: Request, req: StopRequest = StopRequest()) -> dict:  # noqa: B008
        # No body defaults to the current turn owner, for silent stand-down.
        require_ready()
        guard_chat(request)
        context.assistant.request_stop(req.satellite_id)
        return {"ok": True}

    @app.get("/satellites")
    def satellites() -> dict:
        require_ready()
        owner_id = context.assistant.conversation_owner_id
        items = []
        for satellite_id, session in context.assistant.satellites.items():
            if satellite_id == "dashboard-text":
                continue
            transport = "native" if session.device_id else "browser"
            state = "speaking" if session.tts_active.is_set() else "thinking" if session.active_session else "idle"
            items.append({
                "id": satellite_id,
                "label": session.label or session.ha_area_name or "This browser",
                "area": session.ha_area_name or "",
                "transport": transport,
                "device_id": session.device_id or "",
                "device_info": session.device_info,
                "connected_at": session.connected_at,
                "half_duplex": context.assistant.barge_in != "wakeword" and not session.conversation_mode,
                "conversation_mode": session.conversation_mode,
                "conversation_owner": satellite_id == owner_id,
                "muted": session.user_muted,
                "state": state,
                "server_vad": session.server_vad,
            })
        items.sort(key=lambda item: (not item["conversation_owner"], item["label"].lower()))
        return {"satellites": items, "conversation_owner_id": owner_id}

    @app.post("/satellites/{satellite_id}/conversation-mode")
    def set_satellite_conversation_mode(satellite_id: str, req: SatelliteSettingRequest, request: Request) -> dict:
        require_ready()
        owner = exclusive_owner()
        if owner and owner[0] == "learn":
            raise HTTPException(status_code=409, detail="Learn mode is active.")
        guard_chat(request)
        tab = browser_tab(request)
        return update_satellite_mode(satellite_id, req.enabled, **({"browser_tab": tab} if tab else {}))

    def update_satellite_mode(satellite_id, enabled, **kwargs):
        ok, message = context.assistant.set_satellite_conversation_mode(satellite_id, enabled, **kwargs)
        session = context.assistant.satellites.get(satellite_id)
        active = bool(session and session.conversation_mode)
        context.assistant.send_satellite_control(satellite_id, {
            "type": "conversation_mode.changed",
            "enabled": active,
            "owner": active and context.assistant.conversation_owner_id == satellite_id,
            "message": message,
        })
        return {"ok": ok, "enabled": active, "message": message}

    @app.post("/satellites/{satellite_id}/mute")
    def set_satellite_mute(satellite_id: str, req: SatelliteSettingRequest, request: Request) -> dict:
        require_ready()
        guard_chat(request)
        ok, message = context.assistant.set_satellite_user_muted(satellite_id, req.enabled)
        return {"ok": ok, "muted": req.enabled if ok else False, "message": message}

    @app.post("/chat")
    async def chat(request: Request) -> dict:
        require_ready()
        if not conversation_gate.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Wait for the current turn to finish")
        try:
            guard_chat(request)
            if active_is_learning:
                raise HTTPException(status_code=409, detail="Use the learning session or open another chat.")
            has_image = request.headers.get("content-type", "").split(";", 1)[0].lower() == "multipart/form-data"
            try:
                if has_image:
                    if getattr(context.assistant, "supports_image_attachments", False) is not True:
                        raise HTTPException(status_code=422, detail="Image attachments are unavailable for the active model.")
                    fields, filename, data = await read_image_form(request)
                    req = ChatRequest.model_validate(fields)
                else:
                    req = ChatRequest.model_validate(await request.json())
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="Invalid chat request.") from exc
            except ClientDisconnect:
                return {"answer": ""}
            if req.conversation_revision is not None and req.conversation_revision != conversation_revision:
                raise HTTPException(status_code=409, detail="The active chat changed. Check it before sending again.")
            if not has_image:
                return await run_in_threadpool(_handle_chat, req)
            if not req.text.strip() or len(req.text) > 8000:
                raise HTTPException(status_code=422, detail="Include a question of up to 8000 characters with the image.")
            image = await run_in_threadpool(prepare_chat_image, filename, data)
            del data
            if await request.is_disconnected():
                return {"answer": ""}
            return await run_in_threadpool(_handle_image_chat, req.text, image)
        finally:
            conversation_gate.release()

    def _handle_image_chat(text, image):
        from core.slm import ContextExhaustedError, RemoteUnreachable

        try:
            return {"answer": context.assistant.handle_text_turn(text, image=image)}
        except ImageTurnBusy as exc:
            raise HTTPException(status_code=409, detail="Wait for the current turn to finish.") from exc
        except ContextExhaustedError as exc:
            raise HTTPException(status_code=422, detail="The image and question exceed the model’s context.") from exc
        except BadRequestError as exc:
            raise HTTPException(status_code=422, detail="The model rejected the image. Check that it supports image input.") from exc
        except RemoteUnreachable as exc:
            raise HTTPException(status_code=502, detail="The model could not analyze the image. Try again.") from exc

    def _handle_chat(req: ChatRequest) -> dict:
        # Room selection belongs to this browser request, not the shared
        # dashboard-text session or whichever voice satellite happens to be live.
        ha_area = (req.ha_area or "").strip()
        if ha_area:
            from tools import ha_client

            areas = {area["id"]: area["name"] for area in ha_client.list_areas()}
            if ha_area not in areas:
                raise HTTPException(status_code=400, detail=(
                    "I couldn't verify this browser's selected room. "
                    "Please select the room again; no command was sent."
                ))
            answer = context.assistant.handle_text_turn(req.text, ha_area=ha_area)
        else:
            answer = context.assistant.handle_text_turn(req.text)
        return {"answer": answer}

    @app.get("/media-artwork/{entity_id}")
    def media_artwork(entity_id: str) -> Response:
        """Proxy a player's current artwork through the authenticated dashboard."""
        require_ready()
        if not re.fullmatch(r"media_player\.[A-Za-z0-9_]+", entity_id):
            raise HTTPException(status_code=404, detail="media player not found")
        import tools.ha_client as ha

        if not ha.HA_TOKEN or entity_id in ha._DENIED_ENTITIES:
            raise HTTPException(status_code=404, detail="media player not found")
        try:
            response = ha._get(f"/api/media_player_proxy/{entity_id}")
            response.raise_for_status()
        except requests.RequestException:
            raise HTTPException(status_code=404, detail="artwork unavailable") from None
        content_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
        if not content_type.startswith("image/") or len(response.content) > 5_000_000:
            raise HTTPException(status_code=404, detail="artwork unavailable")
        return Response(content=response.content, media_type=content_type, headers={"Cache-Control": "no-cache"})

    @app.get("/facts")
    def facts_list() -> JSONResponse:
        require_ready()
        from tools.notes import list_facts

        return JSONResponse({"facts": list_facts()})

    @app.post("/facts")
    def facts_add(req: FactRequest) -> JSONResponse:
        require_ready()
        from tools.notes import list_facts, remember_fact

        text = (req.text or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="empty fact")
        remember_fact(text)
        return JSONResponse({"facts": list_facts()})

    @app.put("/facts/{idx}")
    def facts_update(idx: int, req: FactRequest) -> JSONResponse:
        require_ready()
        from tools.notes import list_facts, update_fact

        text = (req.text or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="empty fact")
        if not update_fact(idx, text):
            raise HTTPException(status_code=404, detail="fact not found")
        return JSONResponse({"facts": list_facts()})

    @app.delete("/facts/{idx}")
    def facts_delete(idx: int) -> JSONResponse:
        require_ready()
        from tools.notes import delete_fact, list_facts

        if not delete_fact(idx):
            raise HTTPException(status_code=404, detail="fact not found")
        return JSONResponse({"facts": list_facts()})

    @app.get("/entities")
    def entities_list() -> JSONResponse:
        require_ready()
        from tools._config import config

        if "home_assistant" not in config:
            return JSONResponse({"available": False, "entities": []})
        from tools import home_assistant as ha

        return JSONResponse({"available": True, "entities": ha.list_entities()})

    @app.post("/entities")
    def entities_set(req: EntityDenyRequest) -> JSONResponse:
        require_ready()
        from tools._config import config

        if "home_assistant" not in config:
            raise HTTPException(status_code=404, detail="Home Assistant not configured")
        from tools import home_assistant as ha

        entity_id = (req.entity_id or "").strip()
        if not entity_id:
            raise HTTPException(status_code=400, detail="empty entity_id")
        ha.set_entity_denied(entity_id, req.denied)
        return JSONResponse({"available": True, "entities": ha.list_entities()})

    @app.post("/entities/refresh")
    def entities_refresh() -> JSONResponse:
        require_ready()
        from tools._config import config

        if "home_assistant" not in config:
            raise HTTPException(status_code=404, detail="Home Assistant not configured")
        from tools import ha_client

        if not ha_client.refresh_entities():
            raise HTTPException(status_code=502, detail="Could not refresh Home Assistant entities")
        return JSONResponse({"available": True, "entities": ha_client.list_entities()})

    @app.post("/entities/bulk")
    def entities_set_bulk(req: EntitiesDenyRequest) -> JSONResponse:
        require_ready()
        from tools._config import config

        if "home_assistant" not in config:
            raise HTTPException(status_code=404, detail="Home Assistant not configured")
        from tools import home_assistant as ha

        entity_ids = {entity_id.strip() for entity_id in req.entity_ids}
        known_ids = {entity["entity_id"] for entity in ha.list_entities()}
        if not entity_ids or "" in entity_ids or not entity_ids <= known_ids:
            raise HTTPException(status_code=400, detail="unknown or empty entity_id")
        ha.set_entities_denied(list(entity_ids), req.denied)
        return JSONResponse({"available": True, "entities": ha.list_entities()})

    @app.get("/ha/areas")
    def ha_areas() -> JSONResponse:
        require_ready()
        from tools._config import config

        if "home_assistant" not in config:
            return JSONResponse({"available": False, "areas": []})
        from tools import home_assistant as ha

        return JSONResponse({"available": True, "areas": ha.list_areas()})

    @app.get("/stream")
    async def stream(request: Request, state: bool = False, tab: str = "") -> StreamingResponse:
        q: queue.Queue = queue.Queue(maxsize=SSE_SUBSCRIBER_QUEUE_SIZE)
        tab = tab if re.fullmatch(r"[0-9a-f]{32}", tab) else ""
        with subscribers_lock:
            subscribers.append(q)
            if tab:
                browser_streams[tab] = browser_streams.get(tab, 0) + 1

        async def gen():
            try:
                # Flush a first chunk even when there are no chat events yet.
                yield ": connected\n\n"
                next_keepalive = time.monotonic() + SUBSCRIBER_IDLE_KEEPALIVE_S
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = q.get_nowait()
                    except queue.Empty:
                        now = time.monotonic()
                        if now >= next_keepalive:
                            yield ": keepalive\n\n"
                            next_keepalive = now + SUBSCRIBER_IDLE_KEEPALIVE_S
                        await asyncio.sleep(0.1)
                        continue
                    if not state:
                        if event.get("role") in {"conversation_history_changed", "exclusive_changed"}:
                            continue
                        event = {key: value for key, value in event.items() if key != "revision"}
                    yield f"data: {json.dumps(event)}\n\n"
            finally:
                with subscribers_lock:
                    if q in subscribers:
                        subscribers.remove(q)
                    if tab:
                        count = browser_streams[tab] - 1
                        if count:
                            browser_streams[tab] = count
                        else:
                            browser_streams.pop(tab)
                if tab and not count:
                    stop_learning(tab=tab)

        return StreamingResponse(
            gen(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
