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
from core.satellite_context import current_conversation_id, current_user_identity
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
#document-speak {{ right: 58px; }} #document-speak.speaking {{ color: #c44; }}
#document-editor {{ box-sizing: border-box; width: 100%; min-height: 75vh; resize: vertical; border: 1px solid #8885; border-radius: 8px; padding: 16px; background: transparent; color: inherit; font: .95rem/1.6 ui-monospace, monospace; }}
#document-error {{ color: #c44; font-size: .9rem; }}
@media (prefers-color-scheme: dark) {{ body {{ background: #121a16; color: #e5eee8; }} pre, code {{ background: #202b25; }} blockquote {{ color: #b7c6bd; }} th, td {{ border-color: #3b4b42; }} a {{ color: #62c9af; }} }}
</style><script type="module" src="/static/js/document-viewer.js"></script></head><body>
<button class="document-action" id="document-speak" type="button" aria-label="Read document aloud" title="Read document aloud">
<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M11 5 6 9H3v6h3l5 4V5Z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M18.6 5.4a9.5 9.5 0 0 1 0 13.2"/></svg></button>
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
    # Read-aloud from a document should not dump the whole text into the
    # conversation; callers that want the transcript keep the default.
    emit: bool = True
    # Single-speaker targeting, like /replay: the read-aloud client connects
    # a playback satellite and names it. Omitted keeps the legacy
    # household-wide broadcast.
    satellite_id: Optional[str] = Field(default=None, min_length=1, max_length=256)


class ReplayRequest(SpeakRequest):
    satellite_id: str = Field(min_length=1, max_length=256)


class MicRequest(BaseModel):
    enabled: bool


class StopRequest(BaseModel):
    # Defaults to the active turn owner when omitted.
    satellite_id: Optional[str] = None


class FactRequest(BaseModel):
    text: str


class FactImportRequest(BaseModel):
    """Bounded Markdown paste for the one-time facts import."""
    markdown: str
    confirmed: list[int] = []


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


class _ChatSession:
    """One person's live conversation state.

    A single-user installation has exactly one session (``key is None``)
    backed by the legacy shared database. In household mode every profile
    resolves (lazily) to its own session: a private conversation store,
    transcript mirror, SSE subscribers and learning slot — so two people
    can never read, search, broadcast or overwrite each other's history.
    """

    def __init__(self, key, store):
        self.key = key  # user_id, or None for the shared/guest session
        self.store = store
        self.history_log, self.restored_context = store.active()
        self.active_chat_id = store.chat_id()
        self.active_is_learning = store.learning(self.active_chat_id) is not None
        self.conversation_revision = 0
        self.history_lock = threading.RLock()
        self.pending_titles: dict = {}
        self.title_worker_running = False
        self.subscribers: list = []
        self.browser_streams: dict = {}
        self.startup_greeting_seeded = bool(self.history_log)
        self.conversation_storage_healthy = True
        self.active_learning = None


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

    # One chat session per person. The shared session (key None) keeps the
    # legacy single-user store and doubles as the guest fallback in household
    # mode; per-profile sessions are created lazily on first use. Identity is
    # resolved server-side (dashboard middleware or the turn worker) — never
    # from prompts, tool arguments or client headers.
    _sessions: dict = {}
    _sessions_lock = threading.Lock()

    def _shared_db_path() -> str:
        """Conversation database for the key-None (general household) session.

        Always the shared database beside config.yml — the same store a
        single-user install uses. In household mode unidentified context
        (no PIN session, unmatched voice) falls back to it, so enabling
        profiles never partitions the household's own chat history away
        from guests; it only adds per-profile databases on top.
        """
        return os.environ.get(
            "FULLOCH_CONVERSATION_DB",
            str(Path(context.config_path).parent / "conversations.sqlite3"),
        )

    def _session_for(key) -> _ChatSession:
        with _sessions_lock:
            session = _sessions.get(key)
            if session is None:
                if key is None:
                    store = ConversationStore(_shared_db_path())
                else:
                    from .household import user_db_path

                    store = ConversationStore(user_db_path(key))
                session = _ChatSession(key, store)
                _sessions[key] = session
            return session

    def current_session() -> _ChatSession:
        """The session for the identity bound to this request or turn."""
        identity = current_user_identity.get()
        return _session_for(identity.user_id if identity is not None else None)

    def _session_with_learning(session_id: str):
        """Find the session owning a learning reservation.

        Learning turns arrive from satellite threads, which carry no request
        identity; the reservation id itself is the lookup key.
        """
        with _sessions_lock:
            sessions = list(_sessions.values())
        return next(
            (s for s in sessions if s.active_learning and s.active_learning["id"] == session_id),
            None,
        )

    conversation_gate = threading.Lock()
    subscribers_lock = threading.Lock()
    proactive_slots = threading.BoundedSemaphore(PROACTIVE_REQUEST_LIMIT)
    learn_enabled = False

    # Eagerly open the legacy store so schema errors surface at startup and
    # first-run setup can attach history to the shared session.
    _session_for(None)

    # Assistant history views that follow the bound identity in household
    # mode (per-owner buckets) and the shared lists otherwise. Tests and
    # lightweight hosts may attach a stub assistant; fall back gracefully.
    def _dashboard_history(assistant):
        view = getattr(assistant, "dashboard_history", None)
        if callable(view):
            return view()
        history = getattr(assistant, "_history", None)
        return history if isinstance(history, list) else []

    def _satellite_histories_view(assistant):
        view = getattr(assistant, "satellite_histories", None)
        if callable(view):
            return view()
        histories = getattr(assistant, "_satellite_histories", None)
        return histories if isinstance(histories, dict) else {}

    def browser_tab(request):
        tab = request.headers.get("x-fulloch-tab", "")
        return tab if re.fullmatch(r"[0-9a-f]{32}", tab) else None

    def exclusive_owner():
        session = current_session()
        learning = session.active_learning
        if learning:
            return ("learn", learning["tab"], learning["id"], "Dashboard browser", None)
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

    def stop_learning(session_id=None, *, tab=None, s=None):
        s = s if s is not None else current_session()
        with s.history_lock:
            session = s.active_learning
            if not session or (session_id and session["id"] != session_id) or (tab and session["tab"] != tab):
                return False
            s.active_learning = None
            if session["turn"]:
                session["turn"].stop()
            if session["timer"]:
                session["timer"].cancel()
            context.assistant.release_learning(session["id"])
            broadcast_event({"role": "exclusive_changed"})
            return True

    def end_learning_for_user(user_id):
        """Teardown hook installed on the context for the profile routes.

        Locking or switching a profile must not leave that person's lesson
        running — or still writable — under the new session: the reservation
        is released here, so later practice turns (HTTP or satellite) find no
        active lesson and are refused.
        """
        if not user_id:
            return
        with _sessions_lock:
            session = _sessions.get(user_id)
        if session is None:
            return
        with session.history_lock:
            stop_learning(s=session)

    context.end_learning_for_user = end_learning_for_user

    def arm_learning_idle(s, session, playback_seconds=0):
        if session["timer"]:
            session["timer"].cancel()

        def expire():
            with s.history_lock:
                if s.active_learning is session and session["timer"] is timer and not session["turn"]:
                    stop_learning(session["id"], s=s)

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

    def activate_learning(s, session_id, tab):
        s.active_learning = {
            "id": session_id, "tab": tab, "chat": s.active_chat_id, "timer": None, "turn": None,
            "pending": None, "notice": "", "unlocks": [],
        }
        arm_learning_idle(s, s.active_learning)
        assistant = context.assistant
        state = s.store.learning(s.active_chat_id)
        assistant.set_learning_phrases(session_id, learning_phrases(state))
        settings = state["settings"]
        if getattr(assistant, "_tts_backend", None) == "pocket-tts-pytorch" and supports_lesson(settings):
            try:
                assistant._tts_module.prepare_languages(settings["primary"], settings["target"])
            except OSError:
                logger.exception("Could not prepare Pocket TTS lesson languages")
        broadcast_event({"role": "exclusive_changed"})

    def assistant_context(s):
        assistant = context.assistant
        history = _dashboard_history(assistant)
        satellite_histories = _satellite_histories_view(assistant)
        visible_satellites = {event.get("satellite_id") for event in s.history_log if event.get("source") == "voice"}
        return {
            "dashboard": list(history[-50:]) if isinstance(history, list) else [],
            "satellites": {key: list(value[-50:]) for key, value in satellite_histories.items()
                           if isinstance(key, str) and key in visible_satellites and isinstance(value, list)}
            if isinstance(satellite_histories, dict) else {},
        }

    def apply_context(events, saved, *, restore_satellites=False):
        assistant = context.assistant
        history = _dashboard_history(assistant)
        if not isinstance(history, list):
            return
        dashboard = saved.get("dashboard", []) if isinstance(saved, dict) else saved
        if not dashboard:
            dashboard = [{"role": event["role"], "content": event["content"]}
                         for event in events if event.get("role") in {"user", "assistant"}
                         and event.get("source") == "text" and isinstance(event.get("content"), str)]
        history[:] = dashboard[-50:]
        if restore_satellites and isinstance(saved, dict):
            satellite_histories = _satellite_histories_view(assistant)
            if isinstance(satellite_histories, dict):
                restored_at = getattr(assistant, "_restored_voice_context", None)
                if not isinstance(restored_at, dict):
                    restored_at = {}
                for satellite_id, entries in saved.get("satellites", {}).items():
                    if isinstance(satellite_id, str) and isinstance(entries, list):
                        satellite_histories[satellite_id] = entries[-50:]
                        restored_at[satellite_id] = time.monotonic()
                assistant._restored_voice_context = restored_at
        if hasattr(assistant, "_laya_context"):
            assistant._laya_context = None

    def clear_voice_context():
        assistant = context.assistant
        clear = getattr(assistant, "clear_owner_voice_context", None)
        if callable(clear):
            # The assistant clears the bound identity's satellite histories,
            # restore markers and Laya context itself.
            clear()
        else:
            histories = getattr(assistant, "_satellite_histories", None)
            if isinstance(histories, dict):
                histories.clear()
            restored = getattr(assistant, "_restored_voice_context", None)
            if isinstance(restored, dict):
                restored.clear()
        for satellite in getattr(assistant, "satellites", {}).values():
            satellite.fastpath_light_context = None
            satellite.pending_light_clarification = None
        if hasattr(assistant, "_startup_greeting_response"):
            assistant._startup_greeting_response = None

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

    def broadcast_event(event: dict, session=None) -> None:
        """Fan out one event to a session's subscribers, or to every session.

        Conversation events name their session so a household member never
        receives another person's transcript updates; app-level events
        (exclusive changes, satellite changes, setup) go to everyone.
        """
        with _sessions_lock:
            sessions = [session] if session is not None else list(_sessions.values())
        with subscribers_lock:
            for target in sessions:
                dead = []
                for q in target.subscribers:
                    try:
                        q.put_nowait(event)
                    except queue.Full:
                        dead.append(q)
                    except Exception:
                        dead.append(q)
                for q in dead:
                    target.subscribers.remove(q)

    # Share the fan-out with other route families (notifications, etc.).
    context.sse_broadcast = broadcast_event

    def generate_titles(s) -> None:
        # Runs on a background thread: the session is captured at enqueue
        # time because threads carry no request identity.
        while True:
            with s.history_lock:
                if not s.pending_titles:
                    s.title_worker_running = False
                    return
                chat_id = next(iter(s.pending_titles))
                request = s.pending_titles[chat_id]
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
                with s.history_lock:
                    if s.pending_titles.get(chat_id) is not request:
                        continue
                    if not any(char.isalnum() for char in title) or title.casefold() == NEW_CHAT_TITLE.casefold():
                        current_title, _ = s.store.title_info(chat_id) or (None, 0)
                        if current_title and current_title != NEW_CHAT_TITLE:
                            continue
                        title = " ".join(messages[0].split())[:80].rstrip()
                    if s.store.set_title(chat_id, title, message_chars):
                        broadcast_event({
                            "role": "conversation_title", "conversation_id": chat_id,
                            "title": title, "revision": s.conversation_revision,
                        }, s)
            except Exception:
                logger.exception("Could not save conversation title")
            finally:
                current_conversation_id.reset(token)
                with s.history_lock:
                    if s.pending_titles.get(chat_id) is request:
                        del s.pending_titles[chat_id]

    def queue_conversation_title(s) -> None:
        # Called with s.history_lock held, after the reply has been persisted.
        assistant = context.assistant
        if getattr(assistant, "llm_enabled", True) is False or not callable(
            getattr(assistant, "generate_conversation_title", None)
        ):
            return
        messages = [event["content"].strip() for event in s.history_log
                    if event.get("role") == "user" and event.get("source") in {"text", "voice"}
                    and isinstance(event.get("content"), str) and event["content"].strip()]
        message_chars = sum(map(len, messages))
        if not messages:
            return
        if s.active_chat_id in s.pending_titles:
            previous_chars = s.pending_titles[s.active_chat_id][0]
        else:
            previous_chars = (s.store.title_info(s.active_chat_id) or (None, 0))[1]
        if previous_chars and message_chars - previous_chars < CONVERSATION_TITLE_UPDATE_CHARS:
            return
        if len(messages) > 6:
            messages = messages[:1] + messages[-5:]
        s.pending_titles[s.active_chat_id] = (message_chars, [text[:240] for text in messages])
        if not s.title_worker_running:
            s.title_worker_running = True
            threading.Thread(target=generate_titles, args=(s,), name="conversation-title", daemon=True).start()

    def on_turn(event: dict) -> None:
        # Native lifecycle events have no chat role and aren't dashboard messages.
        if not event.get("role"):
            if event.get("type") == "satellites.changed":
                broadcast_event({"role": "exclusive_changed"})
            elif event.get("type") == "learn.transcript":
                on_learning_transcript(event)
            return
        # Dashboard turns run on a request thread (identity bound by the
        # middleware and copied into the threadpool); voice satellites carry
        # no identity until a confident match exists, so their events land in
        # the shared/guest session. Proactive speech rebinds the identity
        # inside its worker thread (see _start_proactive).
        s = current_session()
        with s.history_lock:
            chat_id = event.get("conversation_id")
            if event["role"] == "thinking" and not chat_id:
                return
            proactive_text = event["role"] == "assistant" and event.get("source") == "proactive"
            if chat_id and chat_id != s.active_chat_id:
                if proactive_text and s.store.title_info(chat_id) is None:
                    # The conversation it targeted is gone; keep the text in
                    # the active one instead of dropping it.
                    chat_id = None
                else:
                    try:
                        if s.store.append_archived(chat_id, event):
                            broadcast_event({"role": "conversation_history_changed"}, s)
                    except Exception:
                        logger.exception("Could not persist an event for an archived conversation")
                    return
            if (
                proactive_text and not chat_id
                and not s.active_is_learning and s.conversation_storage_healthy
            ):
                # An announcement must never land in a conversation the user
                # left the idle timeout ago: archive it and speak into a fresh
                # one, so the spoken answer has somewhere to go.
                last_request = last_user_request_ts(s)
                if last_request is not None:
                    idle_seconds = time.time() - last_request
                    if idle_seconds > CHAT_SESSION_TIMEOUT_S:
                        expire_idle_chat(s, idle_seconds)
            event = {**event, "conversation_id": s.active_chat_id}
            if s.active_is_learning:
                if proactive_text:
                    # Learning owns the voice, so the announcement cannot be
                    # spoken. Persist it as text — live and across reloads —
                    # so it is readable when the lesson ends.
                    try:
                        s.store.append_learning(s.active_chat_id, [event], s.store.learning(s.active_chat_id))
                    except Exception:
                        logger.exception("Could not persist proactive speech during a lesson")
                        s.conversation_storage_healthy = False
                    s.history_log.append(event)
                    broadcast_event({**event, "revision": s.conversation_revision}, s)
                return
            s.history_log.append(event)
            history_changed = False
            if event.get("role") != "reset":
                saved = assistant_context(s) if event.get("role") == "assistant" and event.get("source") in {"text", "voice"} else None
                try:
                    history_changed = s.store.append(event, saved)
                except Exception:
                    logger.exception("Could not persist the active conversation")
                    s.conversation_storage_healthy = False
            broadcast_event({
                **event, "revision": s.conversation_revision,
                **({"conversation_history_changed": True} if history_changed else {}),
            }, s)
            if not s.conversation_storage_healthy:
                broadcast_event({"role": "conversation_storage_error", "ts": time.time(),
                                 "revision": s.conversation_revision}, s)
            elif event["role"] == "assistant" and event.get("source") in {"text", "voice"}:
                queue_conversation_title(s)

    def conversation_changed(s, role):
        # Called with s.history_lock held, so no turn can be broadcast between
        # the transcript change and its notification.
        s.active_chat_id = s.store.chat_id()
        s.active_is_learning = s.store.learning(s.active_chat_id) is not None
        s.conversation_revision += 1
        s.startup_greeting_seeded = True
        s.conversation_storage_healthy = True
        broadcast_event({"role": role, "ts": time.time(), "revision": s.conversation_revision}, s)
        return {"ok": True, "revision": s.conversation_revision}

    def clear_chat(s):
        clear_voice_context()
        s.history_log.clear()
        apply_context([], [])

    def last_user_request_ts(s):
        """Timestamp of the newest real user query in the transcript, if any."""
        return next((
            event["ts"] for event in reversed(s.history_log)
            if event.get("role") == "user" and event.get("source") in {"text", "voice"}
            and not event.get("busy") and isinstance(event.get("ts"), (int, float))
        ), None)

    def expire_idle_chat(s, idle_seconds):
        """Archive an expired conversation and start a fresh one.

        Called with s.history_lock held. A conversation the user has not
        queried within CHAT_SESSION_TIMEOUT_S is over for new events — being
        open in a browser does not revive it, so neither satellite turns nor
        announcements may append to it.
        """
        try:
            s.store.start_new(assistant_context(s))
        except Exception:
            logger.exception("Could not archive idle conversation %s", s.active_chat_id)
            return False
        logger.info("Archived conversation %s after %.0fs of inactivity", s.active_chat_id, idle_seconds)
        clear_chat(s)
        conversation_changed(s, "reset")
        return True

    def begin_chat_turn() -> str:
        """Apply the idle timeout to turns without a pinned conversation."""
        s = current_session()
        with s.history_lock:
            if s.active_is_learning or not s.conversation_storage_healthy:
                return s.active_chat_id
            last_request = last_user_request_ts(s)
            if last_request is None:
                return s.active_chat_id
            idle_seconds = time.time() - last_request
            if idle_seconds <= CHAT_SESSION_TIMEOUT_S:
                return s.active_chat_id
            expire_idle_chat(s, idle_seconds)
            return s.active_chat_id

    def _start_proactive(*args, **kwargs) -> bool:
        """Bound pending speech work rather than growing request threads."""
        if not proactive_slots.acquire(blocking=False):
            return False
        # Carry the requester's identity into the worker thread so emitted
        # events persist to (and broadcast on) that person's session.
        identity = current_user_identity.get()

        def run() -> None:
            token = current_user_identity.set(identity) if identity is not None else None
            try:
                context.assistant.speak_proactive(*args, **kwargs)
            finally:
                if token is not None:
                    current_user_identity.reset(token)
                proactive_slots.release()

        threading.Thread(target=run, daemon=True, name="dashboard-proactive").start()
        return True

    def _seed_startup_greeting(assistant, s) -> None:
        greeting = getattr(assistant, "greeting_text", "").strip() if assistant else ""
        if not greeting:
            return
        with s.history_lock:
            if s.startup_greeting_seeded or s.active_is_learning:
                return
            s.startup_greeting_seeded = True
            on_turn({"role": "assistant", "content": greeting, "ts": time.time(), "source": "startup"})

    def chat_events(chat_id):
        s = current_session()
        with s.history_lock:
            return list(s.history_log) if chat_id == s.active_chat_id else s.store.events_for_chat(chat_id)

    def _attach_turn_listener(assistant) -> None:
        nonlocal learn_enabled
        try:
            config = read_config(context.config_path)
        except (OSError, YAMLError) as error:
            logger.warning("Could not read language learning configuration: %s", error)
            config = {}
        learning_config = config.get("language_learning") if isinstance(config, dict) else None
        learn_enabled = isinstance(learning_config, dict) and learning_config.get("enabled") is True
        # Resolve per turn: dashboard turns see the requester's session,
        # unidentified voice turns the shared one.
        assistant._chat_id_provider = lambda: current_session().active_chat_id
        assistant._chat_events_provider = chat_events
        assistant._chat_turn_start = begin_chat_turn
        shared = _session_for(None)
        if shared.history_log and not shared.active_is_learning:
            apply_context(shared.history_log, shared.restored_context, restore_satellites=True)
        assistant.register_turn_listener(on_turn)
        _seed_startup_greeting(assistant, shared)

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
        s = current_session()
        _seed_startup_greeting(context.assistant, s)
        with s.history_lock:
            if state:
                title_info = s.store.title_info(s.active_chat_id)
                return JSONResponse({
                    "events": [event for event in s.history_log if event.get("role") != "reset"],
                    "active_id": s.active_chat_id if title_info else None,
                    "conversation_id": s.active_chat_id,
                    "title": (title_info[0] or conversation_title(s.history_log)) if title_info else None,
                    "revision": s.conversation_revision,
                    "persisted": s.conversation_storage_healthy,
                })
            return JSONResponse(list(s.history_log))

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
        from core.relevance import relevance_floor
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
                query, allowed_files=set(documents), k=50, min_score=relevance_floor(),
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
        s = current_session()
        with manage_conversation(), s.history_lock:
            guard_chat(request)
            stop_learning(s=s)
            s.store.clear()
            s.pending_titles.pop(s.active_chat_id, None)
            clear_chat(s)
            # Keep the marker in the legacy /history response.
            s.history_log.append({"role": "reset", "ts": time.time()})
            conversation_changed(s, "reset")
        return {"ok": True}

    @app.post("/undo")
    def undo_last_turn(request: Request) -> dict:
        """Roll back the newest sent message together with the answer to it.

        Trims the last user turn and everything after it from the live
        transcript mirror, rebuilds the model's working context from what
        remains and persists both, so the re-ask starts clean. The undone
        message's text is returned so the client can load it back into the
        composer for editing. Device-side effects of any tool actions the
        undone turn ran are *not* reversed.
        """
        require_ready()
        s = current_session()
        with manage_conversation(), s.history_lock:
            guard_chat(request)
            if s.active_is_learning:
                raise HTTPException(status_code=409, detail="Stop the lesson before undoing a turn.")
            if not s.conversation_storage_healthy:
                raise HTTPException(status_code=503, detail="Conversation storage is unavailable; undo is disabled.")
            cut = next((index for index in range(len(s.history_log) - 1, -1, -1)
                        if s.history_log[index].get("role") == "user"), None)
            if cut is None:
                raise HTTPException(status_code=404, detail="There is nothing to undo.")
            content = s.history_log[cut].get("content")
            undone_text = content if isinstance(content, str) else ""
            # The working context is rebuilt from the trimmed transcript first
            # (the persisted copy mirrors it); a storage failure rolls the
            # in-memory trim back so nothing diverges half-done.
            kept = [event for event in s.history_log[:cut] if event.get("role") != "reset"]
            apply_context(kept, {})
            saved = assistant_context(s)
            try:
                result = s.store.replace_active(kept, saved)
            except Exception:
                logger.exception("Could not roll back the last turn")
                apply_context(s.history_log, {})
                s.conversation_storage_healthy = False
                raise HTTPException(status_code=503, detail="Could not roll back the last turn.") from None
            del s.history_log[cut:]
            s.pending_titles.pop(s.active_chat_id, None)
            if result["reset"]:
                # The undone turn was all this chat had: start a fresh one,
                # exactly like /reset.
                clear_chat(s)
                change = conversation_changed(s, "reset")
            else:
                change = conversation_changed(s, "conversation_loaded")
            # Hand the message back so the client can load it into the composer
            # for editing and re-sent.
            change["text"] = undone_text
            return change

    @app.post("/conversations/new")
    def new_conversation(request: Request) -> dict:
        require_ready()
        s = current_session()
        with manage_conversation(), s.history_lock:
            guard_chat(request)
            if not s.conversation_storage_healthy:
                raise HTTPException(status_code=503, detail="The active conversation could not be fully persisted")
            s.store.start_new(assistant_context(s))
            stop_learning(s=s)
            clear_chat(s)
            return conversation_changed(s, "reset")

    @app.get("/learn/stickers")
    def sticker_book(target: Language, request: Request) -> dict:
        require_ready()
        require_learn_enabled()
        s = current_session()
        with s.history_lock:
            guard_chat(request)
            return s.store.stickers(target, full=True)

    @app.post("/learn/goal")
    def sticker_goal(req: StickerGoal, request: Request) -> dict:
        require_ready()
        require_learn_enabled()
        s = current_session()
        with s.history_lock:
            guard_chat(request)
            try:
                s.store.set_sticker_goal(req.target, req.sticker)
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
            return {"ok": True}

    @app.get("/learn/sessions")
    def saved_lessons(request: Request, offset: int = Query(0, ge=0, le=2**63 - 1)) -> dict:
        require_ready()
        require_learn_enabled()
        s = current_session()
        with s.history_lock:
            guard_chat(request)
            return s.store.lessons(offset)

    @app.post("/learn/start")
    def start_learning(settings: LearningSettings, request: Request) -> dict:
        require_ready()
        require_learn_enabled()
        s = current_session()
        with manage_conversation(), s.history_lock:
            guard_chat(request)
            assistant = context.assistant
            available = voice_languages(assistant)
            if available and not {settings.primary, settings.target}.issubset(available):
                raise HTTPException(status_code=422, detail="Choose languages supported by the current speech models.")
            if not assistant.llm_enabled or getattr(assistant, "active_model", assistant.slm_model) is None:
                raise HTTPException(status_code=503, detail="Language practice needs an available AI model.")
            if not s.conversation_storage_healthy:
                raise HTTPException(status_code=503, detail="The active conversation could not be fully persisted.")
            reservation = reserve_learning(request)
            try:
                s.store.start_new(
                    assistant_context(s), title=f"{LANGUAGES[settings.target]} practice",
                    learning={"settings": settings.model_dump(exclude_none=True), "task": "",
                              "completed": 0, "turn_number": 0},
                )
            except Exception:
                assistant.release_learning(reservation[0])
                raise
            clear_chat(s)
            change = conversation_changed(s, "reset")
            activate_learning(s, *reservation)
            return {**change, "session": reservation[0]}

    @app.post("/learn/stop")
    def end_learning(req: ExclusiveEnd, request: Request) -> dict:
        tab = browser_tab(request)
        return {"ok": bool(tab and stop_learning(req.session, tab=tab))}

    @app.post("/learn/turn")
    def learning_turn(req: LearningTurn, request: Request) -> dict:
        require_ready()
        require_learn_enabled()
        s = current_session()
        with s.history_lock:
            session = s.active_learning
            if not session or session["tab"] != browser_tab(request) or session["id"] != req.session:
                raise HTTPException(status_code=409, detail="This learning session has ended or is open elsewhere.")
            text = (req.text or "").strip()
            work = begin_learning_turn(s, session, text, req.turn_number, resume=req.resume)
        return run_learning_turn(s, session, text, work, resume=req.resume) if work else {"ok": True}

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
        s = current_session()
        with s.history_lock:
            session = s.active_learning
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

    def begin_learning_turn(s, session, text, turn_number=None, *, resume=False):
        if session["turn"]:
            raise HTTPException(status_code=409, detail="Wait for the current practice turn to finish.")
        state = s.store.learning(session["chat"])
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
        return turn, state, s.history_log.copy()

    def on_learning_transcript(event):
        # Satellite threads carry no identity: the reservation id locates the
        # session that started this lesson.
        s = _session_with_learning(event["session"])
        if s is None:
            return
        with s.history_lock:
            session = s.active_learning
            if not session or session["id"] != event["session"]:
                return
            sat = learning_satellite(session)
            if not sat or sat.id != event["satellite_id"] or sat.user_muted:
                return
            state = s.store.learning(session["chat"])
            if not state or not state["task"] or not learning_voice_available(state["settings"]):
                return
            session["pending"] = (event["text"][:4000], sat.id)
            if session["turn"]:
                session["turn"].stop()
            if sat.tts_sink is not None and (sat.tts_active.is_set() or sat.last_turn_end > time.monotonic()):
                context.assistant._tts_module.force_cancel_playback(sat.tts_sink)
                sat.last_turn_end = 0.0
            if not session["turn"]:
                start_pending_learning_voice(s, session)

    def start_pending_learning_voice(s, session):
        pending = session["pending"]
        session["pending"] = None
        sat = learning_satellite(session)
        if not pending or not sat or sat.id != pending[1] or sat.user_muted:
            return False
        text, _ = pending
        work = begin_learning_turn(s, session, text)

        def respond():
            try:
                run_learning_turn(s, session, text, work, voice=True)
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

    def run_learning_turn(s, session, text, work, *, voice=False, resume=False):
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
            with s.history_lock:
                if s.active_learning is not session or turn.cancelled:
                    return {"ok": False}
                now = time.time()
                if s.history_log:
                    now = max(now, nextafter(s.history_log[-1]["ts"], inf))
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
                history_changed, awards = s.store.append_learning(
                    session["chat"], messages, state, outcome=reply.outcome,
                )
                # Ephemeral: reloading a saved chat starts with an empty notification list.
                session["unlocks"].extend(
                    {"id": key, "name": CATALOGUE[key].name, "reason": CATALOGUE[key].requirement}
                    for key in awards
                )
                assistant.set_learning_phrases(session["id"], learning_phrases(state))
                s.history_log.extend(messages)
                for event in messages:
                    broadcast_event({
                        **event, "revision": s.conversation_revision,
                        **({"conversation_history_changed": True}
                           if history_changed and event["role"] == "user" else {}),
                    }, s)
                broadcast_event({"role": "exclusive_changed"})
                sat = learning_satellite(session)
            speak_turn(session, turn, sat, parts, state["settings"])
            return {"ok": not turn.cancelled}
        finally:
            with s.history_lock:
                if s.active_learning is session:
                    session["turn"] = None
                    if not start_pending_learning_voice(s, session):
                        sat = learning_satellite(session)
                        seconds = max(0, sat.last_turn_end - time.monotonic()) if sat else 0
                        arm_learning_idle(s, session, seconds)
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
        # The operator may not hold a profile session, so search every session
        # for the learning reservation rather than only the caller's own.
        with _sessions_lock:
            sessions = list(_sessions.values())
        target = next((s for s in sessions if s.active_learning and s.active_learning["id"] == req.session), None)
        if target is not None:
            learning = target.active_learning
            if not learning or learning["id"] != req.session:
                raise HTTPException(status_code=409, detail="That exclusive session has already changed.")
            return {"ok": stop_learning(req.session, s=target)}
        s = current_session()
        with s.history_lock:
            owner = exclusive_owner()
            if not owner or owner[2] != req.session:
                raise HTTPException(status_code=409, detail="That exclusive session has already changed.")
            result = update_satellite_mode(owner[4], False, expected_token=owner[2])
            if not result["ok"]:
                raise HTTPException(status_code=409, detail=result["message"])
            return result

    @app.post("/conversations")
    def save_conversation(request: Request) -> dict:
        require_ready()
        s = current_session()
        with manage_conversation(), s.history_lock:
            guard_chat(request)
            if not s.conversation_storage_healthy:
                raise HTTPException(status_code=503, detail="The active conversation could not be fully persisted")
            try:
                saved = s.store.save(assistant_context(s))
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
            broadcast_event({"role": "conversation_history_changed"}, s)
            return saved

    @app.get("/conversations")
    def list_conversations(offset: int = Query(0, ge=0)) -> dict:
        require_ready()
        return current_session().store.list(offset=offset)

    @app.get("/conversations/status")
    def conversation_status() -> dict:
        require_ready()
        return {"persisted": current_session().conversation_storage_healthy}

    @app.post("/conversations/search")
    def search_conversations(req: ConversationSearchRequest) -> dict:
        require_ready()
        query = req.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="Search query is empty")
        try:
            return current_session().store.list(offset=req.offset, query=query)
        except Exception as error:
            logger.exception("Conversation semantic search failed")
            raise HTTPException(status_code=503, detail="Conversation search is unavailable") from error

    @app.post("/conversations/{identifier}/load")
    def load_conversation(identifier: str, req: ConversationLoadRequest, request: Request) -> dict:
        require_ready()
        s = current_session()
        with manage_conversation(), s.history_lock:
            guard_chat(request)
            learning = s.store.learning(identifier)
            resume_learning = learn_enabled and learning is not None
            if resume_learning and s.active_learning and s.active_learning["chat"] == identifier:
                return {"ok": True, "revision": s.conversation_revision, "saved": None}
            if not resume_learning and req.current == "archive" and identifier == s.active_chat_id and s.store.title_info(identifier) is not None:
                return {"ok": True, "revision": s.conversation_revision, "saved": None}
            preserve_current = req.current != "clear"
            if preserve_current and not s.conversation_storage_healthy:
                raise HTTPException(status_code=503, detail="The active conversation could not be fully persisted")
            if resume_learning and s.active_learning:
                stop_learning(s=s)
            reservation = reserve_learning(request) if resume_learning else None
            try:
                loaded = s.store.load(identifier, save_context=assistant_context(s) if preserve_current else None,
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
                s.pending_titles.pop(s.active_chat_id, None)
            events, saved, snapshot = loaded
            stop_learning(s=s)
            clear_voice_context()
            s.history_log[:] = events
            if learning:
                apply_context([], [])
            else:
                apply_context(events, saved, restore_satellites=True)
            change = conversation_changed(s, "conversation_loaded")
            if reservation:
                activate_learning(s, *reservation)
            return {**(change if req.current == "archive" else {"ok": True}), "saved": snapshot}

    @app.delete("/conversations/{identifier}")
    def delete_conversation(identifier: str, request: Request) -> dict:
        require_ready()
        s = current_session()

        def delete_saved():
            if not s.store.delete(identifier):
                raise HTTPException(status_code=404, detail="Conversation not found")
            s.pending_titles.pop(identifier, None)
            broadcast_event({"role": "conversation_history_changed"}, s)
            return {"ok": True}

        with s.history_lock:
            guard_chat(request)
            if identifier != s.active_chat_id:
                return delete_saved()
        with manage_conversation(), s.history_lock:
            guard_chat(request)
            if identifier != s.active_chat_id:
                return delete_saved()
            s.store.delete(identifier)
            stop_learning(s=s)
            s.pending_titles.pop(identifier, None)
            clear_chat(s)
            return conversation_changed(s, "reset")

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
        s = current_session()
        with s.history_lock:
            chat_id = s.active_chat_id
            owner = exclusive_owner()
            own_exclusive = bool(owner and owner[1] and owner[1] == browser_tab(request))
            learning = s.store.learning(chat_id) if s.active_is_learning else None
            if learning:
                learning["session"] = owner[2] if own_exclusive and owner[0] == "learn" else None
                learning["voice"] = learn_enabled and learning_voice_available(learning["settings"])
                if learning["voice"]:
                    # An explicit explanation may use a third, text-only language.
                    learning["replay_languages"] = sorted(SPEECH_BACKENDS[context.assistant._tts_backend])
                if learn_enabled and (not owner or own_exclusive):
                    settings = learning["settings"]
                    learning["stickers"] = s.store.stickers(
                        settings["target"], level=settings["level"], voice=learning["voice"],
                        scenario=learning.get("scenario"),
                    )
                if learning["session"]:
                    learning["unlocks"] = s.active_learning["unlocks"].copy()
                    learning["busy"] = bool(s.active_learning["turn"])
                    learning["notice"] = s.active_learning["notice"]
            for event in reversed(s.history_log):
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
        if not _start_proactive(text, emit_event=req.emit, satellite_id=req.satellite_id):
            raise HTTPException(status_code=429, detail="too many pending speech requests")
        return {"ok": True}

    @app.post("/replay")
    def replay(req: ReplayRequest, request: Request) -> dict:
        require_ready()
        guard_chat(request)
        if current_session().active_is_learning:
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
        s = current_session()
        with s.history_lock:
            chat_id = s.active_chat_id
        token = current_conversation_id.set(chat_id)
        try:
            guard_chat(request)
            if s.active_is_learning:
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
        # Jobs are looked up by origin conversation, which lives in exactly
        # one person's store — a guessed job id from another profile 404s.
        chat_id = current_session().active_chat_id
        status = context.assistant.thinking_task_status(job_id)
        if not isinstance(status, dict) or status.get("origin_conversation_id") != chat_id:
            raise HTTPException(status_code=404, detail="thinking job not found")
        return status

    @app.get("/thinking/{job_id}")
    def thinking_task_status(job_id: str) -> dict:
        require_ready()
        return current_chat_job(job_id)

    @app.post("/thinking/{job_id}/cancel")
    def cancel_thinking_task(job_id: str) -> dict:
        require_ready()
        s = current_session()
        with s.history_lock:
            current_chat_job(job_id)
            chat_id = s.active_chat_id
        # Cancellation publishes a turn event, so do not hold history_lock.
        if not context.assistant.cancel_thinking_task(job_id):
            raise HTTPException(status_code=404, detail="thinking job not found or already finished")
        status = context.assistant.thinking_task_status(job_id)
        return {"ok": True, "job": status} if chat_id == current_session().active_chat_id else {"ok": True}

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
                # Household voice ID (Phase 5): the per-satellite recognition
                # switch, and whether this connection carries an unlocked
                # profile session (which supersedes matching).
                "recognise_speakers": session.recognise_speakers,
                "profile_session": bool(session.profile_session_token),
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

    @app.post("/satellites/{satellite_id}/recognise-speakers")
    def set_satellite_recognise_speakers(
        satellite_id: str, req: SatelliteSettingRequest, request: Request
    ) -> dict:
        """Toggle household speaker recognition for one satellite (Phase 5).

        Operator-only dashboard control; requires household mode. Only
        profiles that explicitly allowed shared-mic use are ever matched,
        and a connection with an unlocked profile session never needs it.
        """
        require_ready()
        guard_chat(request)
        from .household import household_enabled

        if not household_enabled():
            raise HTTPException(
                status_code=409,
                detail="Speaker recognition requires household mode (household.enabled)",
            )
        ok, message = context.assistant.set_satellite_recognise_speakers(satellite_id, req.enabled)
        session = context.assistant.satellites.get(satellite_id)
        active = bool(session and session.recognise_speakers)
        return {
            "ok": ok,
            "recognise_speakers": active,
            "message": message,
        }

    @app.post("/chat")
    async def chat(request: Request) -> dict:
        require_ready()
        if not conversation_gate.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Wait for the current turn to finish")
        token = None
        try:
            s = current_session()
            guard_chat(request)
            if s.active_is_learning:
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
            # A dashboard send continues the open transcript even after a long
            # pause. Voice turns still use begin_chat_turn's idle timeout.
            with s.history_lock:
                if req.conversation_revision is not None and req.conversation_revision != s.conversation_revision:
                    raise HTTPException(status_code=409, detail="The active chat changed. Check it before sending again.")
                token = current_conversation_id.set(s.active_chat_id)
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
            if token is not None:
                current_conversation_id.reset(token)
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

    def _facts_payload() -> dict:
        """Facts plus prompt-block capacity, so the UI warning stays current."""
        from tools.notes import facts_capacity, list_facts

        return {"facts": list_facts(), "capacity": facts_capacity()}

    @app.get("/facts")
    def facts_list() -> JSONResponse:
        require_ready()

        return JSONResponse(_facts_payload())

    @app.post("/facts")
    def facts_add(req: FactRequest) -> JSONResponse:
        require_ready()
        from tools.notes import remember_fact

        text = (req.text or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="empty fact")
        remember_fact(text)
        return JSONResponse(_facts_payload())

    @app.put("/facts/{idx}")
    def facts_update(idx: int, req: FactRequest) -> JSONResponse:
        require_ready()
        from tools.notes import update_fact

        text = (req.text or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="empty fact")
        if not update_fact(idx, text):
            raise HTTPException(status_code=404, detail="fact not found")
        return JSONResponse(_facts_payload())

    @app.delete("/facts/{idx}")
    def facts_delete(idx: int) -> JSONResponse:
        require_ready()
        from tools.notes import delete_fact

        if not delete_fact(idx):
            raise HTTPException(status_code=404, detail="fact not found")
        return JSONResponse(_facts_payload())

    def _check_import_size(markdown: str) -> None:
        from tools.notes_storage import IMPORT_MAX_BYTES

        if len((markdown or "").encode("utf-8")) > IMPORT_MAX_BYTES:
            raise HTTPException(status_code=413, detail=f"Import limited to {IMPORT_MAX_BYTES // 1024} KB of Markdown")

    @app.post("/facts/import/preview")
    def facts_import_preview(req: FactImportRequest) -> JSONResponse:
        """Parse pasted facts Markdown; show candidates, duplicates and invalid lines."""
        require_ready()
        from tools.notes import preview_fact_import

        _check_import_size(req.markdown)
        return JSONResponse(preview_fact_import(req.markdown))

    @app.post("/facts/import")
    def facts_import(req: FactImportRequest) -> JSONResponse:
        """Merge only the confirmed indices; the existing facts file is never overwritten."""
        require_ready()
        from tools.notes import import_facts

        _check_import_size(req.markdown)
        result = import_facts(req.markdown, req.confirmed)
        return JSONResponse({**result, **_facts_payload()})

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
        # Subscribe on the requester's own session: another person's turn
        # events never reach this browser.
        s = current_session()
        q: queue.Queue = queue.Queue(maxsize=SSE_SUBSCRIBER_QUEUE_SIZE)
        tab = tab if re.fullmatch(r"[0-9a-f]{32}", tab) else ""
        with subscribers_lock:
            s.subscribers.append(q)
            if tab:
                s.browser_streams[tab] = s.browser_streams.get(tab, 0) + 1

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
                count = 0
                with subscribers_lock:
                    if q in s.subscribers:
                        s.subscribers.remove(q)
                    if tab:
                        count = s.browser_streams[tab] - 1
                        if count:
                            s.browser_streams[tab] = count
                        else:
                            s.browser_streams.pop(tab)
                if tab and not count:
                    stop_learning(tab=tab, s=s)

        return StreamingResponse(
            gen(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
