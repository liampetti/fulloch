"""Dashboard app composition, shared middleware and uvicorn startup.

Route families receive the same late-attachable AppContext. Their implementation
and state live in server.routes_*; startup entry points remain available here.
"""

import logging
import os
import threading
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .dashboard_discovery import DISCOVERY_PATH, attach_dashboard_discovery
from .lifecycle import READY, AppContext, Lifecycle
from .routes_auth import register_auth_routes
from .routes_chat import (
    HISTORY_LIMIT,
    PROACTIVE_REQUEST_LIMIT,
    SSE_SUBSCRIBER_QUEUE_SIZE,
    SUBSCRIBER_IDLE_KEEPALIVE_S,
    ChatRequest,
    EntityDenyRequest,
    FactRequest,
    MicRequest,
    NoteRequest,
    SatelliteSettingRequest,
    SpeakRequest,
    StopRequest,
    ThinkingTaskRequest,
    register_chat_routes,
)
from .routes_mobile_management import register_mobile_management_routes
from .routes_music import register_music_routes
from .routes_notifications import register_notification_routes
from .routes_obsidian import register_obsidian_routes
from .routes_profile import register_profile_routes
from .routes_satellite_provisioning import register_satellite_provisioning_routes
from .routes_setup import (
    ConfigUpdateRequest,
    HaTestRequest,
    LlmModelsRequest,
    LlmSwitchRequest,
    LlmTestRequest,
    ModelsRequest,
    PathTestRequest,
    TimezoneRequest,
    VoiceRequest,
    VoiceSaveRequest,
    register_setup_routes,
    start_auto_download,
)
from .satellite_protocols import register_satellite_routes
from .satellite_provisioning import ProvisioningTransactions
from .tls_dispatcher import _pick_free_local_port, start_tls_dispatcher

# Preserve public imports while implementations belong to their route modules.
__all__ = [
    "AppContext", "Lifecycle", "create_app", "start_dashboard", "start_auto_download", "start_tls_dispatcher",
    "HISTORY_LIMIT", "PROACTIVE_REQUEST_LIMIT", "SSE_SUBSCRIBER_QUEUE_SIZE", "SUBSCRIBER_IDLE_KEEPALIVE_S",
    "ChatRequest", "EntityDenyRequest", "FactRequest", "MicRequest", "NoteRequest", "SatelliteSettingRequest",
    "SpeakRequest", "StopRequest", "ThinkingTaskRequest", "ConfigUpdateRequest", "HaTestRequest",
    "LlmModelsRequest", "LlmSwitchRequest", "LlmTestRequest", "ModelsRequest", "PathTestRequest",
    "TimezoneRequest", "VoiceRequest", "VoiceSaveRequest",
]

logger = logging.getLogger(__name__)
_STATIC_DIR = Path(__file__).resolve().parent / "static"

# The same session gate protects every HTTP route family. WebSocket protocols
# retain their own authentication checks.
_AUTH_EXEMPT_PATHS = frozenset({
    "/login", "/auth/login", "/auth/logout", "/auth/profile", "/auth/lock",
    "/me", "/profiles",
    "/logo.png", "/parloch.png", "/fulloch_animate.png", "/favicon.ico",
    "/ready", DISCOVERY_PATH,
})

# A profile (PIN) session is personal access only. It may read and mutate
# the signed-in person's own conversation, notes, facts and household device
# controls — never setup, credentials, satellite pairing, provisioning,
# installation configuration or management of other people. Anything outside
# this list needs the installation password session. `/config` (read the
# wake-word setting, write config updates) and `/mic` (the global microphone
# switch) are installation-level and stay operator-only.
_PROFILE_ALLOWED_EXACT = frozenset({
    "/", "/me", "/auth/lock", "/profiles", "/reset", "/speak", "/replay", "/stop",
})
_PROFILE_ALLOWED_PREFIXES = (
    "/static/", "/history", "/facts", "/documents", "/reports",
    "/api/documents", "/conversations", "/learn", "/chat", "/stream", "/status",
    "/media-artwork", "/entities", "/ha/", "/satellites", "/exclusive",
    "/thinking", "/voice/", "/notifications/",
)


def _profile_path_allowed(path: str) -> bool:
    if path == "/notifications":
        return True
    if path in {"/notifications/test", "/notifications/proactive/run"} or path.startswith("/notifications/routines"):
        return False
    if path in _PROFILE_ALLOWED_EXACT:
        return True
    return any(path.startswith(prefix) for prefix in _PROFILE_ALLOWED_PREFIXES)


def create_app(
    assistant=None,
    lifecycle: Optional[Lifecycle] = None,
    context: Optional[AppContext] = None,
) -> FastAPI:
    """Build the dashboard around a shared context or a legacy bare assistant.

    A supplied context can attach its assistant after first-run setup. Until it
    reaches READY, assistant-backed routes return 503 and the root serves setup.
    """
    if context is None:
        if lifecycle is None:
            lifecycle = Lifecycle(phase=READY)
        context = AppContext(lifecycle=lifecycle, assistant=assistant)
    if context.downloader is None:
        from .downloader import DownloadManager

        context.downloader = DownloadManager()

    lifecycle = context.lifecycle
    app = FastAPI(title="Fulloch Dashboard")
    context.satellite_provisioning = ProvisioningTransactions(context.config_path)

    @app.head(DISCOVERY_PATH)
    def identify_dashboard() -> Response:
        return Response(status_code=204, headers={
            "X-Fulloch-Listener": "dashboard", "Cache-Control": "no-store",
        })

    @app.on_event("shutdown")
    def close_satellite_provisioning():
        context.satellite_provisioning.close()

    register_satellite_routes(app, context, lifecycle)
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR), check_dir=False), name="static")

    def _require_ready() -> None:
        if context.assistant is None or not lifecycle.is_ready():
            raise HTTPException(
                status_code=503,
                detail="assistant not ready (setup or model load in progress)",
            )

    @app.middleware("http")
    async def _no_cache_static(request, call_next):
        """Revalidate static assets so protocol changes reach existing clients."""
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    # Seed from credentials injected into the environment at startup. Password
    # setup updates this same context in place, making auth hot-applicable.
    if context.dashboard_password_hash is None:
        pw_hash = os.environ.get("DASHBOARD_PASSWORD", "").strip()
        if pw_hash:
            context.dashboard_password_hash = pw_hash
            logger.info("Dashboard password auth enabled")

    @app.middleware("http")
    async def _require_auth(request: Request, call_next):
        from core.satellite_context import current_user_identity

        from .auth import SESSION_COOKIE
        from .household import household_enabled, identity_for_session
        from .profile_sessions import PROFILE_COOKIE

        path = request.url.path
        if path in _AUTH_EXEMPT_PATHS:
            return await call_next(request)

        # A valid profile (PIN) session binds the person's identity for this
        # request — even when the browser also holds an installation-password
        # session — so every store lookup resolves to their private data.
        identity = None
        household = household_enabled(context.config_path)
        if household:
            identity = identity_for_session(request.cookies.get(PROFILE_COOKIE, ""))

        pw_hash = context.dashboard_password_hash
        sid = request.cookies.get(SESSION_COOKIE, "")
        operator_ok = (not pw_hash) or bool(sid and sid in context.sessions)
        if not operator_ok:
            # PIN-only browsers reach the personal surface and nothing else.
            if identity is None or not _profile_path_allowed(path):
                upgrade = request.headers.get("upgrade", "").lower()
                accept = request.headers.get("accept", "")
                if upgrade != "websocket" and "text/html" in accept:
                    return RedirectResponse("/login", status_code=303)
                return JSONResponse({"detail": "unauthorized"}, status_code=401)

        scope = None
        if path.startswith("/notifications") or path == "/status":
            # A different tab may have switched profiles or the PIN session
            # may have expired while a form was open.
            from core.insight_data import scope_id

            scope = scope_id(identity) if household else "single"
            expected = request.headers.get("X-Insights-Scope")
            if expected and expected != scope:
                return JSONResponse({"detail": "Profile changed. Reopen Insights."}, status_code=409,
                                    headers={"X-Insights-Reset": "1"})

        token = current_user_identity.set(identity)
        try:
            result = await call_next(request)
            if scope:
                result.headers["X-Insights-Scope"] = scope
                result.headers["Cache-Control"] = "no-store"
            return result
        finally:
            current_user_identity.reset(token)

    register_chat_routes(app, context, require_ready=_require_ready, static_dir=_STATIC_DIR)
    register_music_routes(app, context, require_ready=_require_ready)
    register_setup_routes(app, context, require_ready=_require_ready, static_dir=_STATIC_DIR)
    register_auth_routes(app, context)
    register_profile_routes(app, context)
    from .routes_voice import register_voice_routes

    register_voice_routes(app, context)
    register_satellite_provisioning_routes(app, context)
    register_mobile_management_routes(app, context)
    register_obsidian_routes(app, context)
    register_notification_routes(app, context, require_ready=_require_ready)
    from .mobile_https import HttpsPairing

    app.mount("/mobile/pair", HttpsPairing(app, context))
    return app


def start_dashboard(
    assistant=None,
    host: str = "127.0.0.1",
    port: int = 8765,
    ssl_certfile: Optional[str] = None,
    ssl_keyfile: Optional[str] = None,
    lifecycle: Optional[Lifecycle] = None,
    context: Optional[AppContext] = None,
) -> threading.Thread:
    """Launch the dashboard on a daemon thread, returning without blocking.

    With an existing cert/key pair, uvicorn terminates TLS on an ephemeral
    localhost port and a same-port public dispatcher redirects HTTP or relays
    TLS. Missing or incomplete TLS configuration falls back to HTTP.
    """
    if (
        host not in ("127.0.0.1", "localhost", "::1")
        and not os.environ.get("DASHBOARD_PASSWORD", "").strip()
    ):
        logger.warning(
            "Dashboard bound to %s with no password set — notes, mic, speech, and "
            "Home Assistant control are exposed to your network. Set a password via "
            "the setup wizard, or bind dashboard_host to 127.0.0.1.",
            host,
        )

    ssl_kwargs = {}
    if ssl_certfile or ssl_keyfile:
        if not (ssl_certfile and ssl_keyfile):
            logger.warning(
                "Dashboard TLS needs BOTH dashboard_ssl_certfile and "
                "dashboard_ssl_keyfile — only one was set; serving over HTTP."
            )
        elif not Path(ssl_certfile).is_file() or not Path(ssl_keyfile).is_file():
            logger.warning(
                "Dashboard TLS cert/key not found (cert=%s, key=%s); serving over HTTP.",
                ssl_certfile,
                ssl_keyfile,
            )
        else:
            ssl_kwargs = {"ssl_certfile": ssl_certfile, "ssl_keyfile": ssl_keyfile}

    app = create_app(assistant, lifecycle=lifecycle, context=context)
    discovery_override = None
    mobile_http_listener = None
    if context is not None:
        from .config_store import read_config

        try:
            general = read_config(context.config_path).get("general") or {}
        except Exception as error:  # noqa: BLE001 -- existing setup dashboard must still start
            logger.warning("Mobile HTTP configuration unavailable: %s", error)
            general = {}
        if not isinstance(general, dict):
            general = {}
        discovery_url = general.get("dashboard_discovery_url")
        if isinstance(discovery_url, str):
            discovery_override = discovery_url.strip() or None
        if general.get("mobile_http_enabled") is True:
            from .mobile_http_server import start_mobile_http

            try:
                mobile_port = int(general.get("mobile_http_port", 8770))
                mobile_host = general.get("mobile_http_host", "127.0.0.1")
                if not 1 <= mobile_port <= 65535:
                    raise ValueError("invalid mobile HTTP port")
                start_mobile_http(
                    app, Path(context.config_path).parent / "mobile-pairing",
                    host=mobile_host,
                    port=mobile_port,
                    allow_loopback=bool(ssl_kwargs),
                )
                mobile_http_listener = (mobile_host, mobile_port)
            except (OSError, TypeError, ValueError) as error:
                logger.error("Mobile HTTP disabled: %s", error)
        if ssl_kwargs and getattr(app.state, "mobile_management", None) is None:
            from .mobile_http_server import build_mobile_http_app

            try:
                mobile_app, transactions, lock_fd = build_mobile_http_app(
                    app, Path(context.config_path).parent / "mobile-pairing",
                    port=8770, allow_loopback=True,
                )
                app.state.mobile_management = (transactions, mobile_app.credentials)

                @app.on_event("shutdown")
                def close_https_pairing():
                    transactions.close()
                    os.close(lock_fd)
            except (OSError, TypeError, ValueError) as error:
                logger.error("Mobile HTTPS pairing disabled: %s", error)
    if discovery_override or ssl_kwargs or mobile_http_listener:
        attach_dashboard_discovery(
            app, discovery_override,
            https_listener=(host, port) if ssl_kwargs else None,
            mobile_http_listener=mobile_http_listener,
        )
    if ssl_kwargs:
        app.state.satellite_dashboard_certificate = Path(ssl_certfile).read_text(encoding="utf-8")
        ca_path = Path(ssl_certfile).parent / "fulloch-home-ca.crt"
        if ca_path.is_file():
            app.state.satellite_dashboard_ca_path = ca_path
        backend_port = _pick_free_local_port()
        uvicorn_config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=backend_port,
            log_level="warning",
            access_log=False,
            ws_ping_interval=None,
            **ssl_kwargs,
        )
        uvicorn_server = uvicorn.Server(uvicorn_config)
        uvicorn_thread = threading.Thread(target=uvicorn_server.run, daemon=True, name="dashboard-uvicorn")
        uvicorn_thread.start()
        try:
            start_tls_dispatcher(
                public_host=host,
                public_port=port,
                backend_host="127.0.0.1",
                backend_port=backend_port,
            )
        except OSError as e:
            logger.warning(
                "Could not start TLS dispatcher on %s:%s (%s). "
                "Users on http:// will see a TLS error; share the https:// URL directly.",
                host,
                port,
                e,
            )
        scheme = "https"
        logger.info(f"Dashboard listening on {scheme}://{host}:{port} (http→https redirect on the same port)")
        return uvicorn_thread

    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
        ws_ping_interval=None,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True, name="dashboard-uvicorn")
    thread.start()
    logger.info(f"Dashboard listening on http://{host}:{port}")
    return thread
