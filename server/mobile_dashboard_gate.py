"""App-only ASGI dashboard gate; not attached to a listener.

Requires a paired-app cookie for every HTTP request and WebSocket handshake.
The existing dashboard still enforces its own authentication. Active
WebSockets are closed when the credential is revoked.
"""

import asyncio
import ipaddress
from http.cookies import CookieError, SimpleCookie

from .dashboard_discovery import DISCOVERY_PATH, PRIVATE_IPV4
from .mobile_app_credentials import MobileAppCredentials

_COOKIE_NAME = "fulloch_mobile"
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def mobile_host_origin(host_headers: list[bytes], port: int) -> bytes | None:
    """Validate a single literal RFC1918 IPv4 Host and return its HTTP origin.

    This prevents hostname-based rebinding and ambiguous Host values; it does
    not authenticate the server or prove which interface received the request.
    """
    if len(host_headers) != 1:
        return None
    try:
        host = host_headers[0].decode("ascii")
        address, separator, port_text = host.partition(":")
        if separator:
            if port_text != str(port):
                return None
        elif port != 80:
            return None
        ip = ipaddress.IPv4Address(address)
        if str(ip) != address or not any(ip in network for network in PRIVATE_IPV4):
            return None
        authority = address if port == 80 else f"{address}:{port}"
        return f"http://{authority}".encode("ascii")
    except (UnicodeDecodeError, ValueError):
        return None


class MobileDashboardGate:
    """Separate-listener wrapper with strict host, origin and credential checks."""

    def __init__(self, app, credentials: MobileAppCredentials, *, port: int):
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError("invalid mobile dashboard port")
        self._app = app
        self._credentials = credentials
        self.port = port

    @property
    def credentials(self):
        return self._credentials

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind not in ("http", "websocket"):
            await self._app(scope, receive, send)
            return
        headers: dict[bytes, list[bytes]] = {}
        for name, value in scope.get("headers", []):
            headers.setdefault(name.lower(), []).append(value)
        host = headers.get(b"host", [])
        origin = headers.get(b"origin", [])
        expected_origin = mobile_host_origin(host, self.port)
        try:
            peer = ipaddress.ip_address(scope["client"][0])
            private_peer = isinstance(peer, ipaddress.IPv4Address) and any(peer in net for net in PRIVATE_IPV4)
        except (KeyError, TypeError, ValueError):
            private_peer = False
        if (
            not private_peer or expected_origin is None
            or len(origin) > 1
            or (origin and origin[0].lower() != expected_origin)
            or (kind == "websocket" and not origin)
            or (kind == "http" and scope.get("method", "").upper() not in _SAFE_METHODS and not origin)
        ):
            await self._deny(kind, send)
            return
        if kind == "http" and scope["method"] == "HEAD" and scope["path"] == DISCOVERY_PATH:
            await send({
                "type": "http.response.start", "status": 204,
                "headers": [(b"x-fulloch-listener", b"mobile-http"), (b"cache-control", b"no-store")],
            })
            await send({"type": "http.response.body", "body": b""})
            return
        token = self._token(headers.get(b"cookie", []))
        device_id = await asyncio.to_thread(self._credentials.authenticate, token)
        if device_id is None:
            await self._deny(kind, send)
            return
        # Scope is copied so the identity is not a client-controlled header.
        child = dict(scope)
        child["state"] = {
            **scope.get("state", {}), "mobile_device_id": device_id,
            "mobile_credentials": self._credentials,
        }
        if kind == "websocket":
            await self._run_websocket(child, receive, send, token)
        else:
            await self._app(child, receive, send)

    async def _run_websocket(self, scope, receive, send, token):
        send_lock = asyncio.Lock()
        closed = False

        async def safe_send(message):
            nonlocal closed
            async with send_lock:
                if closed:
                    return
                await send(message)
                if message["type"] == "websocket.close":
                    closed = True

        async def watch_revocation():
            while True:
                await asyncio.sleep(0.5)
                try:
                    device = await asyncio.to_thread(self._credentials.authenticate, token)
                except Exception:  # noqa: BLE001 -- fail closed if registry becomes unavailable
                    device = None
                if device is None:
                    await safe_send({"type": "websocket.close", "code": 1008})
                    return

        app_task = asyncio.create_task(self._app(scope, receive, safe_send))
        watch_task = asyncio.create_task(watch_revocation())
        try:
            done, _ = await asyncio.wait((app_task, watch_task), return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in (app_task, watch_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(app_task, watch_task, return_exceptions=True)

    @staticmethod
    def _token(cookie_headers: list[bytes]) -> str:
        # Reject ambiguity rather than letting different parsers choose
        # different credentials, including repeated Cookie headers.
        if len(cookie_headers) != 1:
            return ""
        try:
            raw = cookie_headers[0].decode("ascii")
            fields = [part.strip().split("=", 1)[0] for part in raw.split(";")]
            if fields.count(_COOKIE_NAME) != 1:
                return ""
            cookie = SimpleCookie()
            cookie.load(raw)
            return cookie[_COOKIE_NAME].value if _COOKIE_NAME in cookie else ""
        except (CookieError, UnicodeDecodeError):
            return ""

    @staticmethod
    async def _deny(kind, send):
        if kind == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            body = b'{"detail":"unauthorized"}'
            await send({
                "type": "http.response.start", "status": 401,
                "headers": [(b"content-type", b"application/json"), (b"cache-control", b"no-store")],
            })
            await send({"type": "http.response.body", "body": body})
