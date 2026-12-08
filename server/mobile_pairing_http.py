"""App-only HTTP pairing routes and dashboard dispatcher.

Not attached to a listener. This is separate from the ordinary dashboard app.
"""

import base64
import binascii
import json
import re

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .mobile_dashboard_gate import MobileDashboardGate, mobile_host_origin
from .mobile_pairing_delivery import MobilePairingDelivery
from .mobile_pairing_transactions import MobilePairingTransactions

_REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{43}\Z")
_PAIR_PATHS = frozenset({"/mobile/pair/start", "/mobile/pair/complete", "/mobile/pair/cancel"})
_MAX_BODY = 4096


async def _body(request: Request) -> dict | None:
    if request.headers.get("content-type", "").lower() != "application/json":
        return None
    result = bytearray()
    async for chunk in request.stream():
        result.extend(chunk)
        if len(result) > _MAX_BODY:
            return None
    try:
        data = json.loads(result)
    except (ValueError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _decode(value, length: int) -> bytes | None:
    if not isinstance(value, str) or len(value) > 512:
        return None
    try:
        result = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        return None
    return result if len(result) == length else None


def _encode(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


def create_mobile_pairing_app(
    transactions: MobilePairingTransactions, delivery: MobilePairingDelivery,
    *, prefix: str = "/mobile/pair", dashboard_session: str | None = None,
) -> FastAPI:
    """Expose bounded unauthenticated pairing operations to the dispatcher."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.post(prefix + "/start")
    async def start(request: Request):
        data = await _body(request)
        if data is None or set(data) != {"label"}:
            return JSONResponse({"detail": "invalid request"}, status_code=400)
        peer = request.client.host if request.client else ""
        try:
            result = transactions.start(peer, data["label"], dashboard_session=dashboard_session)
        except ValueError:
            return JSONResponse({"detail": "invalid request"}, status_code=400)
        if result is None:
            return JSONResponse({"detail": "pairing unavailable"}, status_code=429)
        request_id, filename, salt, public = result
        return JSONResponse({
            "request_id": request_id, "filename": filename,
            "salt": _encode(salt), "server_public": _encode(public),
        }, headers={"Cache-Control": "no-store"})

    @app.post(prefix + "/complete")
    async def complete(request: Request):
        data = await _body(request)
        if data is None or set(data) != {"request_id", "client_public", "proof"}:
            return JSONResponse({"detail": "invalid request"}, status_code=400)
        request_id = data["request_id"]
        public = _decode(data["client_public"], 256)
        proof = _decode(data["proof"], 32)
        if not isinstance(request_id, str) or not _REQUEST_ID.fullmatch(request_id) or public is None or proof is None:
            return JSONResponse({"detail": "invalid request"}, status_code=400)
        peer = request.client.host if request.client else ""
        result = delivery.complete(peer, request_id, public, proof)
        if result is None:
            return JSONResponse({"detail": "pairing failed"}, status_code=403)
        return JSONResponse({
            "server_proof": _encode(result.server_proof), "nonce": _encode(result.nonce),
            "ciphertext": _encode(result.ciphertext),
        }, headers={"Cache-Control": "no-store"})

    @app.post(prefix + "/cancel")
    async def cancel(request: Request):
        data = await _body(request)
        if data is None or set(data) != {"request_id"}:
            return JSONResponse({"detail": "invalid request"}, status_code=400)
        request_id = data["request_id"]
        if not isinstance(request_id, str) or not _REQUEST_ID.fullmatch(request_id):
            return JSONResponse({"detail": "invalid request"}, status_code=400)
        peer = request.client.host if request.client else ""
        transactions.cancel_from_peer(peer, request_id)
        # Do not reveal whether another request ID exists.
        return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})

    return app


class MobileHttpDispatcher:
    """Dispatch only native pairing requests outside the mobile dashboard gate."""

    def __init__(self, pairing_app: FastAPI, dashboard_gate: MobileDashboardGate):
        self._pairing = pairing_app
        self._dashboard = dashboard_gate

    @property
    def credentials(self):
        """Registry used by the dashboard gate for operator management."""
        return self._dashboard.credentials

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            # The main listener owns the dashboard application's lifecycle.
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] == "http" and scope["path"] in _PAIR_PATHS:
            headers = scope.get("headers", [])
            hosts = [v for k, v in headers if k.lower() == b"host"]
            origins = [v for k, v in headers if k.lower() == b"origin"]
            # Native pairing uses no browser Origin; never make it a CORS API.
            if mobile_host_origin(hosts, self._dashboard.port) is None or origins:
                await MobileDashboardGate._deny("http", send)
                return
            await self._pairing(scope, receive, send)
            return
        await self._dashboard(scope, receive, send)
