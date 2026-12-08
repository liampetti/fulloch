"""HTTPS-only mobile pairing and native identity helpers."""

from urllib.parse import urlsplit

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from .auth import SESSION_COOKIE
from .mobile_dashboard_gate import MobileDashboardGate
from .mobile_pairing_delivery import MobilePairingDelivery
from .mobile_pairing_http import create_mobile_pairing_app
from .satellite_authorization import authorize


class HttpsPairing:
    """Dispatch pairing only after an authenticated dashboard session."""

    def __init__(self, dashboard, context):
        self.dashboard = dashboard
        self.context = context

    async def __call__(self, scope, receive, send):
        request = Request(scope, receive)
        try:
            if scope.get("scheme") != "https" or request.headers.getlist("origin"):
                raise HTTPException(status_code=403, detail="Native HTTPS pairing required")
            authorize(request, self.context)
            state = getattr(self.dashboard.state, "mobile_management", None)
            if state is None or state[0] is None:
                raise HTTPException(status_code=503, detail="Mobile pairing unavailable")
            transactions, credentials = state
            app = create_mobile_pairing_app(
                transactions, MobilePairingDelivery(transactions, credentials), prefix="",
                dashboard_session=request.cookies[SESSION_COOKIE],
            )
            await app(scope, receive, send)
        except HTTPException as error:
            await JSONResponse({"detail": error.detail}, status_code=error.status_code)(scope, receive, send)


def https_mobile_identity(scope, credentials):
    """Authenticate one mobile cookie and an exact HTTPS Origin; never trust forwarded headers."""
    if scope.get("scheme") not in ("https", "wss") or credentials is None:
        return None
    headers = {}
    for name, value in scope.get("headers", []):
        headers.setdefault(name.lower(), []).append(value)
    if len(headers.get(b"host", [])) != 1 or len(headers.get(b"origin", [])) != 1:
        return None
    try:
        authority = headers[b"host"][0].decode("ascii")
        origin = urlsplit(headers[b"origin"][0].decode("ascii"))
        expected = urlsplit("https://" + authority)
        if (
            origin.scheme != "https" or not origin.hostname or origin.username is not None
            or origin.password is not None or origin.path or origin.query or origin.fragment
            or expected.username is not None or expected.password is not None
            or expected.path or expected.query or expected.fragment
            or origin.hostname != expected.hostname
            or (origin.port or 443) != (expected.port or 443)
        ):
            return None
    except (UnicodeDecodeError, ValueError):
        return None
    token = MobileDashboardGate._token(headers.get(b"cookie", []))
    return credentials.authenticate(token)
