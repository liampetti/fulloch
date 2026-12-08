"""Password-authenticated HTTPS management of paired mobile applications."""

from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from .auth import SESSION_COOKIE
from .mobile_app_credentials import MobileAppCredentials
from .satellite_authorization import authorize


def register_mobile_management_routes(app, context):
    def management(request):
        # Never allow the app-only HTTP listener, even with a dashboard cookie.
        if request.url.scheme != "https" or getattr(request.state, "mobile_device_id", None):
            raise HTTPException(status_code=403, detail="HTTPS dashboard required")
        authorize(request, context)
        state = getattr(app.state, "mobile_management", None)
        if state is not None:
            return state
        directory = Path(context.config_path).parent / "mobile-pairing"
        if not (directory / "mobile-apps.sqlite3").exists():
            return None
        try:
            return None, MobileAppCredentials(directory)
        except OSError as error:
            raise HTTPException(status_code=503, detail="Mobile registry unavailable") from error

    @app.get("/mobile/manage")
    async def list_mobile(request: Request):
        state = management(request)
        if state is None:
            return JSONResponse({"enabled": False, "devices": [], "pending": []},
                                headers={"Cache-Control": "no-store"})
        transactions, credentials = state
        return JSONResponse({
            "enabled": transactions is not None,
            "devices": [{"id": device_id, "label": label, "satellite_authorized": authorized}
                        for device_id, label, authorized in credentials.list_device_details()],
            "pending": transactions.pending_for_operator(request.cookies[SESSION_COOKIE]) if transactions else [],
        }, headers={"Cache-Control": "no-store"})

    @app.delete("/mobile/manage/{device_id}")
    async def unpair_mobile(device_id: str, request: Request):
        state = management(request)
        if state is None:
            raise HTTPException(status_code=503, detail="Mobile listener unavailable")
        if not state[1].revoke(device_id):
            raise HTTPException(status_code=404, detail="App not found")
        return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})

    @app.delete("/mobile/manage/{device_id}/satellite")
    async def revoke_mobile_satellite(device_id: str, request: Request):
        state = management(request)
        if state is None or not state[1].revoke_satellite(device_id):
            raise HTTPException(status_code=404, detail="Satellite grant not found")
        return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})

    def native_identity(request: Request):
        """Require both mobile-gate identity and the app's HttpOnly secret."""
        device_id = getattr(request.state, "mobile_device_id", None)
        credentials = getattr(request.state, "mobile_credentials", None)
        headers = request.headers.getlist("authorization")
        if device_id is None and request.url.scheme == "https":
            from .mobile_https import https_mobile_identity

            state = getattr(app.state, "mobile_management", None)
            credentials = state[1] if state else None
            device_id = https_mobile_identity(request.scope, credentials)
        if (
            device_id is None or credentials is None or len(headers) != 1
            or not headers[0].startswith("Bearer ")
            or credentials.authenticate(headers[0][7:]) != device_id
        ):
            raise HTTPException(status_code=403, detail="Native app authorization required")
        return device_id, credentials

    @app.post("/mobile/satellite/authorization")
    async def authorize_mobile_satellite(request: Request):
        device_id, credentials = native_identity(request)
        # Native UI must ask for consent before making this request. A header
        # is not itself proof of a human action; the secret is not exposed to JS.
        if request.headers.get("x-fulloch-satellite") != "confirm":
            raise HTTPException(status_code=400, detail="Confirmation required")
        token = credentials.issue_satellite(device_id)
        if token is None:
            raise HTTPException(status_code=403, detail="App authorization revoked")
        return JSONResponse({"device_id": device_id, "token": token}, headers={"Cache-Control": "no-store"})

    @app.delete("/mobile/satellite/authorization")
    async def revoke_own_mobile_satellite(request: Request):
        device_id, credentials = native_identity(request)
        credentials.revoke_satellite(device_id)
        return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})
