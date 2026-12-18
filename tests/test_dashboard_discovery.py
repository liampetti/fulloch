import ipaddress
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from server.dashboard import create_app
from server.dashboard_discovery import (
    DISCOVERY_PATH,
    SERVICE_TYPE,
    _listener_ips,
    attach_dashboard_discovery,
    discovery_origin,
)
from server.mobile_dashboard_gate import MobileDashboardGate


def test_discovery_marker_does_not_require_dashboard_password(monkeypatch):
    monkeypatch.setenv("DASHBOARD_PASSWORD", "test-password-hash")
    with TestClient(create_app(), base_url="https://fulloch.test") as client:
        assert client.get("/status").status_code == 401
        marker = client.head(DISCOVERY_PATH)
        assert marker.status_code == 204
        assert marker.headers["x-fulloch-listener"] == "dashboard"
        assert not marker.content


def test_mobile_marker_requires_private_peer_valid_host_and_head():
    class Credentials:
        def authenticate(self, _):
            return None

    gate = MobileDashboardGate(FastAPI(), Credentials(), port=8770)
    url = "http://192.168.1.20:8770"
    with TestClient(gate, base_url=url, client=("192.168.1.10", 1234)) as client:
        marker = client.head(DISCOVERY_PATH)
        assert marker.status_code == 204
        assert marker.headers["x-fulloch-listener"] == "mobile-http"
        assert client.get(DISCOVERY_PATH).status_code == 401
        assert client.head(DISCOVERY_PATH, headers={"host": "example.test:8770"}).status_code == 401
    with TestClient(gate, base_url=url, client=("203.0.113.10", 1234)) as client:
        assert client.head(DISCOVERY_PATH).status_code == 401


@pytest.fixture
def announcements(monkeypatch):
    import zeroconf

    published = []

    class Publisher:
        def __init__(self, **_):
            pass

        def register_service(self, service, **_):
            published.append(service)

        def close(self):
            published.append("closed")

    monkeypatch.setattr(zeroconf, "Zeroconf", Publisher)
    return published


def test_advertisement_preserves_the_client_facing_tls_url_and_closes(monkeypatch, announcements):
    monkeypatch.setattr("server.dashboard_discovery.socket.getaddrinfo", lambda *_, **__: [
        (None, None, None, None, ("192.168.1.20", 443)),
    ])
    app = FastAPI()
    url = "https://fulloch.home.arpa"
    assert discovery_origin(url + "/") == (url, "fulloch.home.arpa", 443)
    attach_dashboard_discovery(app, url, https_listener=("192.168.1.20", 8765))
    with TestClient(app):
        pass
    service, closed = announcements
    assert service.type == SERVICE_TYPE
    assert service.properties[b"url"] == url.encode()
    assert service.port == 443
    assert closed == "closed"


@pytest.mark.parametrize(("https_listener", "http_listener", "url", "port"), [
    (("192.168.1.20", 8765), ("192.168.1.20", 8770), "https://192.168.1.20:8765", 8765),
    (("127.0.0.1", 8765), ("192.168.1.20", 8775), "http://192.168.1.20:8775", 8775),
    (("fd00::20", 8443), None, "https://[fd00::20]:8443", 8443),
    (("127.0.0.1", 8765), ("127.0.0.1", 8770), None, None),
    (None, ("203.0.113.20", 8770), None, None),
])
def test_default_advertisement_uses_a_mobile_compatible_lan_listener(
    announcements, https_listener, http_listener, url, port,
):
    app = FastAPI()
    attach_dashboard_discovery(app, https_listener=https_listener, mobile_http_listener=http_listener)
    with TestClient(app):
        pass
    if url is None:
        assert announcements == []
    else:
        service, closed = announcements
        assert service.properties[b"url"] == url.encode()
        assert service.port == port
        assert closed == "closed"


def test_wildcard_listener_prefers_the_default_route_address(monkeypatch):
    socket = MagicMock()
    socket.return_value.__enter__.return_value.getsockname.return_value = ("192.168.1.20", 0)
    monkeypatch.setattr("server.dashboard_discovery.socket.socket", socket)
    assert next(_listener_ips("0.0.0.0", 8765)) == ipaddress.IPv4Address("192.168.1.20")
