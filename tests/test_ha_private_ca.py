"""Private CA support for Home Assistant, using a local HTTPS endpoint."""

import http.server
import ssl
import subprocess
import threading

import pytest
import requests
from fastapi.testclient import TestClient

from core.ha_tls import ha_ca_cert
from server import lifecycle as lc
from server.dashboard import create_app
from server.lifecycle import AppContext, Lifecycle
from tools import ha_client


@pytest.fixture
def https_ha(tmp_path):
    cert = tmp_path / "ha.pem"
    key = tmp_path / "ha.key"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
         "-keyout", str(key), "-out", str(cert), "-days", "1",
         "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost"],
        check=True, capture_output=True,
    )

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.do_GET()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"https://localhost:{server.server_port}", cert
    server.shutdown()
    thread.join()
    server.server_close()


def test_private_ca_get_post_and_hostname_verification(https_ha, monkeypatch, tmp_path):
    url, cert = https_ha
    monkeypatch.setattr(ha_client, "HA_URL", url)
    monkeypatch.setattr(ha_client, "HA_CONFIG", {})
    with pytest.raises(requests.exceptions.SSLError):
        ha_client._get("/api/")
    monkeypatch.setattr(ha_client, "HA_CONFIG", {"ca_cert": str(cert)})
    assert ha_client._get("/api/").status_code == 200
    assert ha_client._post("/api/", json={}).status_code == 200
    monkeypatch.setattr(ha_client, "HA_URL", url.replace("localhost", "127.0.0.1"))
    with pytest.raises(requests.exceptions.SSLError):
        ha_client._get("/api/")
    monkeypatch.setattr(ha_client, "HA_CONFIG", {"ca_cert": str(tmp_path / "missing.pem")})
    with pytest.raises(OSError):
        ha_client._get("/api/")


@pytest.mark.parametrize("value", [False, True, 0, [], "  "])
def test_invalid_ca_configuration_cannot_disable_verification(value):
    with pytest.raises(ValueError):
        ha_ca_cert({"ca_cert": value})


def test_setup_connection_test_uses_saved_ca(https_ha, tmp_path):
    url, cert = https_ha
    config = tmp_path / "config.yml"
    config.write_text("general: {}\n")
    context = AppContext(lifecycle=Lifecycle(phase=lc.NEEDS_SETUP), config_path=str(config))
    with TestClient(create_app(context=context)) as client:
        assert not client.post("/setup/test-ha", json={"url": url}).json()["ok"]
        config.write_text(f"general: {{}}\nhome_assistant:\n  ca_cert: '{cert}'\n")
        assert client.post("/setup/test-ha", json={"url": url}).json()["ok"]
        bad_url = url.replace("localhost", "127.0.0.1")
        assert not client.post("/setup/test-ha", json={"url": bad_url}).json()["ok"]
