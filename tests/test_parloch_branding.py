"""Parloch branding: when the LLM runs off-device (remote OpenAI endpoint) the
dashboard swaps the Fulloch character + favicon to Parloch and flags it in
/status, so the UI is honest that the setup is no longer fully local.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from core.url_utils import is_local_endpoint
from server.dashboard import create_app

ROOT = Path(__file__).resolve().parent.parent


def _assistant():
    with patch("core.assistant.AudioCapture") as mac:
        mac.return_value = MagicMock()
        from core.assistant import Assistant

        a = Assistant(barge_in="wakeword", wakeword="hey atticus")
    a.audio_capture.transcribing = False  # real bool so /status serialises
    return a


def _client(a, monkeypatch):
    return TestClient(create_app(a))


def test_logo_is_fulloch_for_local_llm(monkeypatch):
    a = _assistant()
    a.llm_backend = "llama"  # local llama.cpp — fully local
    r = _client(a, monkeypatch).get("/logo.png")
    assert r.status_code == 200
    assert r.content == (ROOT / "fulloch.png").read_bytes()


def test_animation_sheet_is_served_without_loading_models(monkeypatch):
    monkeypatch.setenv("DASHBOARD_PASSWORD", "test-password-hash")
    client = TestClient(create_app())
    r = client.get("/fulloch_animate.png")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.headers["cache-control"] == "no-cache"
    assert r.content == (ROOT / "utils" / "fulloch_animate.png").read_bytes()
    cached = client.get("/fulloch_animate.png", headers={"If-None-Match": r.headers["etag"]})
    assert cached.status_code == 304
    assert cached.headers["cache-control"] == "no-cache"
    assert cached.headers["etag"] == r.headers["etag"]
    assert cached.content == b""


def test_logo_swaps_to_parloch_for_remote_llm(monkeypatch):
    a = _assistant()
    a.llm_backend = "openai"
    a.slm_model = SimpleNamespace(base_url="https://api.example.org/v1")
    a._note_llm_remote_status(True)
    r = _client(a, monkeypatch).get("/logo.png")
    assert r.status_code == 200
    assert r.content == (ROOT / "parloch.png").read_bytes()
    # no-cache so a backend change is reflected on the next reload.
    assert r.headers.get("cache-control") == "no-cache"


def test_status_reports_remote_llm_flag(monkeypatch):
    a = _assistant()
    client = _client(a, monkeypatch)
    a.llm_backend = "openai"
    a.slm_model = SimpleNamespace(base_url="https://api.example.org/v1")
    assert client.get("/status").json()["remote_llm"] is False
    a._note_llm_remote_status(True)
    assert client.get("/status").json()["remote_llm"] is True
    a._note_llm_remote_status(False)
    status = client.get("/status").json()
    assert not status["remote_llm"] and status["llm_unreachable"]
    a.slm_model.base_url = "http://192.168.1.20:8080/v1"
    a._note_llm_remote_status(True)
    status = client.get("/status").json()
    assert status["lan_llm"] and not status["remote_llm"]
    assert client.get("/logo.png").content == (ROOT / "fulloch.png").read_bytes()
    a.llm_backend = "llama"
    assert client.get("/status").json()["remote_llm"] is False


@pytest.mark.parametrize("host", [
    "localhost", "127.0.0.1", "10.1.2.3", "172.31.255.255", "192.168.1.1",
    "169.254.1.2", "[::1]", "[fd00::1]", "[fe80::1]", "[::ffff:192.168.0.1]",
    "strata.local", "host.docker.internal",
])
def test_lan_endpoints(host):
    assert is_local_endpoint(f"http://{host}:8080/v1")


@pytest.mark.parametrize("host", ["172.32.0.1", "8.8.8.8", "localhost.example.org", "[2606:4700:4700::1111]"])
def test_external_endpoints(host):
    assert not is_local_endpoint(f"https://{host}/v1")


def test_remote_query_param_overrides_running_state(monkeypatch):
    # The wizard/settings preview Parloch via ?remote=1 before any restart,
    # regardless of what's actually running.
    a = _assistant()
    client = _client(a, monkeypatch)
    fulloch = (ROOT / "fulloch.png").read_bytes()
    parloch = (ROOT / "parloch.png").read_bytes()

    a.llm_backend = "llama"  # running local...
    assert client.get("/logo.png?remote=1").content == parloch  # ...but preview Parloch

    a.llm_backend = "openai"  # running remote...
    assert client.get("/logo.png?remote=0").content == fulloch  # ...but preview Fulloch


def test_default_assistant_is_local(monkeypatch):
    # No models block resolves to the local Qwen/llama stack -> not Parloch.
    a = _assistant()
    assert a.llm_backend != "openai"
