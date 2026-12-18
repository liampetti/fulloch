"""Setup and settings-console endpoints.

Drives the config/install/voice/preflight routes against a setup-mode app
(no assistant) with a fake download manager — no network, no models.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server import lifecycle as lc  # noqa: E402
from server.dashboard import create_app  # noqa: E402
from server.downloader import DownloadManager  # noqa: E402
from server.lifecycle import AppContext, Lifecycle  # noqa: E402


def _client(tmp_path, downloader=None):
    cfg = tmp_path / "config.yml"
    cfg.write_text("general:\n  wakeword: hey atticus\n")
    life = Lifecycle(phase=lc.NEEDS_SETUP, detail="first run")
    ctx = AppContext(lifecycle=life, config_path=str(cfg), downloader=downloader)
    return TestClient(create_app(context=ctx)), ctx, str(cfg)


def test_schema_endpoint_lists_fields(tmp_path):
    client, _, _ = _client(tmp_path)
    body = client.get("/setup/schema").json()
    paths = {f["path"] for f in body["fields"]}
    assert "general.wakeword" in paths
    assert body["wakeword_presets"] and body["tier_presets"]
    assert body["intent_languages"]["en"] == "English"
    assert body["intent_languages"]["fr"] == "Français (French)"


def test_endpoint_keys_migrate_and_stay_bound_to_the_destination(tmp_path, monkeypatch):
    from core import llm_openai
    from server.credentials_store import endpoint_key

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "old-secret")
    client, _, path = _client(tmp_path)
    primary = {"backend": "external", "base_url": "http://first/v1"}
    assert client.post("/setup/models", json={"models": {"llm": primary}}).is_success
    entries = [{**primary, "id": "legacy-api"}, {"id": "second", "backend": "external", "base_url": "http://b/v1"}]
    models = {"llm": {"priority": entries}}
    result = client.post("/setup/models", json={"models": models, "endpoint_keys": {"second": "second-secret"}})
    assert result.is_success
    entries.reverse()
    assert client.post("/setup/models", json={"models": models}).is_success
    schema = client.get("/setup/schema")
    assert "secret" not in result.text + Path(path).read_text() + schema.text
    assert schema.json()["endpoint_keys"] == ["second", "legacy-api"]
    assert endpoint_key("legacy-api", primary["base_url"]) == "old-secret"
    assert endpoint_key("second", "http://b/v1") == "second-secret"
    assert endpoint_key("second", "http://other/v1") == ""
    calls = []
    monkeypatch.setattr(llm_openai, "test_connection", lambda **kw: calls.append(kw) or {"ok": True})
    for url in ("http://b/v1", "http://other/v1"):
        assert client.post("/setup/test-llm", json={"endpoint_id": "second", "base_url": url, "model": "x"}).is_success
    assert [call["api_key"] for call in calls] == ["second-secret", "not-needed"]
    entries[0]["base_url"] = "http://other/v1"
    assert client.post("/setup/models", json={"models": models}).is_success
    assert not endpoint_key("second", "http://b/v1")
    _, model = llm_openai.load_openai(endpoint_id="second", base_url=entries[0]["base_url"])
    assert model._client.api_key == "not-needed"
    preset = client.post("/setup/models", json={"tier": "lite"})
    saved = preset.json()["models"]["llm"]["priority"]
    assert saved[:-1] == entries and saved[-1]["backend"] == "laya"
    assert endpoint_key("legacy-api", primary["base_url"]) == "old-secret"


def test_wizard_language_preparation_does_not_save_config(tmp_path, monkeypatch):
    from server import downloader

    client, _, path = _client(tmp_path)
    original = Path(path).read_text()
    calls = []
    monkeypatch.setattr(downloader, "ensure_hassil_intents", lambda languages, directory: calls.append((languages, directory)))
    response = client.post("/setup/intent-languages", json={"languages": ["en", "fr"]})
    assert response.status_code == 200
    assert calls == [(["en", "fr"], str(tmp_path / "intents"))]
    assert Path(path).read_text() == original
    assert client.post("/setup/intent-languages", json={"languages": ["../bad"]}).status_code == 422
    assert client.post("/setup/intent-languages", json={"languages": []}).status_code == 422
    assert len(calls) == 1


def test_wizard_language_preparation_reports_download_failure(tmp_path, monkeypatch):
    from server import downloader

    client, _, path = _client(tmp_path)
    original = Path(path).read_text()
    def fail(*args):
        raise OSError("offline")

    monkeypatch.setattr(downloader, "ensure_hassil_intents", fail)
    response = client.post("/setup/intent-languages", json={"languages": ["fr"]})
    assert response.status_code == 503
    assert Path(path).read_text() == original


def test_integration_token_creation_preserves_existing_and_is_live(tmp_path, monkeypatch):
    import json

    from server.integration_api import _tokens, create_integration_app

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    credentials = tmp_path / "data/credentials.json"
    credentials.write_text(json.dumps({"integration_tokens": ["existing"], "ha_token": "ha-secret"}))
    client, ctx, path = _client(tmp_path)
    Path(path).write_text("general:\n  integration_api_port: 9999\n  dashboard_host: 0.0.0.0\n")
    first = client.post('/setup/integration-token')
    second = client.post('/setup/integration-token')
    assert first.status_code == second.status_code == 200
    assert first.headers['cache-control'] == 'no-store'
    one, two = first.json()['token'], second.json()['token']
    assert len(one) >= 40 and one != two
    assert first.json()['port'] == 9999
    assert first.json()['bind_host'] == '0.0.0.0'
    assert _tokens() == ['existing', one, two]
    assert json.loads(credentials.read_text())['ha_token'] == 'ha-secret'
    integration = TestClient(create_integration_app(ctx))
    # Successful authentication gets past middleware; setup-mode status may
    # still return 503 until the assistant finishes starting.
    assert integration.get('/status', headers={'Authorization': f'Bearer {one}'}).status_code != 401
    assert integration.get('/status', headers={'Authorization': 'Bearer invalid'}).status_code == 401
    # The dashboard's normal password protection applies to token creation.
    ctx.dashboard_password_hash = 'configured'
    assert client.post('/setup/integration-token').status_code == 401


def test_integration_token_does_not_overwrite_corrupt_credentials(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'data').mkdir()
    path = tmp_path / 'data/credentials.json'
    path.write_text('not json')
    client, _, _ = _client(tmp_path)
    assert client.post('/setup/integration-token').status_code == 500
    assert path.read_text() == 'not json'


def test_config_put_validates_and_writes(tmp_path):
    client, _, path = _client(tmp_path)
    r = client.put("/config", json={"updates": {"general.wakeword": "computer"}})
    assert r.status_code == 200
    assert r.json()["restart_required"] is True
    assert "computer" in Path(path).read_text()


def test_config_put_rejects_unknown_key(tmp_path):
    client, _, _ = _client(tmp_path)
    r = client.put("/config", json={"updates": {"general.bogus": "x"}})
    assert r.status_code == 422


def test_intent_language_update_downloads_before_save(tmp_path, monkeypatch):
    from server import downloader

    client, _, path = _client(tmp_path)
    calls = []
    monkeypatch.setattr(downloader, "ensure_hassil_intents", lambda languages, directory: calls.append((languages, directory)))
    response = client.put("/config", json={"updates": {"general.intent_languages": ["en", "fr"]}})
    assert response.status_code == 200
    assert calls == [(["en", "fr"], str(tmp_path / "intents"))]
    assert "fr" in Path(path).read_text()
    # Setup mode has no running assistant to hot-apply the change.
    assert response.json()["restart_required"] is True


def test_intent_download_failure_keeps_configuration_unchanged(tmp_path, monkeypatch):
    from server import downloader

    client, _, path = _client(tmp_path)
    original = Path(path).read_text()

    def fail(*args):
        raise OSError("offline")

    monkeypatch.setattr(downloader, "ensure_hassil_intents", fail)
    response = client.put("/config", json={"updates": {"general.intent_languages": ["fr"], "general.wakeword": "computer"}})
    assert response.status_code == 503
    assert Path(path).read_text() == original


def test_invalid_batch_never_starts_intent_download(tmp_path, monkeypatch):
    from server import downloader

    client, _, _ = _client(tmp_path)
    monkeypatch.setattr(downloader, "ensure_hassil_intents", lambda *args: pytest.fail("unexpected download"))
    response = client.put("/config", json={"updates": {"general.intent_languages": ["fr"], "general.bogus": "x"}})
    assert response.status_code == 422


def test_setup_install_prepares_configured_languages_before_start(tmp_path, monkeypatch):
    from server import downloader

    client, ctx, path = _client(tmp_path)
    Path(path).write_text("general:\n  intent_languages: [en, de]\n")
    calls = []

    def fail(languages, directory):
        calls.append((languages, directory))
        raise OSError("offline")

    monkeypatch.setattr(downloader, "ensure_hassil_intents", fail)
    response = client.post("/setup/install")
    assert response.status_code == 503
    assert calls == [(["en", "de"], str(tmp_path / "intents"))]
    assert ctx.lifecycle.phase == lc.NEEDS_SETUP


def test_setup_timezone_only_seeds_an_unset_config(tmp_path, monkeypatch):
    import utils.local_time as local_time

    client, _, path = _client(tmp_path)
    monkeypatch.setattr(local_time, "_tz", None)

    first = client.post("/setup/timezone", json={"tz": "Australia/Sydney"})
    second = client.post("/setup/timezone", json={"tz": "America/New_York"})

    assert first.json() == {"ok": True, "configured": False}
    assert second.json() == {"ok": True, "configured": True}
    assert "timezone: Australia/Sydney" in Path(path).read_text()
    assert str(local_time.get_tz()) == "Australia/Sydney"


def test_config_timezone_update_applies_immediately(tmp_path, monkeypatch):
    import utils.local_time as local_time

    client, _, path = _client(tmp_path)
    monkeypatch.setattr(local_time, "_tz", None)

    response = client.put("/config", json={"updates": {"general.timezone": "Australia/Sydney"}})

    assert response.status_code == 200
    assert response.json()["restart_required"] is False
    assert response.json()["applied"] == [
        {"path": "general.timezone", "apply": "hot", "hot_applied": True}
    ]
    assert "timezone: Australia/Sydney" in Path(path).read_text()
    assert str(local_time.get_tz()) == "Australia/Sydney"


def test_config_timezone_update_rejects_unknown_zone(tmp_path):
    client, _, path = _client(tmp_path)

    response = client.put("/config", json={"updates": {"general.timezone": "Mars/Olympus"}})

    assert response.status_code == 422
    assert "timezone" not in Path(path).read_text()


def test_models_endpoint_writes_tier(tmp_path):
    client, _, path = _client(tmp_path)
    r = client.post("/setup/models", json={"tier": "lite"})
    assert r.status_code == 200
    assert "moonshine" in Path(path).read_text()
    assert "kokoro-onnx" in Path(path).read_text()


def test_models_endpoint_rejects_unknown_tier(tmp_path):
    client, _, _ = _client(tmp_path)
    assert client.post("/setup/models", json={"tier": "mega"}).status_code == 422


def test_models_endpoint_accepts_regex_only_llm(tmp_path):
    client, _, path = _client(tmp_path)
    r = client.post(
        "/setup/models",
        json={
            "models": {
                "asr": {"backend": "qwen-onnx"},
                "tts": {"backend": "pocket-tts-onnx"},
                "llm": {"backend": "none"},
            }
        },
    )
    assert r.status_code == 200
    assert "backend: none" in Path(path).read_text()


def test_models_endpoint_persists_llm_decoding_options(tmp_path):
    client, _, path = _client(tmp_path)
    r = client.post(
        "/setup/models",
        json={
            "models": {
                "asr": {"backend": "qwen-onnx"},
                "tts": {"backend": "pocket-tts-onnx"},
                "llm": {"backend": "local", "local_model": "qwen", "mtp": True, "flash_attn": True},
            }
        },
    )
    assert r.status_code == 200
    text = Path(path).read_text()
    assert "mtp: true" in text
    assert "flash_attn: true" in text


def test_cancel_startup_arms_setup_marker(tmp_path, monkeypatch):
    client, ctx, path = _client(tmp_path)
    ctx.lifecycle.set(lc.DOWNLOADING, "downloading")
    restart_delay = []

    def schedule_restart(*, delay, assistant=None):
        restart_delay.append(delay)

    monkeypatch.setattr("server.routes_setup._schedule_restart", schedule_restart)

    r = client.post("/setup/cancel-startup")

    assert r.status_code == 200
    assert r.json()["restarting"] is True
    assert (Path(path).parent / ".setup_pending").is_file()
    assert ctx.lifecycle.phase == lc.NEEDS_SETUP
    assert restart_delay == [0.1]


def test_plan_endpoint_reports_presence_and_domain(tmp_path):
    client, _, _ = _client(tmp_path)
    r = client.post("/setup/plan", json={"tier": "lite"})
    assert r.status_code == 200
    assets = r.json()["assets"]
    asr = next(a for a in assets if a["key"].startswith("asr:"))
    # Shape: each model asset carries its domain + a boolean presence flag
    # (actual presence depends on what's on disk, so don't assert the value).
    assert asr["domain"] == "asr" and isinstance(asr["present"], bool)
    assert "dest" in asr
    assert any(a["key"] == "bge" for a in assets)


def test_plan_endpoint_honours_custom_present_path(tmp_path):
    client, _, _ = _client(tmp_path)
    gguf = tmp_path / "have" / "model.gguf"
    gguf.parent.mkdir(parents=True)
    gguf.write_text("x")
    r = client.post(
        "/setup/plan",
        json={
            "models": {
                "asr": {"backend": "moonshine"},
                "tts": {"backend": "kokoro-onnx"},
                "llm": {"backend": "llama", "model": str(gguf)},
            }
        },
    )
    llm = next(a for a in r.json()["assets"] if a["key"] == "llm:llama")
    assert llm["present"] is True  # found at the custom path -> no download


def test_install_runs_download_and_signals_proceed(tmp_path):
    # Fake manager that succeeds instantly (incl. dir-snapshot assets so the
    # CPU stack's ONNX models never reach the network).
    fake = DownloadManager(
        snapshot_fn=lambda *a: None,
        file_fn=lambda *a: None,
        url_fn=lambda *a: None,
        dir_snapshot_fn=lambda *a: None,
    )
    client, ctx, path = _client(tmp_path, downloader=fake)
    # A leftover reset marker must be cleared once setup completes.
    marker = Path(path).parent / ".setup_pending"
    marker.write_text("x")
    # Pick a CPU stack (no GGUF/grammar gymnastics), then install.
    client.post("/setup/models", json={"tier": "lite"})
    r = client.post("/setup/install")
    assert r.status_code == 200 and r.json()["started"] is True

    # On success the lifecycle is released so main() proceeds to Phase B. Wait
    # on `proceed` itself (the completion signal) rather than `active`, which
    # flips a beat earlier in _run.
    assert ctx.lifecycle.proceed.wait(timeout=5), "install did not complete"
    prog = client.get("/setup/progress").json()
    assert prog["state"] == "done"
    assert not marker.exists()  # reset marker cleared on completion
    assert (Path(path).parent / ".setup_complete").is_file()


def test_reset_endpoint_arms_wizard_and_backs_up(tmp_path):
    client, _, path = _client(tmp_path)
    r = client.post("/setup/reset")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] and body["restart_required"]
    # Marker dropped next to config so the next restart re-enters setup.
    assert (Path(path).parent / ".setup_pending").is_file()
    # Current config preserved as a timestamped backup directory under data/backups/.
    assert body["backup"] and (Path(path).parent / "backups" / body["backup"]).is_dir()


def test_reset_backup_includes_credentials(tmp_path):
    """A reset must snapshot credentials.json too, not just config.yml."""
    client, _, path = _client(tmp_path)
    data_dir = Path(path).parent
    (data_dir / "credentials.json").write_text('{"ha_token": "secret"}', encoding="utf-8")
    r = client.post("/setup/reset")
    assert r.status_code == 200
    backup_dir = data_dir / "backups" / r.json()["backup"]
    assert (backup_dir / "config.yml").is_file()
    assert (backup_dir / "credentials.json").is_file()
    assert (backup_dir / "meta.json").is_file()
    assert "credentials.json" in (backup_dir / "meta.json").read_text()


def test_list_backups_returns_empty_then_entries(tmp_path):
    client, _, path = _client(tmp_path)
    r = client.get("/setup/backups")
    assert r.status_code == 200
    assert r.json() == {"backups": []}
    client.post("/setup/reset")
    r = client.get("/setup/backups")
    assert r.status_code == 200
    backups = r.json()["backups"]
    assert len(backups) == 1
    assert "config.yml" in backups[0]["files"]


def test_create_backup_prunes_to_ten_newest_snapshots(tmp_path, monkeypatch):
    from server import backups as backup_store

    backups = tmp_path / "backups"
    backups.mkdir()
    for second in range(11):
        snapshot = backups / f"2026-08-12T1200{second:02d}"
        snapshot.mkdir()
        (snapshot / "meta.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(backup_store.time, "strftime", lambda *_args: "2026-08-12T120011")

    backup_store._create_backup(tmp_path)

    names = [backup["name"] for backup in backup_store._list_backups(tmp_path)]
    assert len(names) == 10
    assert names[0] == "2026-08-12T120011"
    assert "2026-08-12T120000" not in names


def test_restore_backup_replaces_files(tmp_path):
    client, _, path = _client(tmp_path)
    data_dir = Path(path).parent
    (data_dir / "credentials.json").write_text('{"ha_token": "first"}', encoding="utf-8")
    client.post("/setup/reset")
    # Mutate after the backup
    (data_dir / "config.yml").write_text("general:\n  wakeword: changed\n", encoding="utf-8")
    (data_dir / "credentials.json").write_text('{"ha_token": "mutated"}', encoding="utf-8")
    # Find the backup
    backups = client.get("/setup/backups").json()["backups"]
    name = backups[0]["name"]
    r = client.post("/setup/backups/restore", json={"name": name})
    assert r.status_code == 200
    assert "config.yml" in r.json()["restored"]
    assert (data_dir / "credentials.json").read_text() == '{"ha_token": "first"}'
    assert "wakeword: hey atticus" in (data_dir / "config.yml").read_text()


def test_restore_backup_rejects_unsafe_name(tmp_path):
    client, _, _ = _client(tmp_path)
    for bad in ("", "../etc", "2026-07-02", "name with space"):
        r = client.post("/setup/backups/restore", json={"name": bad})
        assert r.status_code == 400, bad
    r = client.post("/setup/backups/restore", json={"name": "2099-01-01T000000"})
    assert r.status_code == 404


def test_regen_cert_endpoint_enables_https_from_scratch(tmp_path):
    client, _, path = _client(tmp_path)
    r = client.post("/setup/regen-cert")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] and body["restart_required"]
    text = Path(path).read_text()
    assert "dashboard_ssl_certfile" in text and "dashboard_ssl_keyfile" in text
    certs_dir = Path(path).parent / "certs"
    assert (certs_dir / "dashboard.crt").is_file()
    assert (certs_dir / "dashboard.key").is_file()


def test_regen_cert_endpoint_overwrites_existing_pair(tmp_path):
    from core.tls_certs import ensure_self_signed_cert

    certs_dir = tmp_path / "certs"
    cert_path, key_path = ensure_self_signed_cert(str(certs_dir))
    original = Path(cert_path).read_bytes()

    cfg = tmp_path / "config.yml"
    cfg.write_text(
        f"general:\n  wakeword: hey atticus\n"
        f"  dashboard_ssl_certfile: {cert_path}\n"
        f"  dashboard_ssl_keyfile: {key_path}\n"
    )
    life = Lifecycle(phase=lc.NEEDS_SETUP, detail="first run")
    ctx = AppContext(lifecycle=life, config_path=str(cfg), downloader=None)
    client = TestClient(create_app(context=ctx))

    r = client.post("/setup/regen-cert")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] and body["restart_required"]
    assert Path(cert_path).read_bytes() != original


def test_test_llm_endpoint(tmp_path, monkeypatch):
    import core.llm_openai as llmo

    monkeypatch.setattr(llmo, "test_connection", lambda **kw: {"ok": True, "error": None})
    client, _, _ = _client(tmp_path)
    r = client.post(
        "/setup/test-llm", json={"base_url": "http://x/v1", "model": "m", "api_key": ""}
    )
    assert r.status_code == 200 and r.json()["ok"] is True


def test_models_endpoint_writes_openai_block(tmp_path):
    client, _, path = _client(tmp_path)
    r = client.post(
        "/setup/models",
        json={
            "models": {
                "asr": {"backend": "qwen"},
                "tts": {"backend": "qwen"},
                "llm": {"backend": "openai", "model": "gpt-x", "base_url": "http://x/v1"},
            }
        },
    )
    assert r.status_code == 200
    text = Path(path).read_text()
    assert "openai" in text and "gpt-x" in text and "http://x/v1" in text


def test_preflight_endpoint(tmp_path):
    client, _, _ = _client(tmp_path)
    body = client.get("/setup/preflight").json()
    assert "disk_free_gb" in body and "gpu" in body and "ram" in body and "tier_fit" in body
    assert "ram_gb" in body["tier_fit"][0]


def test_voices_endpoint_lists(tmp_path, monkeypatch):
    import core.voice_clone as vc

    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "atticus.wav").write_text("x")
    (voices / "atticus.txt").write_text("hi")
    monkeypatch.setattr(vc, "VOICES_DIR", str(voices))
    client, _, _ = _client(tmp_path)
    assert client.get("/setup/voices").json()["voices"] == ["atticus"]


def test_voice_save_without_generate_409(tmp_path):
    import core.voice_clone as vc

    vc._last = None
    client, _, _ = _client(tmp_path)
    assert client.post("/setup/voice/save", json={"name": "x"}).status_code == 409


def test_voice_preview_unloads_design_model(tmp_path, monkeypatch):
    import core.voice_clone as vc

    client, _, _ = _client(tmp_path)
    monkeypatch.setattr(vc, "generate", lambda *_args: (__import__("numpy").zeros(8), 24000))
    monkeypatch.setattr(vc, "audio_to_wav_bytes", lambda *_args: b"wav")
    unloaded = []
    monkeypatch.setattr(vc, "unload_model", lambda: unloaded.append(True))

    response = client.post("/setup/voice", json={"instruct": "warm voice"})

    assert response.status_code == 200
    assert unloaded == [True]


def test_restart_endpoint_reexecs(tmp_path, monkeypatch):
    import os
    import sys
    import time

    # CRITICAL: stub the actual restart so the test process isn't replaced/killed.
    calls = []
    monkeypatch.setattr(os, "execv", lambda *a: calls.append(a))
    monkeypatch.setattr(os, "_exit", lambda *a: calls.append(("_exit",)))
    client, _, _ = _client(tmp_path)
    r = client.post("/restart")
    assert r.status_code == 200 and r.json()["restarting"] is True
    time.sleep(1.0)  # let the scheduled restart thread fire (0.5s delay) under the stub
    assert calls and calls[0][0] == sys.executable  # re-exec'd the python interpreter


def test_voice_sample_serves_wav(tmp_path, monkeypatch):
    import server.routes_setup as setup_routes

    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "af_heart.wav").write_bytes(b"RIFFfakewav")
    monkeypatch.setattr(setup_routes, "_VOICES_DIR", voices)
    client, _, _ = _client(tmp_path)
    r = client.get("/voice/sample?name=af_heart")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    assert client.get("/voice/sample?name=missing").status_code == 404
    # Path-traversal / empty names are rejected before any file access.
    assert client.get("/voice/sample?name=../config").status_code == 400
    assert client.get("/voice/sample?name=").status_code == 400


def test_list_voices_default_txt_fallback(tmp_path):
    from core.voice_clone import list_voices

    (tmp_path / "af_heart.wav").write_bytes(b"x")  # no per-voice .txt
    (tmp_path / "atticus.wav").write_bytes(b"x")
    (tmp_path / "atticus.txt").write_text("hi")
    # No default.txt → only the .wav+.txt pair is usable.
    assert list_voices(str(tmp_path)) == ["atticus"]
    # default.txt present → every .wav lists; 'default' itself is not a voice.
    (tmp_path / "default.txt").write_text("shared transcript")
    assert list_voices(str(tmp_path)) == ["af_heart", "atticus"]
