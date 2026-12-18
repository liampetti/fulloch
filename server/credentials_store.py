"""Atomic JSON credentials store for data/credentials.json.

All runtime secrets live in one file inside the ./data Docker volume.
Copying the data folder transfers everything to a new machine — no hunting
for scattered .env files.

Credentials map to os.environ names injected at startup via inject_env():
  ha_token              → HA_TOKEN
  llm_api_key           → LLM_API_KEY
  dashboard_password    → DASHBOARD_PASSWORD
  obsidian_token        → OBSIDIAN_TOKEN
  spotify_client_id     → SPOTIFY_CLIENT_ID
    spotify_client_secret → SPOTIFY_CLIENT_SECRET
    spotify_refresh_token → SPOTIFY_REFRESH_TOKEN
    hf_token              → HF_TOKEN

`integration_tokens` is intentionally read directly by the integration API as
a JSON list; it has no environment-variable equivalent.

System-level env vars (Docker compose, shell exports) always take precedence —
inject_env() uses os.environ.setdefault() and never overwrites existing values.

`DEFAULT_PATH` is deliberately a plain relative path, re-resolved against the
process's cwd on every read/write rather than baked in at import time — the
test suite relies on this, sandboxing it per-test with `monkeypatch.chdir()`
rather than a global override (unlike `tools._config`, which loads its config
dict once at import and so takes a `FULLOCH_CONFIG_PATH` env override instead).
"""

import json
import logging
import os
import secrets
import tempfile
import threading
from pathlib import Path

logger = logging.getLogger(__name__)
_WRITE_LOCK = threading.RLock()

DEFAULT_PATH = "./data/credentials.json"

# Maps JSON keys → os.environ names.
_ENV_MAP: dict[str, str] = {
    "ha_token": "HA_TOKEN",
    "llm_api_key": "LLM_API_KEY",
    "dashboard_password": "DASHBOARD_PASSWORD",
    "obsidian_token": "OBSIDIAN_TOKEN",
    "spotify_client_id": "SPOTIFY_CLIENT_ID",
    "spotify_client_secret": "SPOTIFY_CLIENT_SECRET",
    "spotify_refresh_token": "SPOTIFY_REFRESH_TOKEN",
    "hf_token": "HF_TOKEN",
    "semantic_scholar_api_key": "SEMANTIC_SCHOLAR_API_KEY",
    "wolfram_app_id": "WOLFRAM_APP_ID",
    "serpapi_api_key": "SERPAPI_API_KEY",
}


def load(path: str = DEFAULT_PATH) -> dict:
    """Return the parsed credentials dict (empty dict if file absent or unreadable)."""
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text()) or {}
    except Exception as e:
        logger.warning("Could not read %s: %s", path, e)
        return {}


def inject_env(path: str = DEFAULT_PATH) -> None:
    """Load credentials.json and inject into os.environ via setdefault (no overwrite)."""
    creds = load(path)
    for key, env_name in _ENV_MAP.items():
        value = creds.get(key, "")
        if value:
            os.environ.setdefault(env_name, str(value))


def set_credential(key: str, value: str, path: str = DEFAULT_PATH) -> None:
    """Set/replace a single credential atomically and reflect into os.environ."""
    with _WRITE_LOCK:
        p = Path(path)
        creds = load(path)
        creds[key] = value
        _write(creds, p)
        env_name = _ENV_MAP.get(key)
        if env_name:
            os.environ[env_name] = value
    logger.debug("Credential '%s' updated", key)


def create_integration_token(path: str = DEFAULT_PATH) -> str:
    """Create a separate HA integration credential without replacing existing tokens."""
    with _WRITE_LOCK:
        p = Path(path)
        # Never overwrite an unreadable or malformed credentials file.
        if p.exists():
            creds = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(creds, dict):
                raise ValueError("credentials file must contain an object")
        else:
            creds = {}
        tokens = creds.get("integration_tokens", [])
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise ValueError("integration_tokens must be a list of strings")
        token = secrets.token_urlsafe(32)
        creds["integration_tokens"] = [*tokens, token]
        _write(creds, p)
        return token


def get_credential(key: str, path: str = DEFAULT_PATH) -> str:
    """Read a single credential value (empty string if absent)."""
    return load(path).get(key, "")


def endpoint_key(key: str, url: str, creds: dict | None = None) -> str:
    """A saved key belongs to both the stable row ID and the exact destination."""
    creds = load() if creds is None else creds
    saved = creds.get("llm_endpoints", {}).get(key, {})
    return saved.get("key", "") if saved.get("url") == url.rstrip("/") else ""


def legacy_endpoint_key(llm: dict, url: str) -> str:
    from core.llm_openai import DEFAULT_BASE_URL
    from core.url_utils import normalize_url

    old_url = normalize_url(llm.get("base_url") or DEFAULT_BASE_URL)
    if llm.get("backend") in ("external", "openai") and old_url == url.rstrip("/"):
        return os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or get_credential("llm_api_key")
    return ""


def save_priority(models: dict, keys: dict[str, str], config_path: str) -> None:
    """Commit validated settings and keep only credentials for retained endpoints."""
    from core.backends import resolve_models

    from .config_store import read_config, write_models

    llm = models.get("llm")
    if not isinstance(llm, dict) or "priority" not in llm:
        write_models(models, config_path)
        return
    with _WRITE_LOCK:
        previous = read_config(config_path).get("models") or {}
        old_llm = previous.get("llm") or {}
        path = Path(DEFAULT_PATH)
        creds = json.loads(path.read_text()) if path.exists() else {}
        saved = {}
        for tier in resolve_models({"llm": llm})["llm"]["priority"]:
            if tier["backend"] != "openai":
                continue
            key, url = tier["id"], tier["opts"]["base_url"].rstrip("/")
            if key in keys:
                value = keys[key].strip()
            elif key == "legacy-api" and "priority" not in old_llm:
                value = legacy_endpoint_key(old_llm, url)
            else:
                value = endpoint_key(key, url, creds)
            if value:
                saved[key] = {"url": url, "key": value}
        if saved == creds.get("llm_endpoints", {}):
            write_models(models, config_path)
            return
        _write({**creds, "llm_endpoints": saved}, path)
        try:
            write_models(models, config_path)
        except Exception:
            _write(creds, path)
            raise


def _write(creds: dict, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(creds, f, indent=2)
            f.write("\n")
        os.replace(tmp, str(p))
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
