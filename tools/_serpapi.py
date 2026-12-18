"""Shared credential and request boundary for SerpApi tools."""

import os
from urllib.parse import parse_qs, urlsplit

import requests

from server.credentials_store import get_credential
from utils.local_time import now
from utils.response_language import response

from ._config import config
from .tool_registry import ThinkingResult

API_URL = "https://serpapi.com/search.json"


def api_key() -> str:
    settings = config.get("serpapi")
    if settings is not None and (not isinstance(settings, dict) or settings.get("enabled", True) is not True):
        return ""
    return (os.environ.get("SERPAPI_API_KEY") or get_credential("serpapi_api_key") or "").strip()


def search(engine: str, params: dict, *, fresh: bool = False) -> dict:
    key = api_key()
    if not key:
        raise ValueError("SerpApi is disabled or has no key")
    result = requests.get(
        API_URL, params={**params, "engine": engine, "api_key": key, "no_cache": str(fresh).lower()},
        timeout=(2, 5), allow_redirects=False,
    )
    result.raise_for_status()
    data = result.json()
    if result.status_code != 200 or not isinstance(data, dict) or data.get("error"):
        raise ValueError("No usable SerpApi response")
    return data


def available() -> bool:
    return bool(api_key())


def text(value, limit: int = 160) -> str:
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def public_url(value) -> str:
    if not isinstance(value, str) or len(value) > 2500:
        return ""
    try:
        parsed = urlsplit(value)
        if (parsed.scheme in {"http", "https"} and parsed.hostname and not parsed.username
                and not parsed.password and not parsed.hostname.endswith("serpapi.com")
                and not {"api_key", "serpapi_api_key"}.intersection(key.casefold() for key in parse_qs(parsed.query))):
            return value
    except ValueError:
        pass
    return ""


def failure(status: str, scope: str) -> ThinkingResult:
    return ThinkingResult(response("agent_live_lookup_unavailable"), status=status, scope=scope)


def sourced_result(provider: str, query: str, sources: list[dict], *, note: str = "",
                   artifact_type: str = "web_research") -> ThinkingResult:
    if not sources:
        return failure("rejected", f"{provider} returned no matching records.")
    retrieved_at = now().isoformat(timespec="seconds")
    records = [
        {**item, "host": provider, "retrieved_at": retrieved_at}
        for item in sources
    ]
    details = "\n".join(item["evidence"] for item in records)
    return ThinkingResult(
        f"{note}\n{details}" if note else details,
        scope=f"{provider}: {len(records)} matching records retrieved at {retrieved_at}.",
        evidence={"sources": records, "note": note},
        artifact={"type": artifact_type, "query": query[:160],
                  "sources": [item for item in records if item.get("url")][:3]},
    )
