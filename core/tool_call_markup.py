"""Convert leaked tool-call markup into Fulloch's JSON action format.

Qwen4-class models trained on XML function calling can, when sampling drifts,
emit their native tool-call syntax (``<tool_call><function=name>`` …) instead
of the JSON action object the agent loop expects. On 2026-12-23 such an
emission reached the user verbatim. The dialect is simple and mirrors the
server's own chat template, so a small regex converter can usually salvage the
model's intent for free — no repair round-trip, nothing raw spoken.

Anything unparseable returns ``None`` so callers fall back: the transport
runs its JSON repair round-trip, and the parser refuses to turn markup into a
reply. Never raises on malformed input.
"""

import json
import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Cheap presence check: tool_call fences and the opening/closing tags of the
# known dialects (Qwen4 ``<function=``/``<parameter=``, Hermes
# ``⟨/?tool_call⟩``, antml ``<invoke name=``). Deliberately narrow so ordinary
# prose (URLs, "<3", the word "function") never matches.
_MARKUP_HINT_RE = re.compile(
    r"</?\s*tool_call\s*>|⟨/?tool_call⟩|</?\s*(?:function|parameter|argument|invoke)[\s=>/]",
    re.IGNORECASE,
)

# <function=NAME>…</function>, <function name="NAME">…</function>,
# <invoke name="NAME">…</invoke>. Names are plain identifiers.
_FUNCTION_RE = re.compile(
    r"<\s*(?:function|invoke)\s*(?:=|\bname\s*=)\s*[\"']?([A-Za-z0-9_.\-]+)[\"']?\s*>"
    r"(.*?)<\s*/\s*(?:function|invoke)\s*>",
    re.IGNORECASE | re.DOTALL,
)

# <parameter=KEY>VALUE</parameter>, <parameter name="KEY">, <argument name="KEY">.
_PARAMETER_RE = re.compile(
    r"<\s*(?:parameter|argument)\s*(?:=|\bname\s*=)\s*[\"']?([A-Za-z0-9_.\-]+)[\"']?\s*>"
    r"(.*?)<\s*/\s*(?:parameter|argument)\s*>",
    re.IGNORECASE | re.DOTALL,
)

# Full blocks and orphan fragments, for the never-leak prose guard. Blocks
# come first (a complete block wins over its orphan fragments); the orphan
# opening-tag pattern stops at a newline so a truncated tag cannot swallow
# the rest of a reply.
_MARKUP_STRIP_RE = re.compile(
    r"<\s*(?:function|invoke|parameter|argument)\b[^<>]*?>.*?<\s*/\s*(?:function|invoke|parameter|argument)\s*>"
    r"|</?\s*(?:tool_call|function|invoke|parameter|argument)\s*>"
    r"|<\s*(?:tool_call|function|invoke|parameter|argument)\b[^\n<>]*>?"
    r"|⟨/?tool_call⟩",
    re.IGNORECASE | re.DOTALL,
)

# parse_model_emission caps plans at three actions; do not convert more.
_MAX_ACTIONS = 3


def has_tool_call_markup(text: Optional[str]) -> bool:
    """True when *text* contains tool-call fences or known dialect tags."""
    return bool(text) and _MARKUP_HINT_RE.search(text) is not None


def _parse_value(raw: str) -> Any:
    """Parameter values arrive as strings; lift JSON literals so numbers,
    booleans and containers keep their type (argument coercion handles the
    rest, and plain text stays plain text)."""
    value = raw.strip()
    if not value:
        return ""
    try:
        return json.loads(value)
    except ValueError:
        return value


def _args_from(params: dict) -> Any:
    """One parameter becomes a positional list; several become a kwargs dict
    (the coercion layer preserves either shape downstream)."""
    if not params:
        return []
    if len(params) == 1:
        return [next(iter(params.values()))]
    return dict(params)


def convert_tool_call_markup(text: Optional[str]) -> Optional[dict]:
    """Convert XML tool-call markup into ``{"actions": [...]}``.

    Returns None when *text* holds no complete, recognisable call — callers
    treat that as "not salvageable" and fall back (repair round-trip, or a
    repeat request rather than a markup reply).
    """
    if not has_tool_call_markup(text):
        return None
    actions = []
    capped = False
    for match in _FUNCTION_RE.finditer(text):
        if len(actions) >= _MAX_ACTIONS:
            capped = True
            break
        name, body = match.group(1), match.group(2)
        params = {}
        for param in _PARAMETER_RE.finditer(body):
            params.setdefault(param.group(1), _parse_value(param.group(2)))
        if not params:
            # Hermes JSON-arguments variant: the block body is a JSON object
            # of parameters, already typed.
            stripped = body.strip()
            if stripped.startswith("{"):
                try:
                    parsed = json.loads(stripped)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    params = {str(key): value for key, value in parsed.items()}
        actions.append({"intent": name, "args": _args_from(params)})
    if not actions:
        return None
    if capped:
        logger.info("Tool-call markup held more than %d calls; converted the first %d",
                    _MAX_ACTIONS, len(actions))
    return {"actions": actions}


def strip_tool_call_markup(text: str) -> str:
    """Remove tool-call fences/blocks from prose so raw markup is never spoken
    or displayed. Returns the cleaned text (may be empty)."""
    if not text:
        return text or ""
    cleaned = _MARKUP_STRIP_RE.sub("", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()
