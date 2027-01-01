"""Create a confirmed automation in Home Assistant (Phase 4 automation spike).

HA's documented REST API cannot create automations. The UI-managed config
endpoint ``POST /api/config/automation/config/{entity_id}`` is what the HA
frontend itself uses and accepts Fulloch's long-lived token, but it is
undocumented and its shape has shifted between HA releases — so this path is:

* opt-in (``proactive.create_automations``, default false),
* always verified by reading the complete configuration back, and
* reports ambiguous writes separately from definite refusals.

Nothing is created silently: the caller only reaches here after the user
explicitly confirmed the card, and a failure degrades to the draft-and-guide
flow rather than pretending success.
"""

import logging
import re
from hashlib import sha256

logger = logging.getLogger("fulloch.ha_automation")

MAX_YAML_CHARS = 8000


def _slugify(text: str) -> str:
    # HA entity ids are underscore-separated; keep the slug conservative.
    slug = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return slug[:48] or "automation"


def allowed_target(entity):
    from . import ha_client

    return (isinstance(entity, str) and bool(re.fullmatch(r"(light|switch|fan)\.[a-z0-9_]+", entity))
            and entity not in ha_client.get_denylist()
            and any(row["entity_id"] == entity and not row["denied"] for row in ha_client.list_entities()))


def valid_config(parsed):
    if set(parsed) != {"alias", "trigger", "action"}:
        return False
    triggers, actions = parsed["trigger"], parsed["action"]
    if not all(isinstance(items, list) and len(items) == 1 and isinstance(items[0], dict)
               for items in (triggers, actions)):
        return False
    trigger, action = triggers[0], actions[0]
    at = trigger.get("at")
    target = action.get("target")
    if (trigger != {"platform": "time", "at": at} or not isinstance(at, str)
            or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d(?::00)?", at)
            or not isinstance(target, dict) or set(target) != {"entity_id"}
            or set(action) != {"service", "target"}):
        return False
    entity = target["entity_id"]
    return allowed_target(entity) and action["service"] in (
        entity.split(".")[0] + ".turn_on", entity.split(".")[0] + ".turn_off")


def create_automation_from_yaml(card: dict, yaml_text: str) -> tuple[bool | None, str]:
    """None means a write might have succeeded. Never suggest blindly retrying it."""
    if not isinstance(yaml_text, str) or not yaml_text.strip():
        return False, "the automation YAML is empty"
    if len(yaml_text) > MAX_YAML_CHARS:
        return False, "the automation YAML is too long"

    try:
        import yaml
    except ImportError:
        return False, "YAML parsing is unavailable"
    try:
        parsed = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        return False, f"the automation YAML could not be parsed: {exc}"
    if not isinstance(parsed, dict) or not parsed:
        return False, "the automation YAML is not a mapping"
    if not isinstance(parsed.get("alias"), str) or not parsed["alias"].strip():
        return False, "the automation needs an alias"

    try:
        from .ha_client import HA_TOKEN, _get, _post
    except ImportError:
        return False, "the Home Assistant client is unavailable"
    if not HA_TOKEN:
        return False, "no Home Assistant token is configured"

    if not valid_config(parsed):
        return False, "unsupported or blocked automation configuration"
    suffix = sha256(str(card["id"]).encode()).hexdigest()[:16]
    config_path = f"/api/config/automation/config/fulloch_{_slugify(card.get('title', ''))}_{suffix}"

    try:
        response = _post(config_path, json=parsed)
        if response.status_code not in (200, 201):
            return (False if response.status_code in (400, 401, 403, 404, 405, 422) else None), (
                f"Home Assistant refused the automation "
                f"(HTTP {response.status_code})"
            )
    except Exception as exc:
        return None, f"the automation could not be submitted reliably: {type(exc).__name__}"

    # Read it back and compare the entire definition — the endpoint is
    # undocumented, so we never trust a 200 on its own.
    try:
        check = _get(config_path)
        if check.status_code != 200:
            return None, "the automation was submitted but could not be read back"
        readback = check.json()
    except Exception:
        return None, "the automation was submitted but the read-back failed"

    key = config_path.rsplit("/", 1)[-1]
    if (not isinstance(readback, dict) or readback.get("id", key) != key
            or {k: v for k, v in readback.items() if k != "id"} != parsed):
        return None, "the read-back did not match the submitted automation"

    logger.info("Created automation at %s in Home Assistant", config_path)
    return True, (
        f"Created the automation '{parsed['alias']}' in Home Assistant and verified its configuration. "
        "Open Settings → Automations & Scenes to inspect, edit, disable or remove it."
    )
