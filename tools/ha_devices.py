"""Home Assistant devices implementation.

Uses ha_client as the single owner of configuration and resolution state.
"""

import json
import logging
import math
import re
from typing import Optional

from core.satellite_context import (
    current_satellite_ha_area,
    current_satellite_id,
    get_current_assistant,
)
from utils.response_language import response
from utils.value_parsing import parse_percentage

from . import ha_client as client
from .tool_registry import OutcomeText

logger = logging.getLogger(__name__)


def _failure(text: str, code: str, *, repair_hint: str | None = None, **values) -> OutcomeText:
    """Report a rejected operation without changing its existing observation."""
    return OutcomeText(text, success=False, code=code, values=values, repair_hint=repair_hint)

# Spoken color name → RGB. Hoisted out of `set_color` so the dict isn't
# rebuilt on every call.
_COLOR_MAP = {
    "red": [255, 0, 0],
    "green": [0, 255, 0],
    "blue": [0, 0, 255],
    "yellow": [255, 255, 0],
    "orange": [255, 165, 0],
    "purple": [128, 0, 128],
    "pink": [255, 192, 203],
    "white": [255, 255, 255],
    "warm white": [255, 244, 229],
    "cool white": [255, 255, 255],
    "cyan": [0, 255, 255],
    "magenta": [255, 0, 255],
}


def _light_rgb(color, **target):
    if not isinstance(color, str):
        return _failure(response("color_unreadable", color=color), "invalid_color", **target)
    name = color.lower().strip()
    if name in _COLOR_MAP:
        return _COLOR_MAP[name], response(f"color_{name.replace(' ', '_')}") or name
    if "," in color:
        try:
            rgb = [int(channel.strip()) for channel in color.split(",")]
        except ValueError:
            return _failure(response("color_unreadable", color=color), "invalid_color", **target)
        if len(rgb) != 3:
            return _failure(response("color_rgb_invalid"), "invalid_color", **target)
        return rgb, name
    return _failure(response("color_unknown", color=color), "invalid_color", **target)


# Per-satellite default HA area for lights (#14 6b). Deliberately scoped to
# lights only — locks/covers/fans/climate could theoretically want the same
# treatment later, but each needs its own bare-word recognition and, for
# locks especially, "the door" is often genuinely ambiguous even within one
# room. Extend one domain at a time if a real need shows up.
_LIGHT_WORDS = frozenset({"light", "lights", "lamp", "lamps"})
# A command naming "all"/"every" must never be scoped down to the satellite's
# own room — it's an explicit request for the whole house, and the existing
# alias/group resolution (e.g. a configured "all lights" group entity)
# already knows how to handle that; the area default must not intercept it.
_ALL_QUALIFIER_WORDS = frozenset({"all", "every", "everything"})


def _is_bare_light_phrase(key: str) -> bool:
    """True if `key` (already lowercased/filler-stripped) refers to lights in
    general with no specific room named and no "all"/"every" qualifier —
    e.g. "lights"/"lamps", but not "kitchen lights" or "all the lights". Only
    phrases like this are eligible for the satellite's default-area
    fallback; anything else (an explicit room, or an explicit "all") always
    goes through the pre-existing resolution unchanged.
    """
    tokens = key.split()
    if not tokens:
        return False
    if any(t in _ALL_QUALIFIER_WORDS for t in tokens):
        return False
    return all(t in _LIGHT_WORDS for t in tokens)


def _current_satellite_ha_area() -> Optional[str]:
    """The calling satellite's configured `ha_area`, or None if there isn't
    a live assistant, the satellite has disconnected, or no area is set."""
    # AgentLoop sets the area directly for this turn. Prefer that explicit
    # context over looking the session up through the global assistant registry.
    area = current_satellite_ha_area.get()
    if area is not None:
        return area or None
    assistant = get_current_assistant()
    if assistant is None:
        return None
    sid = current_satellite_id.get()
    if not sid:
        return None
    session = assistant.satellites.get(sid)
    if session is None:
        return None
    return session.ha_area


def _bare_light_area_entities(entity: str) -> Optional[tuple[list, str] | str]:
    """If `entity` is a bare lights phrase and the calling satellite has a
    configured `ha_area`, return `(light_entity_ids, area_display_name)` or
    a failure message. Returns None only when the area default doesn't apply.
    A configured but unavailable/empty room must not fall through to a fuzzy
    match for an unrelated light elsewhere in the house.
    """
    key = entity.lower().strip()
    for filler in client._LEADING_FILLERS:
        if key.startswith(filler):
            key = key[len(filler) :].strip()
            break
    if not _is_bare_light_phrase(key):
        return None

    ha_area = _current_satellite_ha_area()
    if not ha_area:
        return None
    # Browser satellites send a selected HA area_id from /ha/areas. Accept
    # that trusted ID directly when the local area-name cache isn't available;
    # malformed/stale IDs simply produce no entities from HA's template API.
    # A provisioned native location is a room name, not necessarily an ID.
    # Require an exact, unambiguous match: the general spoken-area resolver's
    # fuzzy match could otherwise turn "office" into the wrong office.
    area_id = ha_area
    if client._AREA_MAP:
        key = ha_area.strip().casefold()
        ids = [area for area in client._AREA_MAP if area.casefold() == key]
        if not ids:
            ids = [area for area, name in client._AREA_MAP.items() if name.casefold() == key]
        if len(ids) != 1:
            logger.debug("Satellite HA area %r is missing or ambiguous", ha_area)
            return _failure("I couldn't find the selected room. No command was sent. Please select the room again.", "area_not_found", area=ha_area)
        area_id = ids[0]

    raw = client._render_template(f"{{{{ area_entities({area_id!r}) | list | tojson }}}}")
    if raw is None:
        logger.debug("Could not list HA entities for satellite area %r", area_id)
        return _failure("I couldn't look up the lights in the selected room. No command was sent.", "area_lookup_failed", area=area_id)
    try:
        entity_ids = json.loads(raw)
    except (ValueError, TypeError):
        logger.debug("Could not parse HA area entities for satellite area %r: %r", area_id, raw)
        return _failure("I couldn't read the lights in the selected room. No command was sent.", "area_lookup_invalid", area=area_id)
    if not isinstance(entity_ids, list) or not all(isinstance(eid, str) for eid in entity_ids):
        return _failure("I couldn't read the lights in the selected room. No command was sent.", "area_lookup_invalid", area=area_id)

    lights = [
        eid
        for eid in entity_ids
        if client._domain_of(eid) == "light" and eid not in client._DENIED_ENTITIES
    ]
    if not lights:
        logger.debug("Satellite HA area %r has no controllable lights", area_id)
        return _failure("I couldn't find any lights available for control in the selected room. No command was sent.", "area_no_lights", area=area_id)
    area_name = client._AREA_MAP.get(area_id, ha_area)
    return lights, area_name


def _implicit_player(entity, entity_id):
    """A generic device request may have fuzzy-matched a restricted receiver."""
    if not entity_id.startswith("media_player."):
        return False
    from . import music_targets

    return entity_id in music_targets.explicit_only() and not music_targets.requires_name(entity)


@client.tool(
    name="turn_on",
    description="Turn on a device, light, switch, or other Home Assistant entity",
    aliases=["ha_turn_on", "switch_on", "turn_on_device"],
)
def turn_on(entity: str, brightness: Optional[int] = None) -> str:
    """Turn on a Home Assistant entity.

    Args:
        entity: Entity name or ID (e.g., 'living room lights', 'light.living_room')
        brightness: Optional brightness percentage (0-100) for lights
    """
    area_lights = _bare_light_area_entities(entity)
    if isinstance(area_lights, str):
        return area_lights
    if area_lights is not None:
        light_ids, area_name = area_lights
        data = {}
        success = response("device_room_on", area=area_name)
        if brightness is not None:
            data["brightness"] = int((brightness / 100) * 255)
            success = response("device_room_on_brightness", area=area_name, value=brightness)
        return client._call_service(
            "light", "turn_on", light_ids, data if data else None, success,
        )

    from core.personal_guidance import entity as preferred_entity

    entity_id = preferred_entity(entity, ("light", "switch", "fan", "media_player")) or client._resolve_entity(
        entity, domain="light")
    if _implicit_player(entity, entity_id):
        return _failure(response("music_target"), "music_target")
    domain = client._domain_of(entity_id)
    friendly = client._friendly_for(entity_id)

    data = {}
    success = response("device_on", target=friendly)
    if brightness is not None and domain == "light":
        data["brightness"] = int((brightness / 100) * 255)
        success = response("device_on_brightness", target=friendly, value=brightness)

    return client._call_service(domain, "turn_on", entity_id, data if data else None, success)


@client.tool(
    name="turn_off",
    description="Turn off a device, light, switch, or other Home Assistant entity",
    aliases=["ha_turn_off", "switch_off", "turn_off_device"],
)
def turn_off(entity: str) -> str:
    """Turn off a Home Assistant entity.

    Args:
        entity: Entity name or ID (e.g., 'living room lights', 'light.living_room')
    """
    area_lights = _bare_light_area_entities(entity)
    if isinstance(area_lights, str):
        return area_lights
    if area_lights is not None:
        light_ids, area_name = area_lights
        return client._call_service(
            "light", "turn_off", light_ids, success_message=response("device_room_off", area=area_name),
        )

    entity_id = client._resolve_entity(entity)
    if _implicit_player(entity, entity_id):
        return _failure(response("music_target"), "music_target")
    domain = client._domain_of(entity_id)
    friendly = client._friendly_for(entity_id)

    return client._call_service(domain, "turn_off", entity_id, success_message=response("device_off", target=friendly))


@client.tool(
    name="toggle",
    description="Toggle a Home Assistant entity on or off",
    aliases=["ha_toggle", "toggle_device"],
)
def toggle(entity: str) -> str:
    """Toggle a Home Assistant entity.

    Args:
        entity: Entity name or ID (e.g., 'living room lights', 'light.living_room')
    """
    area_lights = _bare_light_area_entities(entity)
    if isinstance(area_lights, str):
        return area_lights
    if area_lights is not None:
        light_ids, area_name = area_lights
        return client._call_service(
            "light", "toggle", light_ids, success_message=response("device_room_toggle", area=area_name),
        )

    entity_id = client._resolve_entity(entity)
    if _implicit_player(entity, entity_id):
        return _failure(response("music_target"), "music_target")
    domain = client._domain_of(entity_id)
    friendly = client._friendly_for(entity_id)

    return client._call_service(domain, "toggle", entity_id, success_message=response("device_toggle", target=friendly))


@client.tool(
    name="ha_set_brightness",
    description="Set the brightness of a light in Home Assistant",
    aliases=["ha_brightness", "ha_dim_light"],
)
def set_ha_brightness(entity: str, brightness: int | str) -> str:
    """Set the brightness of a light.

    Args:
        entity: Light entity name or ID
        brightness: Brightness percentage (0-100)
    """
    try:
        brightness = parse_percentage(brightness)
    except ValueError:
        return _failure(response("device_invalid_brightness"), "invalid_brightness", entity=entity)
    brightness_255 = int((brightness / 100) * 255)

    area_lights = _bare_light_area_entities(entity)
    if isinstance(area_lights, str):
        return area_lights
    if area_lights is not None:
        light_ids, area_name = area_lights
        return client._call_service(
            "light",
            "turn_on",
            light_ids,
            {"brightness": brightness_255},
            success_message=response("device_room_brightness", area=area_name, value=brightness),
        )

    entity_id = client._resolve_entity(entity, domain="light")
    friendly = client._friendly_for(entity_id)

    return client._call_service(
        "light",
        "turn_on",
        entity_id,
        {"brightness": brightness_255},
        success_message=response("device_brightness", target=friendly, value=brightness),
    )


@client.tool(
    name="ha_adjust_light_brightness",
    description="Adjust a light's brightness by a relative percentage",
)
def adjust_light_brightness(entity: str, step: int) -> str:
    """Adjust brightness relative to its current level, not an absolute level."""
    if type(step) is not int or not -100 <= step <= 100 or step == 0:
        return _failure(response("device_invalid_brightness"), "invalid_brightness", entity=entity)
    area_lights = _bare_light_area_entities(entity)
    if isinstance(area_lights, str):
        return area_lights
    target = area_lights[0] if area_lights is not None else client._resolve_entity(entity, domain="light")
    return client._call_service("light", "turn_on", target, {"brightness_step_pct": step},
                                success_message="Done.")


_SCOPED_CONTROL_ARGUMENTS = (
    "Pass [scope, location, domain, operation, value] in that order. "
    "Scope is 'area' or 'floor'; use the Home Assistant ID for that room or floor. "
    "Domain is 'light', 'switch', 'fan', or 'climate'. "
    "Operation is 'on'/'off' for lights, switches or fans, 'brightness' or "
    "'brightness_step' or 'color' for lights, or 'temperature' for climate. "
    "For absolute brightness, use a percentage (0–100) as value."
)


def _scoped_entity_ids(scope: str, location: str, domain: str) -> list[str]:
    lookup = client._area_entities if scope == "area" else client._floor_entities
    denied = client.get_denylist()
    return list(dict.fromkeys(
        entity for entity in lookup(location, domain)
        if client._domain_of(entity) == domain and entity not in denied
    ))


def _set_climate_target(
    target: str | list[str], name: str, temperature: float, hvac_mode: str | None = None,
) -> str:
    data = {"temperature": temperature}
    if hvac_mode:
        data["hvac_mode"] = hvac_mode.lower()
    result = client._call_service(
        "climate", "set_temperature", target, data,
        success_message=response("device_climate", target=name, value=temperature),
    )
    if not result.operation_outcome.success:
        return result

    # HA can return HTTP success even if the integration ignores or rounds a
    # request. Check the target temperature, not the current room reading.
    for entity_id in [target] if isinstance(target, str) else target:
        state = client._get_state(entity_id) or {}
        setpoint = (state.get("attributes") or {}).get("temperature")
        if (
            state.get("state") in (None, "unknown", "unavailable")
            or type(setpoint) not in (int, float)
            or not math.isclose(setpoint, temperature, rel_tol=0, abs_tol=1e-6)
        ):
            return _failure(
                response("device_climate", "error", target=name, value=temperature),
                "climate_setpoint_unconfirmed", **result.operation_outcome.values,
            )
    return result


@client.tool(
    name="ha_hassil_area",
    description="Control devices in one Home Assistant area or floor. " + _SCOPED_CONTROL_ARGUMENTS,
)
def hassil_area(scope: str, location: str, domain: str, operation: str, value=None) -> str:
    """Execute an explicitly scoped, allowlisted area/floor intent."""
    if domain not in ("light", "switch", "fan", "climate"):
        return _failure("That device type is not supported. No command was sent.", "unsupported_domain",
                        repair_hint=_SCOPED_CONTROL_ARGUMENTS, domain=domain)
    if isinstance(location, str) and scope == "area" and location in client._AREA_MAP:
        location_name = client._AREA_MAP[location]
    elif isinstance(location, str) and scope == "floor" and location in client._FLOOR_MAP:
        location_name = client._FLOOR_MAP[location]
    else:
        return _failure("I couldn't find that room or floor. No command was sent.", "location_not_found",
                        repair_hint=_SCOPED_CONTROL_ARGUMENTS, scope=scope, location=location)
    data = None
    success = "Done."
    if operation in ("on", "off") and domain in {"light", "switch", "fan"}:
        service = f"turn_{operation}"
    elif operation == "brightness" and domain == "light":
        try:
            percentage = parse_percentage(value)
        except (ValueError, OverflowError):
            return _failure("I couldn't read that brightness percentage. No command was sent.", "invalid_brightness",
                            repair_hint="Pass the requested brightness as a percentage from 0 to 100.", location=location)
        data = {"brightness": int(percentage * 255 / 100)}
        success = response("device_room_brightness", area=location_name, value=percentage)
        service = "turn_on"
    elif operation == "brightness_step" and domain == "light":
        if type(value) is not int or not -100 <= value <= 100 or value == 0:
            return _failure("I couldn't read that brightness change. No command was sent.", "invalid_brightness",
                            repair_hint="Pass the requested change as a nonzero signed percentage from -100 to 100.",
                            location=location)
        data = {"brightness_step_pct": value}
        service = "turn_on"
    elif operation == "color" and domain == "light":
        parsed = _light_rgb(value, location=location)
        if isinstance(parsed, OutcomeText):
            return parsed
        rgb, color = parsed
        data = {"rgb_color": rgb}
        success = response("device_room_color", area=location_name, color=color)
        service = "turn_on"
    elif operation == "temperature" and domain == "climate":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not -50 <= value <= 100:
            return _failure("I couldn't read that temperature. No command was sent.", "invalid_temperature",
                            repair_hint="Pass the requested temperature as a number from -50 to 100.", location=location)
        service = "set_temperature"
    else:
        return _failure("That operation is not supported. No command was sent.", "unsupported_operation",
                        repair_hint=_SCOPED_CONTROL_ARGUMENTS, operation=operation)
    entities = _scoped_entity_ids(scope, location, domain)
    if not entities:
        return _failure("I couldn't find any available devices there. No command was sent.",
                         "location_no_devices", scope=scope, location=location, domain=domain)
    if service == "set_temperature":
        return _set_climate_target(entities, location_name, value)
    return client._call_service(domain, service, entities, data, success)


@client.tool(
    name="ha_set_color",
    description="Set the color of a light in Home Assistant using color name or RGB",
    aliases=["ha_color", "change_light_color"],
)
def set_color(entity: str, color: str) -> str:
    """Set the color of a light.

    Args:
        entity: Light entity name or ID
        color: Color name (red, green, blue, etc.) or RGB as 'r,g,b'
    """
    parsed = _light_rgb(color, entity=entity)
    if isinstance(parsed, OutcomeText):
        return parsed
    rgb, color_name = parsed
    area_lights = _bare_light_area_entities(entity)
    if isinstance(area_lights, str):
        return area_lights
    if area_lights is not None:
        light_ids, area_name = area_lights
        return client._call_service(
            "light", "turn_on", light_ids, {"rgb_color": rgb},
            success_message=response("device_room_color", area=area_name, color=color_name),
        )
    entity_id = client._resolve_entity(entity, domain="light")
    friendly = client._friendly_for(entity_id)
    return client._call_service(
        "light",
        "turn_on",
        entity_id,
        {"rgb_color": rgb},
        success_message=response("device_color", target=friendly, color=color_name),
    )


@client.tool(
    name="ha_service",
    description="Call any Home Assistant service with custom data",
    aliases=["call_service", "ha_call"],
)
def call_ha_service(domain: str, service: str, entity: str, data: Optional[str] = None) -> str:
    """Call any Home Assistant service.

    Args:
        domain: Service domain (e.g., 'light', 'switch', 'climate')
        service: Service name (e.g., 'turn_on', 'set_temperature')
        entity: Entity ID to target
        data: Optional JSON string with additional service data
    """
    entity_id = client._resolve_entity(entity)

    if _implicit_player(entity, entity_id):
        return _failure(response("music_target"), "music_target")
    extra_data = None
    if data:
        try:
            extra_data = json.loads(data)
        except json.JSONDecodeError:
            # Replan rather than dead-end: a malformed JSON `data` arg is the
            # most fragile thing the SLM has to assemble here, so hand control
            # back so it can retry via a typed wrapper or apologise gracefully
            # (mirrors the other HA error paths' `Reactive question:` sentinel).
            return "Reactive question: " + response("ha_invalid_service_data", service=f"{domain}.{service}") + " Retry with a more specific tool if one fits, otherwise tell the user you couldn't complete that."

    friendly = client._friendly_for(entity_id)
    return client._call_service(
        domain,
        service,
        entity_id,
        extra_data,
        success_message=response("device_service_sent", service=service.replace('_', ' ').capitalize(), target=friendly),
    )


def _climate_name_matches(name: str) -> set[tuple[str, str]]:
    """Resolve a spoken name using only climate entities and registered locations."""
    aliases = {alias: [eid] for alias, eid in client._ENTITY_ALIASES.items()}
    aliases.update(client._ENTITY_ALIASES_MULTI)
    climate_names = {
        alias: {("entity", eid) for eid in ids if eid.startswith("climate.")}
        for alias, ids in aliases.items()
    }
    if climate_names.get(name):
        return climate_names[name]

    locations = [
        (scope, loc_id, label.lower())
        for scope, mapping in (("area", client._AREA_MAP), ("floor", client._FLOOR_MAP))
        for loc_id, label in mapping.items()
    ]
    exact = {(scope, loc_id) for scope, loc_id, label in locations if name in (loc_id.lower(), label)}
    if exact:
        return exact

    # A short room name ("living") can be resolved if it is unambiguous.
    # Do not inherit the general resolver's shortest-name or first-match tie breaks.
    words = set(name.split())
    nearby = {(scope, loc_id) for scope, loc_id, label in locations if words <= set(label.split())}
    if nearby:
        return nearby
    return {match for alias, matches in climate_names.items() if words <= set(alias.split()) for match in matches}


@client.tool(
    name="ha_set_climate",
    description="Set the target temperature of a Home Assistant AC or thermostat by device, room, or floor",
    aliases=["ha_climate", "ha_thermostat"],
)
def set_climate(entity: str, temperature: float, hvac_mode: Optional[str] = None) -> str:
    """Set climate/thermostat temperature.

    Args:
        entity: Climate entity name or ID, or Home Assistant room or floor name
        temperature: Target temperature
        hvac_mode: Optional HVAC mode (heat, cool, auto, off). Omit to keep the current mode.
    """
    if type(temperature) not in (int, float) or not math.isfinite(temperature):
        return _failure("I couldn't read that temperature. No command was sent.", "invalid_temperature", entity=entity)

    key = entity.strip().lower()
    for filler in client._LEADING_FILLERS:
        if key.startswith(filler):
            key = key[len(filler):].strip()
            break
    explicit_id = re.fullmatch(r"\w+\.\w+", key)
    if not key or (explicit_id and not key.startswith("climate.")):
        return _failure("Please name a thermostat, AC, room, or floor. No command was sent.",
                        "invalid_climate_target", entity=entity)
    matches = {("entity", key)} if explicit_id else _climate_name_matches(key)
    if len(matches) > 1:
        return _failure(f"More than one climate target matches {entity}. Which thermostat or AC do you mean?",
                        "ambiguous_climate_target", entity=entity)
    # Preserve direct IDs and verified slug lookups for devices without a matching name.
    scope, target = next(iter(matches), ("entity", f"climate.{key.replace(' ', '_')}"))
    if scope == "entity":
        return _set_climate_target(target, client._friendly_for(target), temperature, hvac_mode)
    targets = _scoped_entity_ids(scope, target, "climate")
    name = (client._AREA_MAP if scope == "area" else client._FLOOR_MAP).get(target, entity)
    if not targets:
        return _failure(f"I couldn't find an AC or thermostat available for voice control in {name}. No command was sent.",
                        "location_no_devices", scope=scope, location=target, domain="climate")
    return _set_climate_target(targets, name, temperature, hvac_mode)


@client.tool(
    name="ha_lock", description="Lock a lock entity in Home Assistant", aliases=["lock_door"]
)
def lock(entity: str) -> str:
    """Lock a lock entity.

    Args:
        entity: Lock entity name or ID
    """
    entity_id = client._resolve_entity(entity, domain="lock")
    friendly = client._friendly_for(entity_id)
    return client._call_service("lock", "lock", entity_id, success_message=response("device_locked", target=friendly))


@client.tool(
    name="ha_unlock", description="Unlock a lock entity in Home Assistant", aliases=["unlock_door"]
)
def unlock(entity: str) -> str:
    """Unlock a lock entity.

    Args:
        entity: Lock entity name or ID
    """
    entity_id = client._resolve_entity(entity, domain="lock")
    friendly = client._friendly_for(entity_id)
    return client._call_service("lock", "unlock", entity_id, success_message=response("device_unlocked", target=friendly))


# `valve.*` entities (smart water/gas shutoffs) use their own domain and
# service names but the same open/close/stop/position shape as `cover.*`
# (blinds, garages) — one set of tools handles both rather than duplicating
# every verb under a second "valve" name.
_COVER_LIKE_SERVICES = {
    "cover": {
        "open": "open_cover",
        "close": "close_cover",
        "stop": "stop_cover",
        "set_position": "set_cover_position",
    },
    "valve": {
        "open": "open_valve",
        "close": "close_valve",
        "stop": "stop_valve",
        "set_position": "set_valve_position",
    },
}


def _cover_like_domain(entity_id: str) -> str:
    return "valve" if entity_id.startswith("valve.") else "cover"


@client.tool(
    name="ha_open_cover",
    description="Open a cover, blind, garage door, or valve in Home Assistant",
    aliases=["ha_open", "open_blind", "open_garage", "open_valve"],
)
def open_cover(entity: str) -> str:
    """Open a cover or valve entity (blinds, garage door, water/gas valve, etc.).

    Args:
        entity: Cover or valve entity name or ID
    """
    entity_id = client._resolve_entity(entity, domain="cover")
    domain = _cover_like_domain(entity_id)
    friendly = client._friendly_for(entity_id)
    return client._call_service(
        domain,
        _COVER_LIKE_SERVICES[domain]["open"],
        entity_id,
        success_message=response("device_opened", target=friendly),
    )


@client.tool(
    name="ha_close_cover",
    description="Close a cover, blind, garage door, or valve in Home Assistant",
    aliases=["ha_close", "close_blind", "close_garage", "close_valve"],
)
def close_cover(entity: str) -> str:
    """Close a cover or valve entity (blinds, garage door, water/gas valve, etc.).

    Args:
        entity: Cover or valve entity name or ID
    """
    entity_id = client._resolve_entity(entity, domain="cover")
    domain = _cover_like_domain(entity_id)
    friendly = client._friendly_for(entity_id)
    return client._call_service(
        domain,
        _COVER_LIKE_SERVICES[domain]["close"],
        entity_id,
        success_message=response("device_closed", target=friendly),
    )


@client.tool(
    name="ha_stop_cover",
    description="Stop a moving cover, blind, garage door, or valve in Home Assistant",
    aliases=["stop_cover", "halt_cover", "stop_blind", "stop_garage", "stop_valve"],
)
def stop_cover(entity: str) -> str:
    """Halt a cover or valve entity mid-travel.

    Args:
        entity: Cover or valve entity name or ID
    """
    entity_id = client._resolve_entity(entity, domain="cover")
    domain = _cover_like_domain(entity_id)
    friendly = client._friendly_for(entity_id)
    return client._call_service(
        domain,
        _COVER_LIKE_SERVICES[domain]["stop"],
        entity_id,
        success_message=response("device_stopped", target=friendly),
    )


@client.tool(
    name="ha_set_cover_position",
    description=(
        "Set a cover, blind, or valve to a specific position in Home Assistant "
        "(0 = fully closed, 100 = fully open) — for a partial position like "
        "'halfway'; use ha_open_cover/ha_close_cover for a full open or close."
    ),
    aliases=["set_cover_position", "set_blind_position", "cover_position"],
)
def set_cover_position(entity: str, position: int) -> str:
    """Set a cover or valve entity to an exact position.

    Args:
        entity: Cover or valve entity name or ID
        position: Target position 0-100 (0 closed, 100 fully open)
    """
    entity_id = client._resolve_entity(entity, domain="cover")
    domain = _cover_like_domain(entity_id)
    friendly = client._friendly_for(entity_id)
    pct = max(0, min(100, int(position)))
    return client._call_service(
        domain,
        _COVER_LIKE_SERVICES[domain]["set_position"],
        entity_id,
        {"position": pct},
        success_message=response("device_position", target=friendly, value=pct),
    )


@client.tool(
    name="ha_set_fan_speed",
    description="Set a fan's speed as a percentage (0-100) in Home Assistant",
    aliases=["set_fan_speed", "fan_speed"],
)
def set_fan_speed(entity: str, speed: int) -> str:
    """Set a fan entity's speed.

    Args:
        entity: Fan entity name or ID
        speed: Speed percentage 0-100 (0 turns the fan off)
    """
    entity_id = client._resolve_entity(entity, domain="fan")
    friendly = client._friendly_for(entity_id)
    pct = max(0, min(100, int(speed)))
    return client._call_service(
        "fan",
        "set_percentage",
        entity_id,
        {"percentage": pct},
        success_message=response("device_fan_speed", target=friendly, value=pct),
    )


# vacuum.* actions that share one entity/target — a single parameterised tool
# instead of five near-identical start/pause/stop/dock/locate tools.
_VACUUM_ACTIONS = {
    "start": ("start", "Started {friendly}"),
    "resume": ("start", "Resumed {friendly}"),
    "pause": ("pause", "Paused {friendly}"),
    "stop": ("stop", "Stopped {friendly}"),
    "dock": ("return_to_base", "Sending {friendly} to dock"),
    "return_to_base": ("return_to_base", "Sending {friendly} to dock"),
    "locate": ("locate", "Locating {friendly}"),
}


@client.tool(
    name="ha_vacuum",
    description=(
        "Control a robot vacuum in Home Assistant. action: 'start', 'pause', "
        "'stop', 'dock' (return to base/charging), or 'locate' (make it beep "
        "so it can be found)."
    ),
    aliases=["vacuum", "start_vacuum", "stop_vacuum", "dock_vacuum", "run_vacuum"],
)
def ha_vacuum(entity: str, action: str = "start") -> str:
    """Control a robot vacuum.

    Args:
        entity: Vacuum entity name or ID
        action: "start" (default), "pause", "stop", "dock", or "locate"
    """
    entity_id = client._resolve_entity(entity, domain="vacuum")
    friendly = client._friendly_for(entity_id)
    key = action.lower().strip().replace(" ", "_")
    if key not in _VACUUM_ACTIONS:
        return response("vacuum_invalid", action=action)
    service, _ = _VACUUM_ACTIONS[key]
    return client._call_service(
        "vacuum", service, entity_id,
        success_message=response(f"vacuum_{'dock' if key == 'return_to_base' else key}", target=friendly)
    )


@client.tool(
    name="ha_run_script",
    description="Run a Home Assistant script or automation",
    aliases=["ha_script", "run_automation"],
)
def run_script(script_name: str) -> str:
    """Run a Home Assistant script.

    Args:
        script_name: Script entity ID or name (e.g., 'script.bedtime' or 'bedtime')
    """
    entity_id = client._resolve_entity(script_name, domain="script")
    friendly = client._friendly_for(entity_id)
    return client._call_service(
        "script", "turn_on", entity_id, success_message=response("device_script", target=friendly)
    )


@client.tool(
    name="ha_activate_scene",
    description="Activate a Home Assistant scene",
    aliases=["ha_scene", "set_scene"],
)
def activate_scene(scene_name: str) -> str:
    """Activate a Home Assistant scene.

    Args:
        scene_name: Scene entity ID or name (e.g., 'scene.movie_time' or 'movie time')
    """
    entity_id = client._resolve_entity(scene_name, domain="scene")
    friendly = client._friendly_for(entity_id)
    return client._call_service(
        "scene", "turn_on", entity_id, success_message=response("device_scene", target=friendly)
    )
