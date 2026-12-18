"""Resolve discovered light targets and build scope-preserving tool actions."""

ENGLISH_LIGHT_OPERATIONS = {"light_brightness": "light_brightness", "color": "light_color"}


def resolve_light_target(name, *, scope=None):
    """Return (scope, ID), a clarification/failure reply, or no exact match."""
    from tools import ha_client
    from utils.response_language import response

    key = name.strip().casefold()
    if not key or not ha_client._loaded:
        return None
    matches = []
    if scope in (None, "location", "area"):
        matches.extend(("area", identifier) for identifier, label in ha_client._AREA_MAP.items()
                       if key in (identifier.casefold(), (label or "").casefold()))
    if scope in (None, "location", "floor"):
        matches.extend(("floor", identifier) for identifier, label in ha_client._FLOOR_MAP.items()
                       if key in (identifier.casefold(), (label or "").casefold()))
    if scope in (None, "entity"):
        aliases = dict(ha_client._ENTITY_ALIASES_MULTI)
        for alias, identifier in ha_client._ENTITY_ALIASES.items():
            aliases.setdefault(alias, [identifier])
        for alias, ids in aliases.items():
            matches.extend(("entity", identifier) for identifier in ids
                           if alias.casefold() == key or identifier.casefold() == key)
    matches = list(dict.fromkeys(matches))
    if len(matches) > 1:
        return response("light_target_ambiguous", target=name)
    if not matches:
        return None
    kind, identifier = matches[0]
    if kind == "entity":
        if identifier.startswith("light.") and identifier in ha_client.get_denylist():
            return response("light_target_denied", target=name)
    return kind, identifier


def light_action(scope, target, operation, value=None):
    """Keep target resolution independent of the requested light operation."""
    if scope in {"area", "floor"}:
        return {"intent": "ha_hassil_area", "args": [scope, target, "light", operation, value]}
    tool = {
        "on": "turn_on", "off": "turn_off", "brightness": "ha_set_brightness",
        "brightness_step": "ha_adjust_light_brightness", "color": "ha_set_color",
    }[operation]
    return {"intent": tool, "args": [target] if value is None else [target, value]}
