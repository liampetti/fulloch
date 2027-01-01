"""Resolve one Music Assistant player or synchronized group per request."""

import re
import threading
import time

from core.satellite_context import (
    current_conversation_id,
    current_satellite_id,
    current_user_identity,
)

from . import ha_client as ha
from .ha_devices import _current_satellite_ha_area

EVERYWHERE = {"everywhere", "all", "every room", "every speaker", "all speakers", "whole house"}
EXCLUDED_DESTINATION = re.compile(r"\b(?:not|never|except|avoid|don't)\s+(?:in|on)\b", re.I)
_recent = {}
_lock = threading.Lock()


def _context():
    user = current_user_identity.get()
    return (current_satellite_id.get(), current_conversation_id.get(),
            _current_satellite_ha_area(), user.user_id if user else None)


def remember(player):
    """Scope follow-ups to the caller; never maintain a house-wide last player."""
    key = _context()
    if not (key[0] or key[1] or key[3]):
        return
    with _lock:
        if len(_recent) >= 256:
            _recent.pop(next(iter(_recent)))
        _recent[key] = (time.monotonic() + 900, player)


def clear_history():
    with _lock:
        _recent.clear()


def _unique(players):
    return next(iter(players)) if len(players) == 1 else None


def _key(name):
    return " ".join(re.findall(r"[^\W_]+", name.casefold())).removeprefix("the ")


def _named(name, players):
    if name.startswith("media_player."):
        return {ha.MUSIC_ORIGINALS.get(name, name)} & players
    key = _key(name)
    key = re.sub(r" (?:speaker|receiver)$", "", key)
    matches = {p for p in players if key in (_key(ha._friendly_for(p)), _key(p.split(".")[-1]))}
    # A spoken model prefix ("VSX" for "VSX-924") must be unique too.
    if not matches and re.fullmatch(r"[a-z]{3,}", key):
        matches = {p for p in players if re.fullmatch(rf"{key} \d+", _key(ha._friendly_for(p)))}
    return matches | {p for e, p in ha.MUSIC_ORIGINALS.items()
                      if p in players and _key(ha._friendly_for(e)) == key}


def explicit_only(settings=None):
    settings = ha.HA_CONFIG if settings is None else settings
    ids = {eid.strip() for eid in (settings.get("music_explicit_only") or "").split(",") if eid.strip()}
    return ids | {alias for e, p in ha.MUSIC_ORIGINALS.items() if e in ids or p in ids for alias in (e, p)}


def requires_name(name):
    return bool(isinstance(name, str) and name and _named(name, explicit_only()))


def _choose(players, settings):
    default = settings.get("music_entity")
    if default and (selected := _unique(_named(default, players))):
        return selected
    return _unique(players & ha._PREFERRED_ENTITIES) or _unique(players)


def _room(name, players):
    key = _key(name)
    area = _unique({a for a, label in ha._AREA_MAP.items() if key in (_key(a), _key(label))})
    if not area:
        return set()
    return {p for p in players if ha.MUSIC_PLAYERS[p][1] == area}


def candidate(entity=None, *, followup=False, settings=None, states=None):
    """Explicit destinations never fall back to a different room or player."""
    players = set(ha.MUSIC_PLAYERS)
    settings = ha.HA_CONFIG if settings is None else settings
    automatic = players - explicit_only(settings)
    if entity:
        if _key(entity) in EVERYWHERE:
            configured = settings.get("music_everywhere")
            if configured:
                return _unique(_named(configured, automatic))
            groups = {p for p in automatic if ha._ENTITY_METADATA.get(p, {}).get("mass_player_type") == "group"}
            return _unique({p for p in groups if _key(ha._friendly_for(p)) in EVERYWHERE})
        named = _named(entity, players)
        if named:
            return _unique(named)
        return _choose(_room(entity, automatic), settings)

    players = automatic
    if followup:
        key = _context()
        with _lock:
            expiry, last = _recent.get(key, (0, None))
        if expiry > time.monotonic() and last not in explicit_only(settings):
            return last if last in players else None
    if area := _current_satellite_ha_area():
        local = _room(area, players)
        if local:
            return _choose(local, settings)
    if configured := settings.get("music_entity"):
        return _unique(_named(configured, players))
    if legacy := settings.get("spotify_entity"):
        if ha.MUSIC_ORIGINALS.get(ha.MUSIC_ENTITY) in players:
            return ha.MUSIC_ORIGINALS[ha.MUSIC_ENTITY]
        if name := ha._ENTITY_METADATA.get(ha.MUSIC_ENTITY, {}).get("friendly_name"):
            legacy = name
        if match := _unique(_named(legacy, players)):
            return match
    singles = {p for p in players if ha._ENTITY_METADATA.get(p, {}).get("mass_player_type") != "group"}
    if target := _choose(singles, settings):
        return target
    # An active queue may have been started from another client.
    lookup = ha._get_state if states is None else states.get
    active = {p for p in singles if p not in ha.get_denylist()
              and (lookup(p) or {}).get("state") == "playing"}
    return _unique(active)


def checked_state(player, *, settings=None, states=None):
    """Check current group membership as well as the selected entity."""
    if player not in ha.MUSIC_PLAYERS or player in ha.get_denylist():
        return None
    state = ha._get_state(player) if states is None else states.get(player)
    if not state or state.get("state") in ("unknown", "unavailable", None):
        return None
    members = state.get("attributes", {}).get("group_members") or []
    if (set(members) - {player}) & explicit_only(settings):
        return None
    if not members and ha._ENTITY_METADATA.get(player, {}).get("mass_player_type") == "group":
        return None
    denied = ha.get_denylist()
    denied.update(p for e, p in ha.MUSIC_ORIGINALS.items() if e in denied)
    for eid in {player, *members}:
        if eid in denied or eid not in ha.MUSIC_PLAYERS:
            return None
        if ha.MUSIC_PLAYERS[eid][0] != ha.MUSIC_PLAYERS[player][0]:
            return None
        # A native HA speaker and its MA representation can share an alias.
        if denied.intersection(ha._ENTITY_ALIASES_MULTI.get(ha._friendly_for(eid), ())):
            return None
    return state


def split_destination(query):
    """The English fast path supplies a single string, including the room."""
    query = re.sub(r"(?:\s+please)?[.!?]*$", "", query.strip(), flags=re.I)
    query = re.sub(r"\s+on spotify$", "", query, flags=re.I)
    if re.fullmatch(r'["“].+["”]', query):
        return query[1:-1], None
    if _key(query) in EVERYWHERE:
        return "music", "everywhere"
    if match := re.fullmatch(r"(?:on|in) (?:the )?(.+)", query, re.I):
        if _named(match[1], set(ha.MUSIC_PLAYERS)) or _room(match[1], set(ha.MUSIC_PLAYERS)):
            return "music", match[1]
    if match := re.fullmatch(r"(.+?)\s+(everywhere|in every room|on all speakers)", query, re.I):
        return match[1], "everywhere"
    if match := re.fullmatch(r"(.+)\s+(in|on)\s+(?:the\s+)?(.+)", query, re.I):
        title, _, target = match.groups()
        if not re.search(r"\sby\s|\bplaylist$", target, re.I) and not re.fullmatch(
            r"English|French|German|Spanish|Italian|Japanese|Korean|Portuguese|Chinese|Dutch|Russian", target, re.I
        ):
            return title, target
    return query, None
