"""Home Assistant media implementation.

Uses ha_client as the single owner of configuration and resolution state.
"""

import logging
from typing import Optional

from utils.response_language import response
from utils.value_parsing import parse_percentage

from . import ha_client as client
from .tool_registry import tool

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# media_player wrappers — volume, source, transport.
# ---------------------------------------------------------------------------


@client.tool(
    name="ha_volume_set",
    description="Set the volume of a media player (TV, AVR, speakers) by percentage 0-100",
    aliases=["set_volume", "volume", "tv_volume", "volume_tv"],
)
def volume_set(entity: str, volume: int | str) -> str:
    """Set the volume of a media_player entity.

    Args:
        entity: Media player entity name or ID (e.g. 'living room tv').
        volume: Volume as a percentage 0-100.
    """
    entity_id = _media_target(entity)
    if entity_id is None:
        return response("media_no_speakers")
    friendly = client._friendly_for(entity_id)

    try:
        pct = parse_percentage(volume)
    except ValueError:
        return response("media_invalid_volume")
    return client._call_service(
        "media_player",
        "volume_set",
        entity_id,
        {"volume_level": pct / 100},
        success_message=response("media_volume_set", target=friendly, value=pct),
    )


@client.tool(
    name="ha_volume_up",
    description="Increase the volume of a media player one step",
    aliases=["louder", "volume_up", "increase_volume"],
)
def volume_up(entity: Optional[str] = None) -> str:
    """Step the volume up on a media_player entity (default: Spotify, AVR, then TV)."""
    entity_id = _media_target(entity)
    if entity_id is None:
        return response("media_no_louder")
    friendly = client._friendly_for(entity_id)
    return client._call_service(
        "media_player",
        "volume_up",
        entity_id,
        success_message=response("media_louder", target=friendly),
    )


@client.tool(
    name="ha_volume_down",
    description="Decrease the volume of a media player one step",
    aliases=["quieter", "volume_down", "decrease_volume"],
)
def volume_down(entity: Optional[str] = None) -> str:
    """Step the volume down on a media_player entity (default: Spotify, AVR, then TV)."""
    entity_id = _media_target(entity)
    if entity_id is None:
        return response("media_no_quieter")
    friendly = client._friendly_for(entity_id)
    return client._call_service(
        "media_player",
        "volume_down",
        entity_id,
        success_message=response("media_quieter", target=friendly),
    )


@client.tool(
    name="ha_select_source",
    description="Select the input source on a media player (AVR, TV)",
    aliases=["select_source", "set_input", "switch_input", "set_source"],
)
def select_source(source: str, entity: Optional[str] = None) -> str:
    """Select the input source on a media_player entity.

    Args:
        source: The source name as configured in the AVR/TV (e.g. 'HDMI 1', 'TV', 'Spotify').
        entity: Optional media_player entity. Defaults to AVR if configured, else TV.
    """
    entity_id = _media_target(entity, prefer_spotify=False)
    if entity_id is None:
        return response("media_no_device")
    friendly = client._friendly_for(entity_id)
    return client._call_service(
        "media_player",
        "select_source",
        entity_id,
        {"source": source},
        success_message=response("media_source", target=friendly, source=source),
    )


def _media_target(entity: Optional[str], prefer_spotify: bool = True) -> Optional[str]:
    """Resolve a media player entity or Home Assistant room target."""
    client._ensure_loaded()
    if entity:
        area_id = client._resolve_area(entity)
        if area_id is not None:
            players = [
                eid
                for eid in client._area_entities(area_id, domain="media_player")
                if eid not in client._DENIED_ENTITIES
            ]
            if prefer_spotify and client.SPOTIFY_ENTITY in players:
                return client.SPOTIFY_ENTITY
            return players[0] if players else None
        return client._resolve_entity(entity, domain="media_player")
    target = (
        (client.SPOTIFY_ENTITY if prefer_spotify else None) or client.AVR_ENTITY or client.TV_ENTITY
    )
    if not target:
        return None
    return client._resolve_entity(target, domain="media_player")


def _spotify_transport_fallback(action: str, player=None) -> Optional[str]:
    """Try Connect on the default music player, leaving HA available as fallback."""
    if "spotify" not in client.config:
        return None
    try:
        import tools.spotify as spotify_tool
    except Exception:
        return None

    sp = spotify_tool._get_client()
    if sp is None:
        return None

    try:
        device_id = spotify_tool._get_active_device(sp, player)
        if not device_id:
            return None if player else response("spotify_no_device")
        if action == "pause":
            sp.pause_playback(device_id=device_id)
            return response("spotify_paused")
        if action == "resume":
            sp.start_playback(device_id=device_id)
            return response("spotify_resumed")
        if action == "skip":
            sp.next_track(device_id=device_id)
            return response("spotify_skipped")
        if action == "previous":
            sp.previous_track(device_id=device_id)
            return response("spotify_previous")
    except Exception as exc:
        if player and getattr(exc, "http_status", None) in (403, 404):
            return None
        logger.exception(f"Spotify Connect transport fallback failed ({action})")
        return response("spotify_no_device")
    return None


def _transport(entity, action, service, success):
    spotify_only = "spotify" in client.config and "home_assistant" not in client.config
    default = client.SPOTIFY_ENTITY or client.HA_CONFIG.get("spotify_entity")
    connect_target = (client.config.get("spotify") or {}).get("device_id")
    if spotify_only or (not entity and connect_target and not default):
        # A configured Connect speaker takes priority over an autodetected TV/AVR.
        entity_id = None
    elif not entity and default and default.startswith("media_player."):
        entity_id = default
    else:
        entity_id = _media_target(entity)
    if not entity and entity_id and entity_id in (default, client.SPOTIFY_ENTITY):
        if result := _spotify_transport_fallback(action, entity_id):
            return result
    if entity_id is None:
        result = None if entity else _spotify_transport_fallback(action)
        return result or response(f"media_no_{action}")
    return client._call_service(
        "media_player", service, entity_id,
        success_message=response(success, target=client._friendly_for(entity_id)),
    )


# These four controls are also available in a Spotify-only installation.
# _media_target loads HA on demand when configured.
_transport_tool = tool if "spotify" in client.config else client.tool


@_transport_tool(
    name="pause",
    description="Pause playback on the active media player",
    aliases=["stop", "halt", "pause_music"],
)
def pause(entity: Optional[str] = None) -> str:
    """Pause a media_player entity. Defaults to Spotify, then AVR, then TV."""
    return _transport(entity, "pause", "media_pause", "media_paused")


@_transport_tool(
    name="resume",
    description="Resume playback on the active media player",
    aliases=["unpause", "resume_music"],
)
def resume(entity: Optional[str] = None) -> str:
    """Resume a media_player entity. Defaults to Spotify, then AVR, then TV."""
    return _transport(entity, "resume", "media_play", "media_resumed")


@_transport_tool(
    name="skip",
    description="Skip to the next track on the active media player",
    aliases=["next", "next_track", "skip_track"],
)
def skip(entity: Optional[str] = None) -> str:
    """Skip a media_player entity. Defaults to Spotify, then AVR, then TV."""
    return _transport(entity, "skip", "media_next_track", "media_skipped")


@_transport_tool(
    name="previous",
    description="Go back to the previous track on the active media player",
    aliases=["previous_track", "skip_back", "last_track"],
)
def previous(entity: Optional[str] = None) -> str:
    """Go back a track on a media_player entity. Defaults to Spotify, then AVR, then TV."""
    return _transport(entity, "previous", "media_previous_track", "media_previous")


@client.tool(
    name="ha_mute",
    description="Mute or unmute a media player (TV, AVR, speakers)",
    aliases=["mute", "unmute", "mute_tv", "silence_tv"],
)
def ha_mute(entity: Optional[str] = None, muted: bool = True) -> str:
    """Mute or unmute a media_player entity. Defaults to Spotify, AVR, then TV.

    Args:
        entity: Media player name, ID, or HA room. Omit to use the default player.
        muted: True to mute (default), False to unmute.
    """
    entity_id = _media_target(entity)
    if entity_id is None:
        return response("media_no_mute")
    friendly = client._friendly_for(entity_id)
    return client._call_service(
        "media_player",
        "volume_mute",
        entity_id,
        {"is_volume_muted": bool(muted)},
        success_message=response("media_muted" if muted else "media_unmuted", target=friendly),
    )
