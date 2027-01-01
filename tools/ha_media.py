"""Home Assistant media implementation.

Uses ha_client as the single owner of configuration and resolution state.
"""

from typing import Optional

from utils.response_language import response
from utils.value_parsing import parse_percentage

from . import ha_client as client
from . import music_targets as targets

# ---------------------------------------------------------------------------
# media_player wrappers — volume, source, transport.
# ---------------------------------------------------------------------------


@client.tool(
    name="ha_volume_set",
    description="Set the volume of a media player (TV, AVR, speakers) by percentage 0-100",
    aliases=["set_volume", "volume", "tv_volume", "volume_tv"],
)
def volume_set(entity: Optional[str] = None, volume: int | str = "") -> str:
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
    """Step the volume up on a media_player entity (default: music, AVR, then TV)."""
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
    """Step the volume down on a media_player entity (default: music, AVR, then TV)."""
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
    entity_id = _media_target(entity, prefer_music=False)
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


def _media_target(entity: Optional[str], prefer_music: bool = True) -> Optional[str]:
    """Resolve a media player entity or Home Assistant room target."""
    client._ensure_loaded()
    if prefer_music and client.MUSIC_PLAYERS:
        player = targets.candidate(entity, followup=True)
        if player:
            return player if targets.checked_state(player) else None
        # Keep explicitly named HA TVs/AVRs usable. A failed room or music
        # resolution must never fall through to a different player.
        if not entity or client._resolve_area(entity) or targets._key(entity) in targets.EVERYWHERE:
            return None
        generic = client._resolve_entity(entity, domain="media_player")
        if (generic in client.MUSIC_PLAYERS or generic in client.MUSIC_ORIGINALS or generic in targets.explicit_only()
                or not generic.startswith("media_player.") or generic not in client._ENTITY_METADATA):
            return None
        return generic
    if entity:
        area_id = client._resolve_area(entity)
        if area_id is not None:
            players = [
                eid
                for eid in client._area_entities(area_id, domain="media_player")
                if eid not in client._DENIED_ENTITIES and eid not in targets.explicit_only()
                and (prefer_music or eid not in client.MUSIC_PLAYERS)
            ]
            if prefer_music and client.MUSIC_ENTITY in players:
                return client.MUSIC_ENTITY
            return players[0] if players else None
        target = client._resolve_entity(entity, domain="media_player")
        if target in targets.explicit_only() and not targets.requires_name(entity):
            return None
        return target
    target = (
        (client.MUSIC_ENTITY if prefer_music else None) or client.AVR_ENTITY or client.TV_ENTITY
    )
    if not target or target in targets.explicit_only():
        return None
    return client._resolve_entity(target, domain="media_player")


def _transport(entity, action, service, success):
    entity_id = _media_target(entity)
    if entity_id is None:
        return response(f"media_no_{action}")
    result = client._call_service(
        "media_player", service, entity_id,
        success_message=response(success, target=client._friendly_for(entity_id)),
    )
    if entity_id in client.MUSIC_PLAYERS and result.operation_outcome.success:
        targets.remember(entity_id)
    return result


@client.tool(
    name="pause",
    description="Pause playback on the active media player",
    aliases=["stop", "halt", "pause_music"],
)
def pause(entity: Optional[str] = None) -> str:
    """Pause a media_player entity. Defaults to music, then AVR, then TV."""
    return _transport(entity, "pause", "media_pause", "media_paused")


@client.tool(
    name="resume",
    description="Resume playback on the active media player",
    aliases=["unpause", "resume_music"],
)
def resume(entity: Optional[str] = None) -> str:
    """Resume a media_player entity. Defaults to music, then AVR, then TV."""
    return _transport(entity, "resume", "media_play", "media_resumed")


@client.tool(
    name="skip",
    description="Skip to the next track on the active media player",
    aliases=["next", "next_track", "skip_track"],
)
def skip(entity: Optional[str] = None) -> str:
    """Skip a media_player entity. Defaults to music, then AVR, then TV."""
    return _transport(entity, "skip", "media_next_track", "media_skipped")


@client.tool(
    name="previous",
    description="Go back to the previous track on the active media player",
    aliases=["previous_track", "skip_back", "last_track"],
)
def previous(entity: Optional[str] = None) -> str:
    """Go back a track on a media_player entity. Defaults to music, then AVR, then TV."""
    return _transport(entity, "previous", "media_previous_track", "media_previous")


@client.tool(
    name="ha_mute",
    description="Mute or unmute a media player (TV, AVR, speakers)",
    aliases=["mute", "unmute", "mute_tv", "silence_tv"],
)
def ha_mute(entity: Optional[str] = None, muted: bool = True) -> str:
    """Mute or unmute a media_player entity. Defaults to music, AVR, then TV.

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
