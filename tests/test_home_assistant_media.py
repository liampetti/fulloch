"""HA media behavior against production implementations."""

from unittest.mock import patch

from tests.ha_fixtures import loaded_ha  # noqa: F401
from tools import ha_client as client
from tools import ha_media as media


def test_media_target_prefers_music_and_resolves_a_room_player():

    with (
        patch.object(client, "_loaded", True),
        patch.object(client, "MUSIC_ENTITY", "media_player.sonos"),
        patch.object(client, "AVR_ENTITY", "media_player.avr"),
        patch.object(client, "TV_ENTITY", "media_player.tv"),
        patch.object(client, "_resolve_area", return_value="living_room"),
        patch.object(
            client,
            "_area_entities",
            return_value=["media_player.tv", "media_player.sonos"],
        ),
    ):
        assert media._media_target(None) == "media_player.sonos"
        assert media._media_target("living room") == "media_player.sonos"
        assert media._media_target("living room", prefer_music=False) == "media_player.tv"


def test_pause_keeps_original_message_without_a_player():

    with (
        patch.object(client, "MUSIC_ENTITY", None),
        patch.object(client, "AVR_ENTITY", None),
        patch.object(client, "TV_ENTITY", None),
    ):
        assert media.pause() == "I don't know which player to pause."
