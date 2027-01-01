"""HA entry-point composition; domain behavior lives in responsibility modules."""

import json
import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("configured", [False, True], ids=["legacy-only", "ha-only"])
def test_fresh_import_is_network_free_and_registration_is_gated(tmp_path, configured):
    config_path = tmp_path / "config.yml"
    config_path.write_text("home_assistant: {}\n" if configured else "spotify: {}\n")
    code = """
import json
from unittest.mock import patch

with patch("requests.sessions.Session.request") as request:
    from tools import tool_registry
    import tools.home_assistant as ha
    from tools import ha_calendar, ha_client, ha_devices, ha_media, ha_state, music_assistant
    from tools.tool_registry import tool_registry
    request.assert_not_called()

assert ha_client.HA_TOKEN == "import-test-token"
assert ha_client._loaded is False
assert ha_calendar.client is ha_devices.client is ha_media.client is ha_state.client is music_assistant.ha is ha_client
assert ha.turn_on is ha_devices.turn_on
assert ha.get_entity_history is ha_state.get_entity_history
assert ha.get_upcoming_events is ha_calendar.get_upcoming_events
assert ha._reminder_calendar_entity is ha_calendar._reminder_calendar_entity
assert ha.HA_CONFIG is ha_client.HA_CONFIG
assert ha.set_entity_denied is ha_client.set_entity_denied
registered = {name: fn for name, fn in tool_registry._tools.items() if fn.__module__.startswith("tools.ha_")}
for fn in registered.values():
    assert getattr(ha, fn.__name__) is fn
if "turn_on" in registered:
    assert tool_registry.get_tool("stop") is ha.pause
    assert tool_registry.get_tool("weather") is ha.get_weather_forecast
    assert tool_registry.get_tool("play") is music_assistant.play_song
else:
    assert tool_registry.get_tool("play") is None
registered.update({k: v for k, v in tool_registry._tools.items() if v.__module__ == "tools.music_assistant"})
with patch("tools.ha_client.threading.Thread") as thread:
    ha_client.MUSIC_PLAYERS = {"media_player.old": ("old", None)}
    ha_client.connect({"url": "http://test.home:8123"}, "new-token")
    assert not ha_client.MUSIC_PLAYERS
    assert ha_client.HA_TOKEN == "new-token"
    assert tool_registry.get_tool("play") is music_assistant.play_song
    assert tool_registry.get_tool("stop") is ha.pause
    assert thread.call_args.kwargs["target"] is ha_client.refresh_entities
    thread.return_value.start.assert_called_once()
print(json.dumps(sorted(registered)))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={
            **os.environ,
            "FULLOCH_CONFIG_PATH": str(config_path),
            "FULLOCH_DENYLIST_PATH": str(tmp_path / "denylist.json"),
            "HA_TOKEN": "import-test-token",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    expected = {
        "play_song", "music_library", "music_queue", "search_music", "queue_music",
        "now_playing", "transfer_music", "announce_music",
        "turn_on",
        "turn_off",
        "toggle",
        "ha_set_brightness",
        "ha_adjust_light_brightness",
        "ha_hassil_area",
        "ha_set_color",
        "ha_volume_set",
        "ha_volume_up",
        "ha_volume_down",
        "ha_select_source",
        "pause",
        "resume",
        "skip",
        "previous",
        "ha_mute",
        "get_temperature",
        "get_area_measurements",
        "get_area_measurement_history",
        "get_area_capability_states",
        "get_home_overview",
        "get_energy_overview",
        "get_security_overview",
        "get_entity_state",
        "list_entities_in_area",
        "get_entities_in_area_state",
        "ha_service",
        "ha_set_climate",
        "ha_lock",
        "ha_unlock",
        "ha_open_cover",
        "ha_close_cover",
        "ha_stop_cover",
        "ha_set_cover_position",
        "ha_set_fan_speed",
        "ha_vacuum",
        "ha_run_script",
        "ha_activate_scene",
        "whats_on",
        "find_calendar_event",
        "create_calendar_event",
        "add_todo_item",
        "get_todo_items",
        "complete_todo_item",
        "get_weather_forecast",
        "get_entity_history",
        "get_conversation_history",
    }
    assert set(json.loads(result.stdout)) == (expected if configured else set())
