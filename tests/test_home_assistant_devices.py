"""HA devices behavior against production implementations."""

from unittest.mock import MagicMock, Mock, patch

import pytest

from tests.ha_fixtures import loaded_ha  # noqa: F401
from tools import ha_client as client
from tools import ha_devices as devices


@pytest.fixture
def climate_api(monkeypatch):
    monkeypatch.setattr(client, "HA_TOKEN", "tok")
    aliases = {
        "upstairs": ["light.upstairs", "climate.upstairs_ac"],
        "living room lights": ["light.living_room"],
        "heat pump": ["climate.living_room_ac"],
        "guest room lamp": ["light.guest"],
    }
    monkeypatch.setattr(client, "_ENTITY_ALIASES", {name: ids[0] for name, ids in aliases.items()})
    monkeypatch.setattr(client, "_ENTITY_ALIASES_MULTI", aliases)
    monkeypatch.setattr(client, "_AREA_MAP", {"living_room": "Living Room"})
    monkeypatch.setattr(client, "_area_entities", lambda *_: ["light.living_room", "climate.living_room_ac"])
    post = Mock(return_value=Mock())
    state = Mock(return_value={"state": "off", "attributes": {"current_temperature": 19, "temperature": 24}})
    monkeypatch.setattr(client, "_post", post)
    monkeypatch.setattr(client, "_get_state", state)
    return post, state


@pytest.mark.parametrize("name, target", [
    ("upstairs", "climate.upstairs_ac"),
    ("Living Room", ["climate.living_room_ac"]),
    ("living", ["climate.living_room_ac"]),
    ("climate.living_room_ac", "climate.living_room_ac"),
])
def test_set_climate_resolves_and_verifies_the_setpoint(climate_api, name, target):
    post, state = climate_api
    result = devices.set_climate(name, 24)
    post.assert_called_once_with("/api/services/climate/set_temperature", json={"entity_id": target, "temperature": 24})
    state.assert_called_once_with(target[0] if isinstance(target, list) else target)
    assert result.operation_outcome.success


def test_set_climate_preserves_fractional_temperature_and_explicit_mode(climate_api):
    post, state = climate_api
    state.return_value = {"state": "cool", "attributes": {"temperature": 21.5}}
    result = devices.set_climate("heat pump", 21.5, "cool")
    post.assert_called_once_with("/api/services/climate/set_temperature", json={
        "entity_id": "climate.living_room_ac", "temperature": 21.5, "hvac_mode": "cool",
    })
    assert result.operation_outcome.success


@pytest.mark.parametrize("name", ["guest room", "light.guest", "ambiguous"])
def test_set_climate_does_not_send_to_lights_or_guess_between_thermostats(climate_api, monkeypatch, name):
    post, state = climate_api
    state.return_value = None
    monkeypatch.setitem(client._ENTITY_ALIASES_MULTI, "ambiguous", ["climate.upstairs_ac", "climate.living_room_ac"])
    result = devices.set_climate(name, 24)
    post.assert_not_called()
    assert not result.operation_outcome.success


@pytest.mark.parametrize("reported", [None, 23.5])
def test_set_climate_does_not_confirm_an_unverified_setpoint(climate_api, reported):
    post, state = climate_api
    state.return_value = {"state": "cool", "attributes": {"temperature": reported, "current_temperature": 24}}
    result = devices.set_climate("upstairs", 24)
    post.assert_called_once()
    assert result.operation_outcome.code == "climate_setpoint_unconfirmed"
    assert not result.operation_outcome.success
    assert "couldn't confirm" in result


@pytest.mark.parametrize("scoped", [False, True])
def test_floor_temperature_requires_readback_from_all_climate_targets(climate_api, monkeypatch, scoped):
    post, state = climate_api
    monkeypatch.setattr(client, "_FLOOR_MAP", {"upper": "Upper Floor"})
    monkeypatch.setattr(client, "_floor_entities", lambda *_: ["climate.upstairs_ac", "climate.living_room_ac"])
    state.side_effect = [state.return_value, None]
    if scoped:
        result = devices.hassil_area("floor", "upper", "climate", "temperature", 24)
    else:
        result = devices.set_climate("Upper Floor", 24)
    post.assert_called_once_with("/api/services/climate/set_temperature", json={
        "entity_id": ["climate.upstairs_ac", "climate.living_room_ac"], "temperature": 24,
    })
    assert state.call_count == 2
    assert result.operation_outcome.code == "climate_setpoint_unconfirmed"
    assert not result.operation_outcome.success


def test_open_cover_uses_cover_domain_for_cover_entity():

    resp = MagicMock()
    resp.raise_for_status = lambda: None
    with (
        patch.object(client, "HA_TOKEN", "tok"),
        patch.object(client, "_DENIED_ENTITIES", frozenset()),
        patch("tools.ha_client._resolve_entity", return_value="cover.garage"),
        patch.object(client, "_get_state", return_value={"entity_id": "cover.garage"}),
        patch("tools.ha_client.requests.post", return_value=resp) as post,
    ):
        devices.open_cover("garage")

    url = post.call_args.args[0]
    assert "/services/cover/open_cover" in url


def test_open_cover_uses_valve_domain_for_valve_entity():
    """A valve.* entity gets valve.open_valve, not cover.open_cover — same
    voice verb ("open the valve"), different HA domain/service."""

    resp = MagicMock()
    resp.raise_for_status = lambda: None
    with (
        patch.object(client, "HA_TOKEN", "tok"),
        patch.object(client, "_DENIED_ENTITIES", frozenset()),
        patch("tools.ha_client._resolve_entity", return_value="valve.main_water"),
        patch.object(client, "_get_state", return_value={"entity_id": "valve.main_water"}),
        patch("tools.ha_client.requests.post", return_value=resp) as post,
    ):
        result = devices.open_cover("main water valve")

    url = post.call_args.args[0]
    assert "/services/valve/open_valve" in url
    assert "Opened" in result


def test_set_cover_position_clamps_and_targets_valve_service():

    resp = MagicMock()
    resp.raise_for_status = lambda: None
    with (
        patch.object(client, "HA_TOKEN", "tok"),
        patch.object(client, "_DENIED_ENTITIES", frozenset()),
        patch("tools.ha_client._resolve_entity", return_value="valve.main_water"),
        patch.object(client, "_get_state", return_value={"entity_id": "valve.main_water"}),
        patch("tools.ha_client.requests.post", return_value=resp) as post,
    ):
        devices.set_cover_position("main water valve", 150)

    url = post.call_args.args[0]
    payload = post.call_args.kwargs["json"]
    assert "/services/valve/set_valve_position" in url
    assert payload["position"] == 100


def test_ha_vacuum_dispatches_known_action():

    resp = MagicMock()
    resp.raise_for_status = lambda: None
    with (
        patch.object(client, "HA_TOKEN", "tok"),
        patch.object(client, "_DENIED_ENTITIES", frozenset()),
        patch("tools.ha_client._resolve_entity", return_value="vacuum.roomba"),
        patch.object(client, "_get_state", return_value={"entity_id": "vacuum.roomba"}),
        patch("tools.ha_client.requests.post", return_value=resp) as post,
    ):
        result = devices.ha_vacuum("roomba", "dock")

    url = post.call_args.args[0]
    assert "/services/vacuum/return_to_base" in url
    assert "dock" in result.lower()


def test_ha_vacuum_rejects_unknown_action():

    with (
        patch.object(client, "HA_TOKEN", "tok"),
        patch("tools.ha_client._resolve_entity", return_value="vacuum.roomba"),
        patch("tools.ha_client.requests.post") as post,
    ):
        result = devices.ha_vacuum("roomba", "levitate")

    assert "don't know how to" in result.lower()
    post.assert_not_called()
