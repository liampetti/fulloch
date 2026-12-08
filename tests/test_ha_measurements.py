import datetime as dt
from unittest.mock import MagicMock, patch

from tools import ha_client as client
from tools.ha_measurements import (
    _history_summary,
    get_area_capability_states,
    get_area_measurement_history,
    get_area_measurements,
)


def test_discovery_builds_generic_capability_groups():
    response = MagicMock()
    response.json.return_value = [
        {"entity_id": "sensor.room_temp", "attributes": {"device_class": "temperature", "unit_of_measurement": "°C"}},
        {"entity_id": "binary_sensor.hall", "attributes": {"device_class": "motion"}},
        {"entity_id": "light.hall", "attributes": {}},
    ]
    with (
        patch.object(client, "HA_TOKEN", "test"),
        patch.object(client, "_get", return_value=response),
        patch.object(client, "_ENTITY_METADATA", {}),
        patch.object(client, "_ENTITY_CAPABILITIES", {}),
    ):
        client._fetch_entity_aliases(retries=1)
        assert client._ENTITY_CAPABILITIES["sensor:temperature"] == {"sensor.room_temp"}
        assert client._ENTITY_CAPABILITIES["binary_sensor:motion"] == {"binary_sensor.hall"}
        assert client._ENTITY_CAPABILITIES["domain:light"] == {"light.hall"}
        assert client._ENTITY_METADATA["sensor.room_temp"]["unit_of_measurement"] == "°C"


def test_laya_preserves_area_and_does_not_answer_history_with_live_state():
    from core.laya import _temperature_argument

    with (
        patch.object(client, "_ensure_loaded"),
        patch.object(client, "_AREA_MAP", {}),
        patch.object(client, "_FLOOR_MAP", {"upstairs": "Upstairs"}),
    ):
        assert _temperature_argument("what's the upstairs temperature") == [{"Upstairs": "Upstairs"}]
        assert _temperature_argument("what was the upstairs temperature last week") is None


def test_grouped_readings_use_device_class_and_skip_denied_and_unavailable():
    states = {
        "sensor.one": {"state": "19.3", "attributes": {"friendly_name": "Living", "unit_of_measurement": "°C"}},
        "sensor.two": {"state": "unavailable", "attributes": {"unit_of_measurement": "°C"}},
        "sensor.blocked": {"state": "30", "attributes": {"unit_of_measurement": "°C"}},
        "climate.room": {"attributes": {"current_temperature": 25}},
    }
    with (
        patch.object(client, "HA_TOKEN", "test"),
        patch.object(client, "_ensure_loaded"),
        patch.object(client, "_resolve_area", return_value="room"),
        patch.object(client, "_area_entities", return_value=list(states)),
        patch.object(client, "_ENTITY_CAPABILITIES", {"sensor:temperature": set(states) - {"climate.room"}}),
        patch.object(client, "_DENIED_ENTITIES", frozenset({"sensor.blocked"})),
        patch.object(client, "_get_state", side_effect=states.get),
    ):
        result = get_area_measurements("room", "temperature")
    assert "Living: 19.3 °C" in result
    assert "30" not in result and "25" not in result


def test_classified_binary_sensor_group():
    state = {"state": "on", "attributes": {"friendly_name": "Hall motion"}}
    with (
        patch.object(client, "HA_TOKEN", "test"),
        patch.object(client, "_ensure_loaded"),
        patch.object(client, "_resolve_area", return_value="room"),
        patch.object(client, "_area_entities", return_value=["binary_sensor.motion"]),
        patch.object(client, "_ENTITY_CAPABILITIES", {"binary_sensor:motion": {"binary_sensor.motion"}}),
        patch.object(client, "_DENIED_ENTITIES", frozenset()),
        patch.object(client, "_get_state", return_value=state),
    ):
        assert "Hall motion: on" in get_area_capability_states("room", "motion")


def test_preferred_sensor_only_when_available():
    states = {
        "sensor.one": {"state": "19", "attributes": {"friendly_name": "One", "unit_of_measurement": "°C"}},
        "sensor.two": {"state": "20", "attributes": {"friendly_name": "Two", "unit_of_measurement": "°C"}},
    }
    with (
        patch.object(client, "HA_TOKEN", "test"),
        patch.object(client, "_PREFERRED_ENTITIES", frozenset({"sensor.two"})),
        patch.object(client, "_ensure_loaded"),
        patch.object(client, "_resolve_area", return_value="room"),
        patch.object(client, "_area_entities", return_value=list(states)),
        patch.object(client, "_ENTITY_CAPABILITIES", {"sensor:temperature": set(states)}),
        patch.object(client, "_DENIED_ENTITIES", frozenset()),
        patch.object(client, "_get_state", side_effect=states.get),
    ):
        result = get_area_measurements("room")
        assert "Two: 20" in result and "One:" not in result
        states["sensor.two"]["state"] = "unavailable"
        assert "One: 19" in get_area_measurements("room")


def test_exact_upstairs_temperature_beats_motion_and_climate():
    states = {
        "sensor.upstairs_temperature": {"state": "19", "attributes": {"friendly_name": "Upstairs Temperature", "unit_of_measurement": "°C"}},
        "sensor.upstairs_motion_temperature": {"state": "20", "attributes": {"friendly_name": "Upstairs Motion Temperature", "unit_of_measurement": "°C"}},
        "climate.upstairs": {"state": "off", "attributes": {"current_temperature": 21}},
    }
    metadata = {eid: {"friendly_name": value["attributes"].get("friendly_name", eid)} for eid, value in states.items()}
    with (
        patch.object(client, "HA_TOKEN", "test"), patch.object(client, "_ensure_loaded"),
        patch.object(client, "_resolve_area", return_value=None),
        patch.object(client, "_resolve_floor", return_value="upstairs"),
        patch.object(client, "_floor_entities", return_value=list(states)),
        patch.object(client, "_ENTITY_METADATA", metadata),
        patch.object(client, "_ENTITY_CAPABILITIES", {"sensor:temperature": set(states) - {"climate.upstairs"}}),
        patch.object(client, "_PREFERRED_ENTITIES", frozenset()),
        patch.object(client, "_DENIED_ENTITIES", frozenset()),
        patch.object(client, "_get_state", side_effect=states.get),
    ):
        result = get_area_measurements("upstairs")
    assert "Upstairs Temperature: 19" in result
    assert "Motion" not in result and "21" not in result


def test_outside_uses_yard_sensor_without_weather_fallback():
    eid = "sensor.front_yard_motion_temperature"
    metadata = {eid: {"friendly_name": "Front Yard Motion Temperature"}}
    state = {"state": "15", "attributes": {"friendly_name": "Front Yard Motion Temperature", "unit_of_measurement": "°C"}}
    with (
        patch.object(client, "HA_TOKEN", "test"), patch.object(client, "_ensure_loaded"),
        patch.object(client, "_AREA_MAP", {"front_yard": "Front Yard", "office": "Office"}),
        patch.object(client, "_area_entities", return_value=[eid]),
        patch.object(client, "_ENTITY_METADATA", metadata),
        patch.object(client, "_ENTITY_CAPABILITIES", {"sensor:temperature": {eid}}),
        patch.object(client, "_PREFERRED_ENTITIES", frozenset()),
        patch.object(client, "_DENIED_ENTITIES", frozenset()),
        patch.object(client, "_get_state", return_value=state),
    ):
        assert "Front Yard Motion Temperature: 15" in get_area_measurements("outside")


def test_ha_preference_label_load_and_failure():
    with patch.object(client, "_render_template", return_value='["sensor.room"]'):
        assert client._fetch_preferred_entities() == frozenset({"sensor.room"})
    with patch.object(client, "_render_template", return_value="invalid"):
        assert client._fetch_preferred_entities() is None


def test_equally_plausible_sensors_are_not_selected_by_order():
    from tools.ha_measurements import _ranked_best

    metadata = {
        "sensor.a": {"friendly_name": "First Room Sensor"},
        "sensor.b": {"friendly_name": "Second Room Sensor"},
    }
    with (
        patch.object(client, "_ENTITY_METADATA", metadata),
        patch.object(client, "_PREFERRED_ENTITIES", frozenset()),
    ):
        assert _ranked_best(list(metadata), "upstairs", "temperature") == list(metadata)


def test_labelled_group_beats_its_members_and_exact_name():
    from tools.ha_measurements import _ranked_best

    metadata = {
        "sensor.upstairs_temperature": {"friendly_name": "Upstairs Temperature"},
        "sensor.group": {"friendly_name": "Upstairs Mean"},
    }
    with (
        patch.object(client, "_ENTITY_METADATA", metadata),
        patch.object(client, "_PREFERRED_ENTITIES", frozenset({"sensor.group"})),
    ):
        assert _ranked_best(list(metadata), "upstairs", "temperature") == ["sensor.group"]


def test_climate_fallback_does_not_report_setpoint_as_current():
    climate = {"state": "heat", "attributes": {"friendly_name": "AC", "temperature": 22}}
    with (
        patch.object(client, "HA_TOKEN", "test"),
        patch.object(client, "_ensure_loaded"),
        patch.object(client, "_resolve_area", return_value="room"),
        patch.object(client, "_area_entities", return_value=["climate.room"]),
        patch.object(client, "_ENTITY_CAPABILITIES", {}),
        patch.object(client, "_DENIED_ENTITIES", frozenset()),
        patch.object(client, "_get_state", return_value=climate),
    ):
        result = get_area_measurements("room")
    assert "22" not in result
    assert "No available" in result


def test_history_time_weighting_and_unavailable_intervals():
    start = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
    end = start + dt.timedelta(hours=4)
    records = [
        {"last_changed": start.isoformat(), "state": "10"},
        {"last_changed": (start + dt.timedelta(hours=1)).isoformat(), "state": "20"},
        {"last_changed": (start + dt.timedelta(hours=3)).isoformat(), "state": "unavailable"},
    ]
    avg, low, high, coverage = _history_summary(records, start, end)
    assert round(avg, 2) == 16.67
    assert (low, high, coverage) == (10, 20, 0.75)


def test_history_partial_coverage_no_cross_sensor_aggregation():
    now = dt.datetime(2026, 1, 8, 12, tzinfo=dt.timezone.utc)
    metadata = {
        "sensor.one": {"friendly_name": "Living", "unit_of_measurement": "°C"},
        "sensor.two": {"friendly_name": "Landing", "unit_of_measurement": "°C"},
    }
    records = [{"last_changed": (now - dt.timedelta(days=1)).isoformat(), "state": "18"}]
    with (
        patch.object(client, "HA_TOKEN", "test"),
        patch.object(client, "_ensure_loaded"),
        patch.object(client, "_resolve_area", return_value="room"),
        patch.object(client, "_area_entities", return_value=list(metadata)),
        patch.object(client, "_ENTITY_CAPABILITIES", {"sensor:temperature": set(metadata)}),
        patch.object(client, "_ENTITY_METADATA", metadata),
        patch.object(client, "_DENIED_ENTITIES", frozenset()),
        patch("tools.ha_measurements.local_time.now", return_value=now),
        patch("tools.ha_measurements._fetch_history_states", side_effect=[records, []]),
    ):
        result = get_area_measurement_history("upstairs")
    assert "Living: time-weighted average 18.0 °C" in result
    assert "estimated known-state coverage 14%" in result
    assert "No usable history for: Landing" in result


def test_last_night_uses_local_window():
    now = dt.datetime(2026, 1, 8, 12, tzinfo=dt.timezone.utc)
    metadata = {"sensor.one": {"friendly_name": "Living", "unit_of_measurement": "°C"}}
    with (
        patch.object(client, "HA_TOKEN", "test"),
        patch.object(client, "_ensure_loaded"),
        patch.object(client, "_resolve_area", return_value="room"),
        patch.object(client, "_area_entities", return_value=list(metadata)),
        patch.object(client, "_ENTITY_CAPABILITIES", {"sensor:temperature": set(metadata)}),
        patch.object(client, "_ENTITY_METADATA", metadata),
        patch.object(client, "_DENIED_ENTITIES", frozenset()),
        patch("tools.ha_measurements.local_time.now", return_value=now),
        patch("tools.ha_measurements.local_time.get_tz", return_value=dt.timezone.utc),
        patch("tools.ha_measurements._fetch_history_states", return_value=[]) as fetch,
    ):
        get_area_measurement_history("upstairs", "temperature", "last_night")
    assert fetch.call_args.args[1:] == (
        dt.datetime(2026, 1, 7, 18, tzinfo=dt.timezone.utc),
        dt.datetime(2026, 1, 8, 6, tzinfo=dt.timezone.utc),
    )


def test_explicit_history_window_overrides_the_default_period():
    end = dt.datetime(2026, 12, 5, 11, 38, tzinfo=dt.timezone.utc)
    start = end - dt.timedelta(days=3)
    with (
        patch("tools.ha_measurements._candidates", return_value=(["sensor.one"], "")),
        patch.object(client, "_ENTITY_METADATA", {"sensor.one": {"unit_of_measurement": "°C"}}),
        patch("tools.ha_measurements.local_time.now", return_value=end),
        patch("tools.ha_measurements._fetch_history_states", return_value=[]) as fetch,
    ):
        get_area_measurement_history("upstairs", start=start.isoformat(), end=end.isoformat())
        fetch.assert_called_once_with("sensor.one", start, end)
        error = get_area_measurement_history("upstairs", start=start.isoformat(), end="tomorrow")
        assert "Use ISO dates or datetimes" in error
        fetch.assert_called_once()
