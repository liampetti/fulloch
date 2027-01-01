"""The automation-creation spike (tools/ha_automation.py).

Creation is opt-in, goes through HA's UI-managed config endpoint, and is
always verified by read-back — anything less than a confirmed match falls
back to a reviewed vault draft, so these tests pin both the verification
contract and every failure path's refusal.
"""

from unittest.mock import MagicMock

import pytest
import yaml

from tools import ha_automation

YAML = (
    "alias: Guest lights off\n"
    "trigger:\n  - platform: time\n    at: '23:30'\n"
    "action:\n  - service: light.turn_off\n"
    "    target:\n      entity_id: light.guest\n"
)
CARD = {"id": "n-guest", "title": "Guest lights off at 23:30", "body": "Three nights past midnight."}


@pytest.fixture(autouse=True)
def entities(monkeypatch):
    monkeypatch.setattr("tools.ha_client.list_entities", lambda: [{"entity_id": "light.guest", "denied": False}])


def _response(status=200, body=None):
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = body if body is not None else {}
    return resp


@pytest.fixture
def ha(monkeypatch):
    """Patched HA client surface: token present, POST/GET controlled per test."""
    monkeypatch.setattr("tools.ha_client.HA_TOKEN", "token")
    post = MagicMock(return_value=_response(201))
    get = MagicMock(side_effect=lambda path: _response(200, {**yaml.safe_load(YAML), "id": path.split("/")[-1]}))
    monkeypatch.setattr("tools.ha_client._post", post)
    monkeypatch.setattr("tools.ha_client._get", get)
    return post, get


def test_valid_automation_is_created_and_verified(ha):
    post, get = ha
    created, message = ha_automation.create_automation_from_yaml(CARD, YAML)
    assert created is True
    assert "Guest lights off" in message
    assert "fulloch_guest_lights_off_at_23_30_" in post.call_args.args[0]
    submitted = post.call_args.kwargs["json"]
    assert submitted["alias"] == "Guest lights off"
    # The read-back really happened, on the same config path.
    assert get.call_args.args[0] == post.call_args.args[0]


@pytest.mark.parametrize("yaml_text,expect", [
    ("", "empty"),
    ("   \n", "empty"),
    ("alias: x" * 2000, "too long"),
    ("alias: [unclosed", "could not be parsed"),
    ("- just\n- a\n- list\n", "not a mapping"),
    ("trigger: []\n", "needs an alias"),
    ("alias: '   '\ntrigger: []\n", "needs an alias"),
])
def test_bad_yaml_is_refused_before_touching_home_assistant(ha, yaml_text, expect):
    post, _ = ha
    created, message = ha_automation.create_automation_from_yaml(CARD, yaml_text)
    assert created is False
    assert expect in message
    post.assert_not_called()


def test_missing_token_refuses(monkeypatch):
    monkeypatch.setattr("tools.ha_client.HA_TOKEN", "")
    created, message = ha_automation.create_automation_from_yaml(CARD, YAML)
    assert created is False
    assert "token" in message


def test_home_assistant_refusal_falls_back(monkeypatch):
    monkeypatch.setattr("tools.ha_client.HA_TOKEN", "token")
    monkeypatch.setattr("tools.ha_client._post", MagicMock(return_value=_response(400)))
    created, message = ha_automation.create_automation_from_yaml(CARD, YAML)
    assert created is False
    assert "refused" in message
    assert "400" in message


def test_connection_failure_falls_back(monkeypatch):
    monkeypatch.setattr("tools.ha_client.HA_TOKEN", "token")
    monkeypatch.setattr("tools.ha_client._post", MagicMock(side_effect=ConnectionError("down")))
    created, message = ha_automation.create_automation_from_yaml(CARD, YAML)
    assert created is None
    assert "could not be submitted" in message


def test_read_back_mismatch_is_not_trusted(monkeypatch):
    # The endpoint is undocumented: a 201 that does not read back the same
    # automation must never be reported as success.
    monkeypatch.setattr("tools.ha_client.HA_TOKEN", "token")
    monkeypatch.setattr("tools.ha_client._post", MagicMock(return_value=_response(201)))
    monkeypatch.setattr(
        "tools.ha_client._get",
        MagicMock(return_value=_response(200, {**yaml.safe_load(YAML), "action": []})),
    )
    created, message = ha_automation.create_automation_from_yaml(CARD, YAML)
    assert created is None
    assert "read-back did not match" in message


def test_wrong_config_id_and_gateway_timeout_are_uncertain(ha):
    post, get = ha
    get.side_effect = lambda path: _response(200, {**yaml.safe_load(YAML), "id": "another"})
    assert ha_automation.create_automation_from_yaml(CARD, YAML)[0] is None
    post.return_value = _response(408)
    assert ha_automation.create_automation_from_yaml(CARD, YAML)[0] is None


def test_unreadable_read_back_is_not_trusted(monkeypatch):
    monkeypatch.setattr("tools.ha_client.HA_TOKEN", "token")
    monkeypatch.setattr("tools.ha_client._post", MagicMock(return_value=_response(201)))
    monkeypatch.setattr("tools.ha_client._get", MagicMock(return_value=_response(404)))
    created, message = ha_automation.create_automation_from_yaml(CARD, YAML)
    assert created is None
    assert "could not be read back" in message


@pytest.mark.parametrize("bad", [
    YAML.replace("light.turn_off", "lock.unlock"),
    YAML.replace("light.guest", "light.unknown"),
    YAML + "condition: []\n",
    YAML.replace("23:30", "29:40"),
])
def test_reject_unsupported_config(ha, bad):
    assert ha_automation.create_automation_from_yaml(CARD, bad)[0] is False
    ha[0].assert_not_called()
