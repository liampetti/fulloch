from unittest.mock import Mock

import pytest

from core import insight_data, routines
from tools import ha_client
from tools.tool_registry import OperationOutcome


def step(target):
    return OperationOutcome(True, "service_called", {
        "domain": "light", "service": "turn_on", "entity_id": target, "data": {"brightness": 32}})


@pytest.mark.parametrize("kind", ["script", "scene"])
def test_review_install_and_replay(monkeypatch, kind):
    monkeypatch.setattr("tools._config.config", {"proactive": {"create_automations": True}})
    monkeypatch.setattr(ha_client, "HA_TOKEN", "test")
    monkeypatch.setattr(ha_client, "list_entities", lambda: [
        {"entity_id": e, "denied": False} for e in ("light.one", "light.two")])
    post = Mock()
    monkeypatch.setattr(ha_client, "_post", post)
    run = Mock(return_value="OK")
    monkeypatch.setattr(ha_client, "_call_service", run)
    routines.capture([step("light.one"), step("light.two")])
    assert "Review" in routines.command(f"Remember that as a {kind} called film")
    row, = insight_data.records("routines")
    post.assert_not_called()
    uid = row["id"]
    assert "light.two" in str(row["config"])

    def read(path):
        data = row["config"] if path != "/api/states" else [
            {"entity_id": "scene.film", "attributes": {"id": "fulloch_" + uid}}]
        return Mock(json=lambda: data)

    monkeypatch.setattr(ha_client, "_get", read)
    installed = routines.manage(uid, "install")
    with pytest.raises(ValueError):
        routines.manage(uid, "install")
    post.assert_called_once()
    routines.manage(uid, "alias", "movie")
    assert routines.command("Run routine movie") == "OK"
    if kind == "scene":
        run.assert_called_once_with(kind, "turn_on", installed["entity"])
    else:
        run.assert_not_called()
        post.assert_called_with(f"/api/services/script/fulloch_{uid}", json={})
    calls = post.call_count, run.call_count
    monkeypatch.setattr(ha_client, "get_denylist", lambda: {"light.one"})
    assert "verify" in routines.command("Run routine movie")
    assert (post.call_count, run.call_count) == calls
    routines.manage(uid, "forget")
    assert not insight_data.records("routines")


def test_mismatched_install_is_verified_without_resubmitting(monkeypatch):
    monkeypatch.setattr("tools._config.config", {"proactive": {"create_automations": True}})
    monkeypatch.setattr(ha_client, "HA_TOKEN", "test")
    monkeypatch.setattr(ha_client, "list_entities", lambda: [{"entity_id": "light.one", "denied": False}])
    post = Mock()
    monkeypatch.setattr(ha_client, "_post", post)
    routines.capture([step("light.one")])
    row = routines.prepare(routines.Draft(phrase="movie"))
    read = Mock()
    read.return_value.json.side_effect = [
        {**row["config"], "id": "different_script"}, row["config"], {**row["config"], "sequence": []},
    ]
    monkeypatch.setattr(ha_client, "_get", read)
    with pytest.raises(ValueError, match="uncertain"):
        routines.manage(row["id"], "install")
    with pytest.raises(ValueError, match="not pending"):
        routines.manage(row["id"], "install")
    assert routines.manage(row["id"], "verify")["state"] == "ready"
    assert "couldn't verify" in routines.command("Run routine movie")
    post.assert_called_once()


def test_no_partial_capture():
    routines.capture([step("light.one"), None])
    with pytest.raises(ValueError):
        routines.prepare(routines.Draft(phrase="movie"))


def test_unrecognised_saved_step_cannot_be_installed(monkeypatch):
    monkeypatch.setattr("tools._config.config", {"proactive": {"create_automations": True}})
    monkeypatch.setattr(ha_client, "HA_TOKEN", "test")
    monkeypatch.setattr(ha_client, "list_entities", lambda: [{"entity_id": "light.one", "denied": False}])
    post = Mock()
    monkeypatch.setattr(ha_client, "_post", post)
    routines.capture([step("light.one")])
    row = routines.prepare(routines.Draft(phrase="movie"))
    row["config"]["sequence"][0]["target"]["area_id"] = "hallway"
    insight_data.put("routines", row, row["id"])
    with pytest.raises(ValueError):
        routines.manage(row["id"], "install")
    post.assert_not_called()
