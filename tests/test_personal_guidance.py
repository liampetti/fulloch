from unittest.mock import Mock

import pytest

from core import insight_data
from core import personal_guidance as guidance
from core.deep_think import Reporter
from utils import local_time


def test_playbooks_are_literal_editable_preferences():
    entry = guidance.Playbook(trigger="ski trips", steps="Compare lifts", completion="Total for two")
    row = guidance.save("playbooks", entry)
    assert not guidance.matching("waterski trips")
    assert guidance.matching("Compare SKI TRIPS!")[0]["steps"] == entry.steps
    with pytest.raises(ValueError):
        guidance.save("playbooks", entry)
    entry.steps = "Compare snow cover"
    guidance.save("playbooks", entry, row["id"])
    assert guidance.matching("ski trips")[0]["steps"] == entry.steps
    insight_data.put("playbooks", None, row["id"])
    assert not guidance.matching("ski trips")


def test_guidance_never_expands_tool_scope():
    client = Mock(context_tokens=32000)
    client.generate.return_value = "ok"
    client.count_research_tokens.return_value = 100
    reporter = Reporter(client)
    reporter.as_of = local_time.now()
    reporter.requested_window = reporter.listing = reporter.upcoming = None
    before = reporter.scope_tools("ski trips")
    reporter.personal_playbooks = [{"steps": "Compare lifts", "completion": "Total for two"}]
    reporter.generate("Planning", "Plan", {})
    assert "Compare lifts" in client.generate.call_args.kwargs["user_prompt"]
    assert reporter.scope_tools("ski trips") == before
    reporter.generate("Evidence summary", "Summarise", {})
    assert "Compare lifts" not in client.generate.call_args.kwargs["user_prompt"]


def test_scoped_corrections(monkeypatch):
    from core.satellite_context import current_satellite_ha_area
    from tools import ha_client

    monkeypatch.setattr(ha_client, "list_entities", lambda: [{"entity_id": "light.ceiling", "denied": False}])
    correction = guidance.Correction(trigger="big light", target="light.ceiling", room="office", kind="entity")
    guidance.save_correction(correction)
    assert guidance.entity("big light", ()) is None
    token = current_satellite_ha_area.set("Office")
    try:
        assert ha_client._resolve_entity("Big light", "light") == "light.ceiling"
        assert guidance.entity("Big light", ("lock",)) is None
        assert guidance.entity("another big light", ()) is None
    finally:
        current_satellite_ha_area.reset(token)
    correction.target = "lock.front"
    with pytest.raises(ValueError):
        guidance.save_correction(correction)


def test_correction_dispatch_and_denial(monkeypatch):
    from tools import ha_client, ha_devices

    monkeypatch.setattr(ha_client, "_loaded", True)
    monkeypatch.setattr(ha_client, "HA_TOKEN", "test")
    monkeypatch.setattr(ha_client, "_ENTITY_ALIASES_MULTI", {"side light": ["switch.desk"]})
    monkeypatch.setattr(ha_client, "_DENIED_ENTITIES", frozenset())
    post = Mock()
    monkeypatch.setattr(ha_client, "_post", post)
    guidance.save_correction(guidance.Correction(trigger="desk lamp", target="switch.desk", kind="entity"))
    ha_devices.turn_on("desk lamp")
    post.assert_called_once_with("/api/services/switch/turn_on", json={"entity_id": "switch.desk"})
    monkeypatch.setattr(ha_client, "_DENIED_ENTITIES", frozenset({"switch.desk"}))
    assert ha_devices.turn_off("desk lamp").operation_outcome.code == "voice_denied"
    post.assert_called_once()


def test_response_preferences():
    guidance.save_correction(guidance.Correction(trigger="news", channel="voice", kind="short"))
    assert "brief" in guidance.style("Daily news", "voice")
    assert not guidance.style("Daily news", "text")
    assert not guidance.style("newsletter", "voice")


def test_channel_overrides_general_rule_and_broken_files_do_not_break_turns():
    guidance.save_correction(guidance.Correction(trigger="Always", kind="detail"))
    guidance.save_correction(guidance.Correction(trigger="always", kind="short", channel="voice"))
    assert "brief" in guidance.style("Today", "voice")
    assert "detail" in guidance.style("Today", "text")
    for collection in ("playbooks", "corrections"):
        (insight_data.directory() / f"{collection}.json").write_text("{")
    assert not guidance.style("Today", "voice")
    assert not guidance.matching("Today")


# ---------------------------------------------------------------------------
# Self-learning lifecycle: provenance, usage, archive, safety, patching


def _save_playbook(trigger, steps="Compare lifts and base", completion="Total for two"):
    row = guidance.save("playbooks", guidance.Playbook(trigger=trigger, steps=steps, completion=completion))
    return row


def test_lifecycle_fields_are_stamped_and_usage_is_recorded():
    row = _save_playbook("ski trips")
    assert row["created_at"] > 0
    assert row["use_count"] == 0 and row["last_used"] == 0.0
    assert guidance.matching("ski trips")[0]["steps"]
    stored = next(r for r in insight_data.records("playbooks") if r["id"] == row["id"])
    assert stored["use_count"] == 1 and stored["last_used"] > 0


def test_dashboard_edit_keeps_lifecycle_provenance():
    row = _save_playbook("ski trips")
    guidance.matching("ski trips")  # record a use
    entry = guidance.Playbook(trigger="ski trips", steps="Compare snow cover", completion="A pick list")
    guidance.save("playbooks", entry, row["id"])
    stored = next(r for r in insight_data.records("playbooks") if r["id"] == row["id"])
    assert stored["steps"] == entry.steps
    assert stored["created_at"] == row["created_at"] and stored["use_count"] == 1


def test_dangerous_playbooks_never_reach_the_store():
    for bad in (
        guidance.Playbook(trigger="api setup", steps="Use api_key=abc123 from the vault", completion="Done"),
        guidance.Playbook(trigger="boiler", steps="Then call light.turn_on to test", completion="Done"),
        guidance.Playbook(trigger="login flow", steps="POST with password: hunter2", completion="Done"),
    ):
        with pytest.raises(ValueError):
            guidance.save("playbooks", bad)
    assert not insight_data.records("playbooks")


def test_matching_uses_token_overlap_not_just_literal_phrases():
    _save_playbook("boiler repair")
    # Same words, different order: the literal regex misses, overlap fires.
    assert guidance.matching("repair my boiler at home")[0]["trigger"] == "boiler repair"
    _save_playbook("fix my boiler")
    assert guidance.matching("how do I fix my boiler")[0]["trigger"] == "fix my boiler"
    _save_playbook("bbq smoking", steps="Cold smoke then build fire", completion="Bark set")
    assert not guidance.matching("waterski trips")
    assert guidance.matching("smoking a bbq with cherry wood chips")[0]["trigger"] == "bbq smoking"


def test_variants_wake_a_playbook_the_trigger_would_miss():
    guidance.save("playbooks", guidance.Playbook(
        trigger="boiler repair", variants=["fix the heating"],
        steps="Check the fault code first", completion="Hot radiators",
    ))
    assert guidance.matching("how do I fix the heating")[0]["trigger"] == "boiler repair"


def test_archived_playbooks_never_match_or_list():
    row = _save_playbook("ski trips")
    insight_data.put("playbooks", {**row, "archived_at": 1.0}, row["id"])
    assert not guidance.matching("ski trips")
    assert guidance.playbook_list() == []


def test_save_auto_patches_exact_and_near_duplicates_then_creates():
    action, row = guidance.save_auto(
        guidance.Playbook(trigger="ski trips", steps="Old steps", completion="Old done"))
    assert action == "created" and row["created_at"] > 0
    action, patched = guidance.save_auto(
        guidance.Playbook(trigger="ski trips", steps="New steps", completion="New done"))
    assert action == "patched" and patched["id"] == row["id"]
    assert patched["steps"] == "New steps" and patched["created_at"] == row["created_at"]
    assert len(insight_data.records("playbooks")) == 1
    action, third = guidance.save_auto(
        guidance.Playbook(trigger="bbq smoking", steps="Chips then fire", completion="Bark"))
    assert action == "created" and third["id"] != row["id"]
    assert len(insight_data.records("playbooks")) == 2


def test_forget_and_list_are_user_facing():
    _save_playbook("ski trips")
    _save_playbook("bbq smoking")
    assert guidance.forget_playbook("nothing relevant here") is None
    assert guidance.forget_playbook("the ski trips one") == "ski trips"
    assert guidance.playbook_list() == ["bbq smoking"]


def test_append_correction_is_bounded_and_deduped():
    _save_playbook("ski trips")
    assert guidance.append_correction("ski trips", "  Lifts close early in April  ")
    assert guidance.append_correction("ski trips", "lifts close early in april") is False  # dedupe
    for index in range(5):
        guidance.append_correction("ski trips", f"Correction number {index}")
    row = guidance.matching("ski trips")
    stored = next(r for r in insight_data.records("playbooks") if r["trigger"] == "ski trips")
    assert len(stored["corrections"]) == 3
    assert stored["corrections"][-1] == "Correction number 4"
    assert row[0]["corrections"] == stored["corrections"]
    assert not guidance.append_correction("missing playbook", "anything")
