from unittest.mock import Mock

import pytest

from core import following, insight_data, notifications


def test_sensor_crossings_and_recovery(monkeypatch):
    readings = iter(["12", "unknown", "19", "21", "15", "22"])
    monkeypatch.setattr("tools.ha_client._get_state", lambda sensor: {"state": next(readings)})
    row = following.save(following.Watch(question="Office", sensor="sensor.office", above=18))
    engine = Mock()
    engine._cancelled.return_value = False
    for count in (0, 0, 1, 1, 1, 2):
        following.change(row["id"], "check")
        following.run(engine, following.due())
        assert notifications.get_store().unread_count() == count
        assert following.due() is None
    saved, = insight_data.records("following")
    assert saved["history"][4]["status"] == "No reliable observation"
    assert saved["last"] == "22"


def test_damaged_watch_cannot_starve_or_overwrite_other_checks(monkeypatch):
    broken = insight_data.put("following", {"paused": False, "external": "true"})
    row = following.save(following.Watch(question="Office", sensor="sensor.office"))
    assert following.due() == row
    engine = Mock()
    engine._cancelled.return_value = False
    monkeypatch.setattr("tools.ha_client._get_state", lambda _: {"state": "19"})
    following.run(engine, row)
    assert following.due() is None
    assert broken in insight_data.records("following")


def test_management_and_inflight_delete(monkeypatch):
    following.command("Follow the heating every 2 days")
    assert "the heating" in following.command("List saved investigations")
    row = following.due()
    assert row["hours"] == 48
    following.command("Pause investigation the heating")
    assert not following.due()
    following.command("Resume investigation the heating")
    assert following.due()
    following.command("Delete investigation the heating")
    engine = Mock()
    engine._cancelled.return_value = False
    monkeypatch.setattr(following, "observe", lambda *_: ("test", "test", "notes", True))
    following.run(engine, row)
    assert not insight_data.records("following")
    with pytest.raises(ValueError):
        following.save(following.Watch(question="Office", above=12))


def test_local_question_requires_observed_quote(monkeypatch):
    engine = Mock()
    engine._serving_model_is_remote.return_value = engine._cancelled.return_value = False
    client = engine._serving_client.return_value
    client.generate.side_effect = ['{"quote":"Power use is high"}', '{"quote":"Imaginary reading"}']

    def retrieve(*args):
        args[-1].append(("get_energy_overview", "power", "Power use is high"))
        return [], 1, False

    engine._tool_loop.side_effect = retrieve
    row = following.save(following.Watch(question="Electricity usage"))
    assert following.observe(engine, row)[1] == "Power use is high"
    assert following.observe(engine, row) is None


def test_saved_check_stays_local_unless_remote_model_opted_in(monkeypatch):
    engine = Mock()
    engine._serving_model_is_remote.return_value = True
    engine._cancelled.return_value = False
    engine._tool_loop.return_value = ([], 1, False)
    row = following.save(following.Watch(question="Electricity usage"))
    monkeypatch.setattr("tools._config.config", {"proactive": {"allow_web": True}})
    assert following.observe(engine, row) is None
    engine._tool_loop.assert_not_called()
    monkeypatch.setattr(
        "tools._config.config", {"proactive": {"allow_web": True, "allow_remote_model": True}},
    )
    # Opt-in lifts the gate: the check runs its tool loop (no evidence scripted,
    # so the observation is still None, but the model was reached).
    assert following.observe(engine, row) is None
    engine._tool_loop.assert_called_once()


def test_external_consent_ranking_recovery_and_change(monkeypatch):
    from tools import search_web

    config = {"proactive": {"allow_web": False}}
    monkeypatch.setattr("tools._config.config", config)
    monkeypatch.setattr(search_web, "SEARXNG_URL", "http://localhost/search")
    a = {"url": "https://example.org/releases?utm_source=test", "content": "Release one"}
    b = {"url": "https://example.org/news", "content": "News"}
    search = Mock(side_effect=[[a, b], [b, {**a, "url": "https://example.org/releases"}], [],
                               [b, {**a, "content": "Release two"}]])
    monkeypatch.setattr(search_web, "searxng_search", search)
    watch = following.Watch(question="Software releases", external=True)
    with pytest.raises(ValueError):
        following.save(watch)
    config["proactive"]["allow_web"] = True
    row = following.save(watch)
    config["proactive"]["allow_web"] = False
    assert following.due() is None
    assert following.observe(None, row) is None
    search.assert_not_called()
    config["proactive"]["allow_web"] = True
    engine = Mock()
    engine._cancelled.return_value = False
    for count in (0, 0, 0, 1):
        following.change(row["id"], "check")
        following.run(engine, following.due())
        assert notifications.get_store().unread_count() == count
    assert "Release two" in notifications.get_store().list_cards()[0][0]["body"]
    assert all(c.args == ("Software releases",) and c.kwargs == {"num_results": 5}
               for c in search.call_args_list)


def test_external_price_filter(monkeypatch):
    from tools import search_web

    monkeypatch.setattr("tools._config.config", {"proactive": {"allow_web": True}})
    monkeypatch.setattr(search_web, "SEARXNG_URL", "http://localhost/search")
    row = following.save(following.Watch(question="Flights to Rome", external=True, currency="£", below=200))
    hit = {"url": "https://example.org", "content": "$5 or £220"}
    monkeypatch.setattr(search_web, "searxng_search", lambda *a, **kw: [hit])
    assert not following.observe(None, row)[3]
    hit["content"] = "Fares from £190.50"
    assert following.observe(None, row)[3]
    hit["content"] = "No flights"
    assert following.observe(None, row) is None
    hit["content"] = "From £1234567 or £149,99"
    assert following.observe(None, row) is None


def test_partial_results_return_quietly(monkeypatch):
    from tools import search_web

    monkeypatch.setattr("tools._config.config", {"proactive": {"allow_web": True}})
    monkeypatch.setattr(search_web, "SEARXNG_URL", "http://localhost/search")
    a = {"url": "https://example.org/a", "content": "Release"}
    b = {"url": "https://example.org/b", "content": "News"}
    search = Mock(side_effect=[[a, b], [b], [b, a]])
    monkeypatch.setattr(search_web, "searxng_search", search)
    row = following.save(following.Watch(question="Updates", external=True))
    engine = Mock()
    engine._cancelled.return_value = False
    for _ in range(3):
        following.change(row["id"], "check")
        following.run(engine, following.due())
    assert not notifications.get_store().unread_count()


def test_revoking_web_during_lookup_discards_response(monkeypatch):
    config = {"allow_web": True}
    monkeypatch.setattr("tools._config.config", {"proactive": config})
    row = following.save(following.Watch(question="Updates", external=True))
    engine = Mock()
    engine._cancelled.return_value = False

    def observe(*args):
        config["allow_web"] = False
        return {"site": "digest"}, "News", "SearXNG", True

    monkeypatch.setattr(following, "observe", observe)
    following.run(engine, row)
    assert insight_data.records("following") == [row]


def test_paused_watch_stays_paused_and_stale_dispatch_is_blocked(monkeypatch):
    watch = following.Watch(question="Office", sensor="sensor.office")
    row = following.save(watch)
    following.change(row["id"], "pause")
    watch.question = "Office temperature"
    assert following.save(watch, row["id"])["paused"]
    assert not following.due()
    observe = Mock()
    monkeypatch.setattr(following, "observe", observe)
    engine = Mock()
    engine._cancelled.return_value = False
    following.run(engine, row)
    observe.assert_not_called()


# ---------------------------------------------------------------------------
# Self-learning review R6: learned playbooks stay forgettable and listable


def test_playbook_forget_and_list_commands():
    from core import personal_guidance

    personal_guidance.save("playbooks", personal_guidance.Playbook(
        trigger="boiler repair", steps="Check the fault code first", completion="Hot radiators"))
    assert following.command("list playbooks") == "boiler repair"
    assert following.command("forget the playbook about boiler repair") == (
        'Forgot the playbook about "boiler repair".'
    )
    assert following.command("forget the playbook about skiing") == "I don't have a playbook about that."
    assert following.command("what playbooks do you know") == "I haven't learned any playbooks yet."


def test_fact_list_and_forget_commands(tmp_path, monkeypatch):
    from tools import notes, notes_root

    monkeypatch.setattr(notes_root, "get_notes_root", lambda: tmp_path)
    monkeypatch.setattr(notes, "_after_write", lambda _path: None)
    notes.remember_fact("The boiler is in the loft")
    notes.remember_fact("The user lives in Berlin")
    assert following.command("list your facts") == (
        "The boiler is in the loft; The user lives in Berlin"
    )
    assert following.command("forget the fact about the boiler") == "Forgot 1 fact about the boiler."
    # Forgotten, and forgettable exactly once.
    assert following.command("forget the fact about the boiler") == "I don't have any facts about that."
    assert following.command("what facts do you know") == "The user lives in Berlin"
