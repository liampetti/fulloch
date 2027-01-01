from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core import following, insight_data, notifications, proactive
from core.satellite_context import current_user_identity
from server import household
from server.routes_notifications import register_notification_routes


@pytest.fixture
def people(monkeypatch, tmp_path):
    monkeypatch.setattr(household, "household_enabled", lambda *args: True)
    monkeypatch.setattr(household, "PEOPLE_DIR", tmp_path / "people")
    people = [household.resolve_identity(name) for name in ("alex", "sam")]
    monkeypatch.setattr("server.profile_store.list_enabled_profiles", lambda: people)
    monkeypatch.setattr(household, "identity_for_user", lambda name: next(p for p in people if p.user_id == name))
    return people


def test_private_runs_bind_and_restore_owner(people, monkeypatch):
    assert proactive.scoped_tools() == {"get_home_overview", "get_energy_overview"}
    shared = notifications.get_store()
    mirror = Mock()
    shared.set_integration_listener(mirror)
    shared.set_listener(mirror)
    token = current_user_identity.set(people[0])
    try:
        assert "search_notes" in proactive.scoped_tools()
        following.save(following.Watch(question="private question", sensor="sensor.office", above=1))
    finally:
        current_user_identity.reset(token)

    seen = []

    def observe(engine, row):
        seen.append(current_user_identity.get())
        return "True", "private result", "search_notes", True

    monkeypatch.setattr(following, "observe", observe)
    engine = SimpleNamespace(claim_saved_run=lambda: True, _cancelled=lambda: False)
    following.run_due(engine)
    assert seen == [people[0]]
    assert current_user_identity.get() is None
    mirror.assert_not_called()
    assert not shared.unread_count()
    for index, person in enumerate(people):
        token = current_user_identity.set(person)
        try:
            assert notifications.get_store().unread_count() == 1 - index
            assert len(insight_data.records("following")) == 1 - index
        finally:
            current_user_identity.reset(token)


def test_dashboard_isolation(people, tmp_path):
    app = FastAPI()
    ctx = SimpleNamespace(config_path=tmp_path / "config.yml", assistant=Mock(), sse_broadcast=Mock())
    register_notification_routes(app, ctx, require_ready=lambda: None)
    with TestClient(app) as client:
        token = current_user_identity.set(people[0])
        try:
            card = notifications.get_store().create_card(
                kind="insight", title="Private", body="Mine",
                actions=[{"type": "read_aloud"}, {"type": "dismiss"}])
            url = "/notifications/" + card["id"]
            data = client.get("/notifications").json()
            assert data["scope"] == "Personal"
            assert data["cards"][0]["actions"] == [{"type": "dismiss"}]
            assert client.post(url + "/action", json={"type": "read_aloud"}).status_code == 403
        finally:
            current_user_identity.reset(token)
        for identity in (None, people[1]):
            token = current_user_identity.set(identity)
            try:
                assert not client.get("/notifications").json()["cards"]
                assert client.post(url + "/dismiss").status_code == 404
            finally:
                current_user_identity.reset(token)
    ctx.sse_broadcast.assert_not_called()


def test_room_check_fails_closed(monkeypatch):
    monkeypatch.setattr("tools.ha_client._area_entities", lambda *_: ["sensor.kitchen"])
    row = following.save(following.Watch(question="Office", sensor="sensor.office", room="office"))
    assert following.observe(None, row) is None


def test_owner_revocation_blocks_background_work_and_private_voice_listing(people, monkeypatch):
    token = current_user_identity.set(people[0])
    try:
        row = following.save(following.Watch(question="Private check"))
        assert "Private check" not in following.command("List saved investigations", voice=True)
        monkeypatch.setattr(household, "identity_for_user", lambda _: None)
        observe = Mock()
        monkeypatch.setattr(following, "observe", observe)
        following.run(SimpleNamespace(_cancelled=lambda: False), row)
        observe.assert_not_called()
        assert not insight_data.records("following")[0]["history"]
    finally:
        current_user_identity.reset(token)


@pytest.mark.parametrize("revoked_before_start", [True, False])
def test_private_job_never_saves_without_its_owner(people, monkeypatch, revoked_before_start):
    import threading

    from core.background_jobs import BackgroundJobManager, JobStatus

    done = threading.Event()
    user = people[0].user_id
    calls = []

    def worker(*args):
        calls.append("ran")
        people.clear()
        return "private", ""

    if revoked_before_start:
        people.clear()
    monkeypatch.setattr(household, "identity_for_user", lambda _: next(iter(people), None))
    save = Mock()
    manager = BackgroundJobManager(worker, save_result=save, status_listener=lambda job:
                                   done.set() if job.status == JobStatus.FAILED else None)
    manager.submit("Private work", owner_user_id=user)
    assert done.wait(3)
    assert bool(calls) != revoked_before_start
    save.assert_not_called()


def test_shared_satellite_and_restart_keep_private_job_ownership(people, tmp_path):
    from core.background_jobs import BackgroundJobManager

    def manager():
        return BackgroundJobManager(Mock(), admission_check=lambda: False, task_ledger_path=tmp_path / "jobs.json")

    jobs = manager()
    jobs.submit("Private work", origin_source="conversation", origin_satellite_id="kitchen",
                owner_user_id=people[0].user_id)
    for instance in (jobs, manager()):
        assert not instance.jobs_for_thread("kitchen")
        for person in people:
            token = current_user_identity.set(person)
            try:
                assert bool(instance.jobs_for_thread("kitchen")) == (person == people[0])
            finally:
                current_user_identity.reset(token)


def test_household_does_not_infer_shared_ownership_for_legacy_ledger(people, tmp_path):
    import json

    from core.background_jobs import BackgroundJobManager

    ledger = tmp_path / "jobs.json"
    ledger.write_text(json.dumps({"threads": {
        "kitchen": {"task": "Private work", "task_record": {}},
        "office": {"task": "Shared work", "task_record": {}, "owner_user_id": ""},
    }}))
    jobs = BackgroundJobManager(Mock(), task_ledger_path=ledger)
    assert not jobs.jobs_for_thread("kitchen")
    assert jobs.latest_for_thread("office").snapshot.task == "Shared work"


def test_household_skips_checkpoints_with_ambiguous_owners(people, tmp_path):
    import json

    from core.background_jobs import BackgroundJob, BackgroundJobManager, JobSnapshot

    for name in ("legacy", "invalid", "shared"):
        saved = BackgroundJob(name, JobSnapshot("Resume work")).checkpoint()
        if name == "legacy":
            del saved["owner_user_id"]
        elif name == "invalid":
            saved["owner_user_id"] = None
        (tmp_path / f"{name}.json").write_text(json.dumps(saved))
    jobs = BackgroundJobManager(Mock(), admission_check=lambda: False, checkpoint_dir=tmp_path)
    assert jobs.status("legacy") is None and jobs.status("invalid") is None
    assert jobs.status("shared")["task"] == "Resume work"


def test_private_report_followup_cannot_move_to_a_reconnected_satellite(people):
    from core.assistant import Assistant
    from core.background_jobs import BackgroundJobManager, JobStatus

    assistant = Assistant.__new__(Assistant)
    assistant._completed_thinking_reports = {}
    assistant._private_report_entries = {}
    assistant.satellites = {}
    jobs = assistant.thinking_jobs = BackgroundJobManager(Mock(), admission_check=lambda: False)
    identifier = jobs.submit("Private topic", owner_user_id=people[0].user_id, origin_conversation_id="chat")
    job = jobs._jobs[identifier]
    job.status, job.note_id = JobStatus.READY, "private-report"
    assistant._chat_id_provider = lambda: "chat"
    for person in people:
        token = current_user_identity.set(person)
        try:
            entry = assistant._completed_thinking_report_entry("kitchen")
            assert bool(entry) == (person == people[0])
        finally:
            current_user_identity.reset(token)
    assistant._chat_id_provider = lambda: None
    assert assistant._completed_thinking_report_entry("reconnected") is None


def test_profile_jobs_hidden_without_matching_identity_even_after_mode_change(people, monkeypatch):
    from core.assistant import Assistant
    from core.background_jobs import BackgroundJobManager

    assistant = Assistant.__new__(Assistant)
    jobs = assistant.thinking_jobs = BackgroundJobManager(Mock(), admission_check=lambda: False)
    job = jobs.submit("Personal report", owner_user_id=people[0].user_id)
    for person in (people[1], None, people[0]):
        token = current_user_identity.set(person)
        try:
            assert assistant.active_thinking_task(skip_private=True) is None
            assert bool(assistant.active_thinking_task()) == (person == people[0])
            assert bool(assistant.thinking_task_status(job)) == (person == people[0])
            if person != people[0]:
                assert not assistant.cancel_thinking_task(job)
        finally:
            current_user_identity.reset(token)
    monkeypatch.setattr(household, "household_enabled", lambda: False)
    assert assistant.thinking_task_status(job) is None
    assert not assistant.cancel_thinking_task(job)
    assert jobs.active()["id"] == job
