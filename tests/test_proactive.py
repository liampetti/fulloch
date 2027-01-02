"""Preemptive investigation engine: gates, sampling, findings contract, filing.

The engine is exercised end-to-end with a scripted fake client and a patched
tool registry; the notification store runs against the per-test isolated path
set in conftest (FULLOCH_NOTIFICATIONS).
"""

import json
import logging
import random
import threading
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from core import notifications as store_mod
from core import proactive
from core import thinking_reports as reports
from core.proactive import ProactiveEngine, validate_findings
from tools.tool_registry import tool_registry
from utils import local_time, prompts

REPORT_URL = "/reports/fulloch-reports/20261201T150431123456Z-compare-solar-costs-12acf010"
# An invalid spec: the window can never match, so gates stay deterministic.
NEVER_QUIET = "25:00-26:00"


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

class FakeClient:
    """Scripted reply queue standing in for OpenAIClient.generate."""

    def __init__(self, replies=(), base_url="http://127.0.0.1:8080/v1"):
        self.replies = list(replies)
        self.base_url = base_url
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        if not self.replies:
            raise AssertionError("FakeClient ran out of scripted replies")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def make_assistant(client=None, **overrides):
    assistant = SimpleNamespace(
        models_ready=threading.Event(),
        satellites={},
        thinking_jobs=None,
        _turn_arbiter=SimpleNamespace(owner=None),
        active_model=client,
        model_cascade=None,
    )
    assistant.models_ready.set()
    for key, value in overrides.items():
        setattr(assistant, key, value)
    return assistant


@pytest.fixture
def procfg(monkeypatch):
    """Patch the config the engine reads; enabled by default."""

    def apply(**values):
        block = {"enabled": True, **values}
        monkeypatch.setattr("tools._config.config", {"proactive": block})
        return block

    return apply


@pytest.fixture
def tool_calls(monkeypatch):
    """Record every investigation tool execution against the real singleton."""
    calls = []

    def execute(name, args=None, kwargs=None):
        calls.append((name, kwargs))
        return "guest AC runtime 6.2h/day vs 4.4h baseline"

    monkeypatch.setattr(tool_registry, "registered_names", lambda: set(proactive.INVESTIGATION_TOOLS))
    monkeypatch.setattr(tool_registry, "describe_tools", lambda names=None, foreground=False: "- fake: desc")
    monkeypatch.setattr(tool_registry, "execute_tool", execute)
    return calls


@pytest.fixture
def telemetry(monkeypatch):
    events = []
    monkeypatch.setattr(proactive, "telemetry_event", lambda kind, **fields: events.append((kind, fields)))
    return events


def _finding(topic="AC runtime", **overrides):
    finding = {
        "topic": topic,
        "summary": "The guest AC ran 40% longer than its own baseline.",
        "why_now": "The spike started after Tuesday and is still going.",
        "confidence": 0.8,
        "relevance": 0.9,
        "evidence": ["guest AC runtime 6.2h/day vs 4.4h baseline"],
        "card": {"kind": "insight", "title": "AC runtime is up 40%", "actions": ["read_aloud"]},
        "deep_think": None,
    }
    finding.update(overrides)
    return finding


def _findings_payload(*findings):
    return json.dumps({"findings": list(findings)})


def _scripted_client(tool_replies, findings_payload, base_url="http://127.0.0.1:8080/v1"):
    return FakeClient([*tool_replies, findings_payload], base_url=base_url)


# ---------------------------------------------------------------------------
# Findings contract
# ---------------------------------------------------------------------------

def test_validate_findings_accepts_valid_payload():
    payload = {"findings": [_finding()]}
    validated = validate_findings(payload)
    assert validated is not None
    assert validated[0]["topic"] == "AC runtime"
    assert validated[0]["confidence"] == 0.8
    assert validated[0]["card"]["actions"] == ["read_aloud"]
    assert validated[0]["deep_think"] is None


def test_validate_findings_accepts_empty_list():
    assert validate_findings({"findings": []}) == []


@pytest.mark.parametrize("kind,draft,action", [
    ("automation_suggestion", {"type": "automation", "entity": "Guest AC",
                               "operation": "turn_off", "time": "23:30"}, "create_automation"),
    ("event", {"type": "calendar", "text": "Check AC", "date": "2099-08-03"}, "add_calendar_event"),
    ("insight", {"type": "todo", "text": "Check AC"}, "add_todo"),
])
def test_actual_proposal_path(kind, draft, action, procfg, monkeypatch, telemetry):
    from core.notification_actions import resolve_action

    procfg(create_automations=True)
    monkeypatch.setattr("tools.ha_client.list_entities", lambda: [
        {"entity_id": "switch.guest", "name": "Guest AC", "denied": False}])
    finding = _finding(card={"kind": kind, "title": "AC", "actions": [], "proposal": draft})
    engine = ProactiveEngine(make_assistant())
    assert engine._file_findings(validate_findings({"findings": [finding]}),
                                 [("get_entity_history", "switch.guest", finding["evidence"][0])],
                                 engine._settings())[0] == 1
    card = store_mod.get_store().list_cards()[0][0]
    prepared = resolve_action(card, action)
    if action == "create_automation":
        assert "switch.guest" in prepared["automation_yaml"]
        assert "23:30:00" in prepared["automation_yaml"]


def test_no_untrusted_yaml_or_ambiguous_target(monkeypatch):
    from core.proposals import prepare

    draft = {"type": "automation", "entity": "Lamp", "operation": "turn_on", "time": "17:00"}
    spec = {"kind": "automation_suggestion", "proposal": draft}
    evidence = [{"source": "get_home_overview", "detail": "Lamp on"}]
    monkeypatch.setattr("tools.ha_client.list_entities", lambda: [
        {"entity_id": f"light.{n}", "name": "Lamp", "denied": False} for n in range(2)])
    assert prepare(spec, evidence) is None
    draft["automation_yaml"] = "anything"
    assert prepare(spec, evidence) is None


def test_overview_to_approved_automation(monkeypatch, procfg, telemetry):
    from unittest.mock import Mock

    from core.notification_actions import run_card_action
    from core.proposals import prepare
    from tools import ha_client, ha_state

    procfg(create_automations=True)
    monkeypatch.setattr(ha_client, "_loaded", True)
    monkeypatch.setattr(ha_client, "HA_TOKEN", "test")
    monkeypatch.setattr(ha_client, "_ENTITY_ALIASES", {"guest lamp": "light.guest", "lamp": "light.other"})
    monkeypatch.setattr(ha_client, "_ENTITY_ALIASES_MULTI", {"guest lamp": ["light.guest"], "lamp": ["light.other"]})
    post = Mock()
    post.return_value.status_code = 200
    monkeypatch.setattr(ha_client, "_post", post)

    def read(path):
        data = ([{"entity_id": "light.guest", "state": "on", "attributes": {"friendly_name": "Guest Lamp"}}]
                if path == "/api/states" else {**post.call_args.kwargs["json"], "id": path.split("/")[-1]})
        return Mock(status_code=200, json=lambda: data)

    monkeypatch.setattr(ha_client, "_get", read)
    registry = SimpleNamespace(execute_tool=lambda *_: ha_state.get_home_overview())
    engine = ProactiveEngine(make_assistant())
    observations = []
    text = engine._execute_tool(registry, "get_home_overview", {}, observations)
    quote = "Lights on: Guest Lamp"
    assert quote in text
    draft = {"type": "automation", "entity": "Lamp", "operation": "turn_off", "time": "22:30"}
    spec = {"kind": "automation_suggestion", "title": "Guest light", "actions": [], "proposal": draft}
    assert prepare(spec, [{"source": "get_home_overview", "detail": quote}]) is None
    draft["entity"] = "Guest Lamp"
    finding = _finding(summary="Guest Lamp is on.", evidence=[quote], card=spec)
    assert engine._file_findings([finding], observations, engine._settings())[0] == 1
    store = store_mod.get_store()
    card, = store.list_cards()[0]
    post.assert_not_called()
    result = run_card_action(store, None, card, "create_automation")
    assert "verified" in result["result"]
    assert post.call_args.kwargs["json"]["action"][0]["target"]["entity_id"] == "light.guest"
    post.assert_called_once()


@pytest.mark.parametrize("payload", [
    {"findings": [], "extra": 1},                      # unknown top-level key
    {"findings": "not a list"},
    {"findings": [_finding()] * 4},                    # over the cap
    {"findings": [{"topic": "x"}]},                    # missing keys
    {"findings": [_finding(topic="")]},                # empty topic
    {"findings": [_finding(confidence=1.5)]},          # out of range
    {"findings": [_finding(confidence=True)]},         # bool is not a number
    {"findings": [_finding(evidence="one string")]},   # evidence not a list
    {"findings": [_finding(evidence=["ok", "  "])]},   # empty evidence entry
    {"findings": [_finding(card={"kind": "rumour", "title": "t", "actions": []})]},
    {"findings": [_finding(deep_think="   ")]},        # blank deep_think is not null
])
def test_validate_findings_rejects_malformed_payloads(payload):
    assert validate_findings(payload) is None


def test_invented_card_actions_are_sanitised_not_fatal():
    # The engine rebuilds card actions itself, so a model that invents an
    # action name (as Ornith-1.5-9B did on 30/12) keeps the finding and
    # loses only the invalid affordances — never the whole run.
    validated = validate_findings({"findings": [_finding(card={
        "kind": "insight", "title": "t",
        "actions": ["reboot_house", "read_aloud", "read_aloud", "speak"],
    })]})
    assert validated is not None
    assert validated[0]["card"]["actions"] == ["read_aloud"]

    non_list = validate_findings({"findings": [_finding(card={
        "kind": "insight", "title": "t", "actions": "read_aloud",
    })]})
    assert non_list is not None
    assert non_list[0]["card"]["actions"] == []


def test_validate_findings_rejects_non_dict():
    assert validate_findings("nope") is None
    assert validate_findings(None) is None


# ---------------------------------------------------------------------------
# Quiet hours
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec,hour,minute,expected", [
    ("23:00-07:00", 23, 30, True),    # wrap: evening side
    ("23:00-07:00", 6, 59, True),     # wrap: morning side
    ("23:00-07:00", 7, 0, False),     # exclusive end
    ("23:00-07:00", 12, 0, False),
    ("08:00-21:00", 8, 0, True),      # inclusive start
    ("08:00-21:00", 20, 59, True),
    ("08:00-21:00", 21, 0, False),
    ("nonsense", 12, 0, False),
    ("", 12, 0, False),
])
def test_quiet_window(spec, hour, minute, expected):
    now = datetime(2026, 1, 1, hour, minute)
    assert proactive.in_time_window(now, spec) is expected


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------

def _engine(client=None, **assistant_kwargs):
    return ProactiveEngine(make_assistant(client, **assistant_kwargs))


@pytest.mark.parametrize("config,enabled", [
    # Enabled by default everywhere; Home Assistant is not a requirement.
    ({}, True),
    ({"home_assistant": {}}, True),
    ({"home_assistant": {}, "proactive": {"max_runs_per_day": 2}}, True),
    ({"home_assistant": {}, "proactive": {"enabled": False}}, False),
    ({"home_assistant": {}, "proactive": {"enabled": "false"}}, False),
    ({"home_assistant": {}, "proactive": False}, False),
])
def test_default_local_discovery(monkeypatch, config, enabled):
    monkeypatch.setattr("tools._config.config", config)
    assert _engine()._settings()["enabled"] is enabled
    # Web sources are allowed by default; only an explicit opt-out disables them.
    assert proactive.web_allowed()


def test_gate_quiet_hours(procfg):
    # A window covering "now" is quiet at any test run time, midnight wrap included.
    now = proactive.local_time.now().replace(second=0, microsecond=0)
    end = now + timedelta(minutes=1)
    procfg(quiet_hours=f"{now:%H:%M}-{end:%H:%M}")
    assert _engine(FakeClient())._block_reason() == "quiet_hours"


def test_saved_checks_leave_room_for_discovery(procfg):
    cfg = procfg(max_runs_per_day=4, quiet_hours="")
    engine = _engine(FakeClient())
    assert not engine._block_reason()
    engine._runs_today = 2
    assert not engine._reserve_discovery_run()
    engine._runs_today = 3
    assert engine._reserve_discovery_run()
    engine._discovery_date = engine._run_date
    assert not engine._reserve_discovery_run()
    engine._discovery_date = ""
    cfg["max_runs_per_day"] = 1
    engine._runs_today = 0
    assert not engine._reserve_discovery_run()


def test_gate_daily_cap(procfg):
    procfg(quiet_hours=NEVER_QUIET, max_runs_per_day=2)
    engine = _engine(FakeClient())
    engine._run_date = proactive.local_time.today().isoformat()
    engine._runs_today = 2
    assert engine._block_reason() == "daily_cap"
    # A new day resets the counter.
    engine._run_date = "2000-01-01"
    assert engine._block_reason() is None


def test_gate_models_warming(procfg):
    procfg(quiet_hours=NEVER_QUIET)
    assistant = make_assistant(FakeClient())
    assistant.models_ready.clear()
    assert ProactiveEngine(assistant)._block_reason() == "models_warming"


def test_gate_no_model(procfg):
    procfg(quiet_hours=NEVER_QUIET)
    assert _engine(None)._block_reason() == "no_model"


def test_gate_remote_model_is_dormant(procfg):
    procfg(quiet_hours=NEVER_QUIET)
    client = FakeClient(base_url="https://api.openai.com/v1")
    assert _engine(client)._block_reason() == "remote_model"


def test_gate_unknown_endpoint_is_dormant(procfg):
    # Privacy is structural: an endpoint we cannot classify as local never runs.
    procfg(quiet_hours=NEVER_QUIET)
    assert _engine(FakeClient(base_url=""))._block_reason() == "remote_model"


def test_gate_remote_model_opt_in_lifts_the_gate(procfg):
    procfg(quiet_hours=NEVER_QUIET)
    client = FakeClient(base_url="https://api.openai.com/v1")
    assert _engine(client)._block_reason() == "remote_model"
    procfg(quiet_hours=NEVER_QUIET, allow_remote_model=True)
    assert _engine(client)._block_reason() is None
    # The opt-in lifts the gate uniformly, including unclassifiable endpoints.
    assert _engine(FakeClient(base_url=""))._block_reason() is None


def test_remote_model_allowed_defaults_off_and_parses_yaml_strings(procfg):
    procfg()
    assert proactive.remote_model_allowed() is False
    procfg(allow_remote_model=True)
    assert proactive.remote_model_allowed() is True
    procfg(allow_remote_model="true")
    assert proactive.remote_model_allowed() is True
    procfg(allow_remote_model="False")
    assert proactive.remote_model_allowed() is False


@pytest.mark.parametrize("variant", ["arbiter", "satellite_turn", "satellite_session", "thinking_job"])
def test_gate_busy(procfg, variant):
    procfg(quiet_hours=NEVER_QUIET)
    kwargs = {}
    if variant == "arbiter":
        kwargs["_turn_arbiter"] = SimpleNamespace(owner="sat-1")
    elif variant == "satellite_turn":
        kwargs["satellites"] = {"sat-1": SimpleNamespace(turn_active=True, active_session=None)}
    elif variant == "satellite_session":
        kwargs["satellites"] = {"sat-1": SimpleNamespace(turn_active=False, active_session=object())}
    else:
        kwargs["thinking_jobs"] = SimpleNamespace(active=lambda: {"id": "j1"})
    assert _engine(FakeClient(), **kwargs)._block_reason() == "busy"


def test_gate_admitted_when_idle(procfg):
    procfg(quiet_hours=NEVER_QUIET)
    assert _engine(FakeClient())._block_reason() is None


def test_manual_run_uses_one_slot_on_scheduler_and_refreshes_status(procfg, tool_calls, telemetry, monkeypatch, tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from server.routes_notifications import register_notification_routes

    procfg(quiet_hours="00:00-00:00", max_runs_per_day=1)
    client = _scripted_client(['{"tool":"get_energy_overview","args":{}}', '{"done":true}'],
                              _findings_payload(_finding()))
    assistant = make_assistant(client)
    app = FastAPI()
    ctx = SimpleNamespace(assistant=assistant, config_path=tmp_path / "config.yml", sse_broadcast=None)
    register_notification_routes(app, ctx, require_ready=lambda: None)
    url = "/notifications/proactive"
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    generate = client.generate

    def gated_generate(**kwargs):
        assert threading.current_thread() is engine._thread
        entered.set()
        assert release.wait(5)
        return generate(**kwargs)

    monkeypatch.setattr(client, "generate", gated_generate)
    engine = ProactiveEngine(assistant)
    reschedule = engine.reschedule

    def scheduled():
        reschedule()
        if engine._last_run:
            finished.set()

    monkeypatch.setattr(engine, "reschedule", scheduled)
    with TestClient(app) as http:
        assert http.get(url).json()["reason"] == "stopped"
        assert http.post(url + "/run").status_code == 409
        assistant._proactive_engine = engine
        engine.start()
        try:
            status = http.get(url).json()
            assert status["reason"] is None and status["next_run"] and status["last_run"] is None
            assert http.post(url + "/run").status_code == 202
            assert entered.wait(5)
            assert http.get(url).json()["reason"] == "running"
            assert http.post(url + "/run").status_code == 409
            release.set()
            assert finished.wait(5)
            status = http.get(url).json()
            assert status["reason"] == "daily_cap"
            assert status["runs_today"] == status["daily_limit"] == 1
            assert status["next_run"] > status["last_run"]
            assert http.post(url + "/run").status_code == 409
            assert tool_calls == [("get_energy_overview", {})]
            assert len(http.get("/notifications").json()["cards"]) == 1
        finally:
            release.set()
            engine.stop()
            engine._thread.join(5)
        assert not engine._thread.is_alive()
        assert engine.request_run() == "stopped"


def test_manual_run_rechecks_gates_and_cannot_overlap_saved_work(procfg, monkeypatch, tool_calls):
    from core import following

    cfg = procfg(quiet_hours="00:00-24:00")
    model = FakeClient()
    engine = _engine(model)
    scanned, release, rescanned = threading.Event(), threading.Event(), threading.Event()

    def scan(_engine):
        if scanned.is_set():
            rescanned.set()
        scanned.set()
        assert release.wait(5)

    monkeypatch.setattr(following, "run_due", scan)
    engine.start()
    try:
        assert scanned.wait(5)
        assert engine.request_run() == "quiet_hours"
        cfg["quiet_hours"] = "00:00-00:00"
        model.base_url = "https://api.example.com"
        assert engine.request_run() == "remote_model"
        model.base_url = "http://localhost"
        with monkeypatch.context() as patch:
            patch.setattr(tool_registry, "registered_names", lambda: set())
            assert engine.request_run() == "no_tools"
        assert engine.request_run() is None
        assert engine.request_run() == "queued"
        assert not engine.claim_saved_run()
        engine._assistant._turn_arbiter.owner = "foreground"
        release.set()
        assert rescanned.wait(5)
        assert engine.status()["reason"] == "busy"
        assert engine.status()["runs_today"] == 0
        assert not model.calls
    finally:
        release.set()
        engine.stop()
        engine._thread.join(5)


def test_gate_remote_cascade_tier_is_dormant(procfg):
    procfg(quiet_hours=NEVER_QUIET)
    remote_tier = SimpleNamespace(ready=True, client=FakeClient(base_url="https://api.openai.com/v1"))
    cascade = SimpleNamespace(models=[remote_tier])
    assert _engine(None, model_cascade=cascade)._block_reason() == "remote_model"
    local_tier = SimpleNamespace(ready=True, client=FakeClient(base_url="http://127.0.0.1:8080/v1"))
    assert _engine(None, model_cascade=SimpleNamespace(models=[local_tier]))._block_reason() is None


def test_gap_jitter_within_bounds(procfg):
    procfg(investigate_min_hours=6)
    engine = ProactiveEngine(make_assistant(), rng=random.Random(1))
    gaps = [engine._next_gap_s() for _ in range(50)]
    assert all(6 * 3600 <= gap <= 9 * 3600 for gap in gaps)
    assert len(set(gaps)) > 1  # randomised, not fixed


# ---------------------------------------------------------------------------
# Sampling pools
# ---------------------------------------------------------------------------

def test_investigation_tools_are_curated_and_web_free():
    from core.deep_think import WEB_TOOL

    assert proactive.INVESTIGATION_TOOLS == {
        "get_home_overview", "get_energy_overview", "get_security_overview",
        "list_entities_in_area", "get_entity_history", "get_area_measurement_history",
        "search_notes", "whats_on", "get_todo_items", "get_conversation_history",
    }
    assert WEB_TOOL not in proactive.INVESTIGATION_TOOLS
    assert len(prompts.PROACTIVE_SEED_PROMPTS) >= 12
    assert len(prompts.PROACTIVE_DIRECTIONS) == 8
    assert prompts.PROACTIVE_DIRECTIONS.keys() == proactive._TOPIC_SOURCES.keys()


def test_household_tools_match_the_deep_think_home_set():
    # Both household research paths must draw from the same data checks.
    from core.deep_think import HOME_TOOLS
    from core.home_data import HOME_DATA_TOOLS

    assert set(HOME_TOOLS) == set(HOME_DATA_TOOLS)
    assert HOME_DATA_TOOLS <= proactive.INVESTIGATION_TOOLS


def test_run_checks_every_direction_and_records_coverage(procfg, tool_calls, telemetry):
    # Every registered data direction is checked on every run — no random
    # subset — and the run record explains what happened afterwards.
    procfg(quiet_hours=NEVER_QUIET)
    payload = _findings_payload(_finding(card=None, why_now=""))  # rejected: kind "none"
    client = _scripted_client(
        ['{"tool": "get_energy_overview", "args": {}}', '{"done": true}'], payload,
    )
    engine = ProactiveEngine(make_assistant(client))
    engine._run_investigation()

    runs = engine.status()["recent_runs"]
    assert len(runs) == 1
    record = runs[0]
    assert record["outcome"] == "ok"
    assert set(record["topics"]) == set(proactive._TOPIC_SOURCES)
    assert record["findings"] == 1
    assert record["cards"] == 0
    assert record["dropped"] == {"low_relevance": 1}


def test_run_record_marks_invalid_findings(procfg, tool_calls, telemetry, caplog):
    procfg(quiet_hours=NEVER_QUIET)
    client = _scripted_client(
        ['{"tool": "get_energy_overview", "args": {}}', '{"done": true}'],
        json.dumps({"findings": "not a list"}),
    )
    engine = ProactiveEngine(make_assistant(client))
    with caplog.at_level(logging.WARNING):
        engine._run_investigation()

    runs = engine.status()["recent_runs"]
    assert len(runs) == 1
    assert runs[0]["outcome"] == "invalid"
    assert runs[0]["cards"] == 0
    # The record says which check failed ...
    assert "not a list" in runs[0]["drop_reason"]
    # ... and the log carries the reason plus what the model actually replied.
    warnings = [record.getMessage() for record in caplog.records]
    assert any("findings dropped" in message and "not a list" in message for message in warnings)


def test_finding_survives_invented_card_action(procfg, tool_calls, telemetry):
    # The 30/12 14:30 run: seven grounded tool calls produced a finding whose
    # card invented an action name, and the whole investigation was dropped at
    # validation. The card must still be filed.
    procfg(quiet_hours=NEVER_QUIET)
    finding = _finding(card={
        "kind": "insight", "title": "Closet light left on overnight",
        "actions": ["read_aloud", "dismiss", "create_automation"],
    })
    client = _scripted_client(
        ['{"tool": "get_energy_overview", "args": {}}', '{"done": true}'],
        _findings_payload(finding),
    )
    engine = ProactiveEngine(make_assistant(client))
    engine._run_investigation()

    cards, _ = store_mod.get_store().list_cards()
    assert len(cards) == 1
    assert cards[0]["title"] == "Closet light left on overnight"
    runs = engine.status()["recent_runs"]
    assert runs[0]["outcome"] == "ok" and runs[0]["cards"] == 1


def test_zero_tool_call_done_is_nudged_once(procfg, tool_calls, telemetry):
    # The 30 Dec 08:56 run: the model replied done without calling a single
    # tool, and the run spent its findings request on nothing. It now gets
    # one bounded nudge to actually investigate.
    procfg(quiet_hours=NEVER_QUIET)
    client = _scripted_client(
        ['{"done": true}', '{"tool": "get_energy_overview", "args": {}}', '{"done": true}'],
        _findings_payload(_finding()),
    )
    engine = ProactiveEngine(make_assistant(client))
    engine._run_investigation()

    assert client.calls[1]["user_prompt"] == prompts.PROACTIVE_STEP_NUDGE
    assert tool_calls == [("get_energy_overview", {})]
    cards, _ = store_mod.get_store().list_cards()
    assert len(cards) == 1


def test_first_step_schema_forces_a_tool_call(procfg, tool_calls, telemetry):
    # Ornith-1.5-9B answers {"done": true} to a schema where done is merely
    # allowed; the first step's grammar must make a tool call the only valid
    # reply, and relax once at least one observation exists.
    procfg(quiet_hours=NEVER_QUIET)
    client = _scripted_client(
        ['{"tool": "get_energy_overview", "args": {}}', '{"done": true}'],
        _findings_payload(_finding()),
    )
    engine = ProactiveEngine(make_assistant(client))
    engine._run_investigation()

    assert client.calls[0]["response_schema"].get("required") == ["tool"]
    assert "required" not in client.calls[1]["response_schema"]


def test_run_that_gathers_nothing_skips_the_findings_request(procfg, tool_calls, telemetry):
    # A second done with zero tool calls ends the run; with no observations
    # there is nothing to ground a finding in, so the findings request — and
    # its guaranteed unsupported drops — are never made.
    procfg(quiet_hours=NEVER_QUIET)
    client = _scripted_client(['{"done": true}', '{"done": true}'], _findings_payload(_finding()))
    engine = ProactiveEngine(make_assistant(client))
    engine._run_investigation()

    assert len(client.calls) == 2  # initial step + nudge; no findings call
    record = engine.status()["recent_runs"][0]
    assert record["outcome"] == "ok"
    assert record["findings"] == 0 and record["cards"] == 0


def test_timeout_run_is_recorded_not_silent(monkeypatch, procfg, tool_calls, telemetry):
    # A run that hits the wall-clock budget used to vanish without a trace;
    # it now lands in the run record, telemetry and log.
    procfg(quiet_hours=NEVER_QUIET)
    monkeypatch.setattr(proactive, "RUN_BUDGET_S", -1.0)
    client = FakeClient()
    engine = ProactiveEngine(make_assistant(client))
    engine._run_investigation()

    assert not client.calls
    record = engine.status()["recent_runs"][0]
    assert record["outcome"] == "timeout"
    assert record["reason"]
    outcomes = [fields.get("outcome") for kind, fields in telemetry
                if kind == "proactive_run" and fields.get("outcome")]
    assert outcomes == ["timeout"]


def test_cancelled_run_is_recorded_not_silent(procfg, tool_calls, telemetry):
    procfg(quiet_hours=NEVER_QUIET)
    client = FakeClient()
    engine = ProactiveEngine(make_assistant(client))
    engine._stop.set()
    engine._run_investigation()

    assert not client.calls
    record = engine.status()["recent_runs"][0]
    assert record["outcome"] == "cancelled"
    assert record["reason"]


def test_seed_and_lookback_rotate_deterministically(procfg, tool_calls, telemetry):
    # Seeds and lookbacks rotate in a fixed order instead of being random,
    # and the record shows which prompt each run used.
    procfg(quiet_hours=NEVER_QUIET)
    seq = ['{"done": true}', _findings_payload()]
    client = FakeClient()

    def cycling_generate(**kwargs):
        client.calls.append(kwargs)
        return seq[(len(client.calls) - 1) % len(seq)]

    client.generate = cycling_generate
    engine = ProactiveEngine(make_assistant(client))
    engine._run_investigation()
    engine._run_investigation()

    runs = list(reversed(engine.status()["recent_runs"]))
    # Rotation starts at run 1, so the first two runs use indices 1 and 2.
    assert [r["seed"] for r in runs] == [
        prompts.PROACTIVE_SEED_PROMPTS[1], prompts.PROACTIVE_SEED_PROMPTS[2]]
    assert [r["lookback"] for r in runs] == [
        prompts.PROACTIVE_LOOKBACKS[1], prompts.PROACTIVE_LOOKBACKS[2]]


def test_discovery_uses_existing_ha_devices_and_registered_tools(monkeypatch, procfg, tool_calls):
    procfg(quiet_hours=NEVER_QUIET)
    monkeypatch.setattr("tools.ha_client._ENTITY_CAPABILITIES", {
        "domain:light": {"light.desk", "light.denied"},
        "sensor:temperature": {"sensor.office"},
        "sensor:power": {"sensor.blocked"},
        "domain:calendar": {"calendar.personal"},
    })
    monkeypatch.setattr("tools.ha_client.get_denylist", lambda: {"light.denied", "sensor.blocked"})
    tools = {"get_home_overview", "get_entity_history", "get_energy_overview"}
    monkeypatch.setattr(tool_registry, "registered_names", lambda: tools)
    client = _scripted_client(['{"done":true}'], _findings_payload())
    _engine(client)._run_investigation()
    system = client.calls[0]["system_prompt"]
    assert "light.desk" in system and "sensor.office" in system
    assert "light.denied" not in system and "sensor.blocked" not in system
    assert "get_energy_overview" not in system and "whats_on" not in system
    assert not tool_calls

    # Household overviews cannot request individual entity histories or personal data.
    assert set(proactive.discovery_topics({"get_home_overview", "get_energy_overview"})) == {"lighting"}
    monkeypatch.setattr("tools.ha_client._ENTITY_CAPABILITIES", {})
    assert "energy" in proactive.discovery_topics({"get_energy_overview"})


# ---------------------------------------------------------------------------
# Tool loop
# ---------------------------------------------------------------------------

def test_tool_loop_runs_allowlisted_tools(procfg, tool_calls, telemetry):
    procfg(quiet_hours=NEVER_QUIET)
    client = _scripted_client(
        ['{"tool": "get_energy_overview", "args": {}}', '{"done": true}'],
        _findings_payload(_finding()),
    )
    engine = ProactiveEngine(make_assistant(client))
    engine._run_investigation()

    assert tool_calls == [("get_energy_overview", {})]
    cards, unread = store_mod.get_store().list_cards()
    assert len(cards) == 1
    assert cards[0]["kind"] == "insight"
    assert cards[0]["title"] == "AC runtime is up 40%"
    assert "Why now:" in cards[0]["body"]
    assert cards[0]["evidence"][0]["source"] == "get_energy_overview"
    outcomes = [fields.get("outcome") for kind, fields in telemetry if kind == "proactive_run"]
    assert "ok" in outcomes


def test_mode_switch_during_discovery_discards_results(monkeypatch, procfg, tool_calls, telemetry):
    procfg(quiet_hours=NEVER_QUIET)
    client = _scripted_client(['{"tool":"search_notes","args":{}}', '{"done":true}'], _findings_payload(_finding()))
    engine = ProactiveEngine(make_assistant(client))
    monkeypatch.setattr("server.household.household_enabled", lambda: bool(tool_calls))
    engine._run_investigation()
    assert tool_calls == [("search_notes", {})]
    assert not store_mod.get_store().unread_count()
    # The discarded run is recorded, not silently dropped.
    runs = engine.status()["recent_runs"]
    assert len(runs) == 1
    assert runs[0]["outcome"] == "interrupted"
    assert runs[0]["reason"]


def test_tool_loop_rejects_unknown_tools_but_counts_them(procfg, tool_calls, telemetry):
    procfg(quiet_hours=NEVER_QUIET)
    client = _scripted_client(
        ['{"tool": "reboot_house", "args": {}}', '{"done": true}'],
        _findings_payload(_finding()),
    )
    engine = ProactiveEngine(make_assistant(client))
    engine._run_investigation()

    # The disallowed name never reached execute_tool, but still consumed budget.
    assert tool_calls == []
    history = client.calls[1]["history"]
    assert any("Unknown tool" in str(entry.get("content", "")) for entry in history)


def test_tool_loop_retry_on_unparseable_step(procfg, tool_calls, telemetry):
    procfg(quiet_hours=NEVER_QUIET)
    client = _scripted_client(
        ["I will look at the energy data now.", '{"done": true}'],
        _findings_payload(_finding()),
    )
    engine = ProactiveEngine(make_assistant(client))
    engine._run_investigation()
    # One retry, then a done; the zero-call nudge consumes the next scripted
    # reply and the run ends quiet — it survived the malformed first reply.
    assert len(client.calls) == 3


def test_tool_failure_is_an_observation_not_a_crash(procfg, tool_calls, telemetry, monkeypatch):
    procfg(quiet_hours=NEVER_QUIET)

    def exploding(name, args=None, kwargs=None):
        raise RuntimeError("HA unreachable")

    monkeypatch.setattr(tool_registry, "execute_tool", exploding)
    client = _scripted_client(
        ['{"tool": "get_energy_overview", "args": {}}', '{"done": true}'],
        _findings_payload(_finding()),
    )
    engine = ProactiveEngine(make_assistant(client))
    engine._run_investigation()
    history = client.calls[-1]["history"]
    assert any("failed: RuntimeError" in str(entry.get("content", "")) for entry in history)


def test_tool_loop_stops_at_wall_clock_budget(procfg, tool_calls, telemetry):
    procfg(quiet_hours=NEVER_QUIET)
    engine = ProactiveEngine(make_assistant(FakeClient()))
    history, calls, exhausted = engine._tool_loop(
        FakeClient(["{}"] * 20), "system", frozenset({"get_energy_overview"}),
        deadline=0.0,  # already past
    )
    assert history == [] and calls == 0 and exhausted is True


# ---------------------------------------------------------------------------
# Filing: cards, confidence floor, cooldown, deep think
# ---------------------------------------------------------------------------

def test_invalid_findings_leave_no_trace(procfg, tool_calls, telemetry):
    procfg(quiet_hours=NEVER_QUIET)
    client = _scripted_client(
        ['{"tool": "get_energy_overview", "args": {}}', '{"done": true}'],
        '{"findings": [{"topic": "x"}]}',
    )
    engine = ProactiveEngine(make_assistant(client))
    engine._run_investigation()

    cards, _ = store_mod.get_store().list_cards()
    assert cards == []
    outcomes = [fields.get("outcome") for kind, fields in telemetry if kind == "proactive_run"]
    assert "invalid" in outcomes


def test_low_confidence_finding_is_not_filed(procfg, tool_calls, telemetry):
    procfg(quiet_hours=NEVER_QUIET)
    client = _scripted_client(
        ['{"tool": "get_energy_overview", "args": {}}', '{"done": true}'],
        _findings_payload(_finding(confidence=0.2)),
    )
    engine = ProactiveEngine(make_assistant(client))
    engine._run_investigation()

    cards, _ = store_mod.get_store().list_cards()
    assert cards == []
    filed = [fields for kind, fields in telemetry if kind == "proactive_finding"]
    assert filed and filed[0]["filed"] is False and filed[0]["reason"] == "low_confidence"


def test_same_finding_is_cooldowned_for_a_week(procfg, tool_calls, telemetry):
    procfg(quiet_hours=NEVER_QUIET)
    payload = _findings_payload(_finding(topic="Guest lights past midnight"))
    replies = ['{"tool":"get_energy_overview"}', '{"done": true}']

    engine = ProactiveEngine(make_assistant(FakeClient([*replies, payload])))
    engine._run_investigation()
    cards, _ = store_mod.get_store().list_cards()
    assert len(cards) == 1

    engine2 = ProactiveEngine(make_assistant(FakeClient([*replies, payload])))
    engine2._run_investigation()
    cards, _ = store_mod.get_store().list_cards()
    assert len(cards) == 1  # no duplicate
    reasons = [fields.get("reason") for kind, fields in telemetry if kind == "proactive_finding"]
    assert "cooldown" in reasons


def test_auto_deep_think_queues_job_and_records_evidence(procfg, tool_calls, telemetry):
    procfg(quiet_hours=NEVER_QUIET)
    queued = []

    def run_thinking(task, origin_source=None):
        queued.append((task, origin_source))
        return {"id": "job123"}

    payload = _findings_payload(_finding(deep_think="Why did guest AC runtime increase?"))
    client = _scripted_client(['{"tool":"get_energy_overview"}', '{"done": true}'], payload)
    engine = ProactiveEngine(make_assistant(client, run_thinking_task=run_thinking))
    engine._run_investigation()

    assert queued == [("Why did guest AC runtime increase?", "proactive")]
    cards, _ = store_mod.get_store().list_cards()
    assert len(cards) == 1
    evidence = cards[0]["evidence"]
    assert {"source": "deep_think_queued", "ref": "job123",
            "detail": "Why did guest AC runtime increase?"} in evidence
    assert [a["type"] for a in cards[0]["actions"]] == ["read_aloud", "dismiss"]


def test_auto_deep_think_off_offers_the_action_instead(procfg, tool_calls, telemetry):
    procfg(quiet_hours=NEVER_QUIET, auto_deep_think=False)
    payload = _findings_payload(_finding(deep_think="Why did guest AC runtime increase?"))
    client = _scripted_client(['{"tool":"get_energy_overview"}', '{"done": true}'], payload)
    engine = ProactiveEngine(make_assistant(client))
    engine._run_investigation()

    cards, _ = store_mod.get_store().list_cards()
    assert len(cards) == 1
    actions = cards[0]["actions"]
    assert [a["type"] for a in actions] == ["read_aloud", "run_deep_think", "dismiss"]
    assert actions[1]["task"] == "Why did guest AC runtime increase?"


def test_deep_think_queue_failure_does_not_block_the_card(procfg, tool_calls, telemetry):
    procfg(quiet_hours=NEVER_QUIET)

    def failing(task, origin_source=None):
        raise RuntimeError("thinking is not ready")

    payload = _findings_payload(_finding(deep_think="Why did guest AC runtime increase?"))
    client = _scripted_client(['{"tool":"get_energy_overview"}', '{"done": true}'], payload)
    engine = ProactiveEngine(make_assistant(client, run_thinking_task=failing))
    engine._run_investigation()

    cards, _ = store_mod.get_store().list_cards()
    assert len(cards) == 1
    assert [a["type"] for a in cards[0]["actions"]] == ["read_aloud", "dismiss"]


@pytest.mark.parametrize("changes", [
    {"relevance": 0.79}, {"confidence": 0.79}, {"card": None}, {"why_now": ""},
    {"evidence": []}, {"evidence": ["The guest AC baseline quadrupled"]},
    {"summary": "A guest left the garage door open."},
    {"summary": "The guest AC caused an unrelated water leak in the kitchen."},
])
def test_rejected_finding_never_starts_research(procfg, changes, telemetry):
    procfg()
    queued = []
    engine = ProactiveEngine(make_assistant(run_thinking_task=lambda *a, **kw: queued.append(a)))
    finding = _finding(deep_think="Why did guest AC runtime increase?", **changes)
    observations = [("get_energy_overview", "energy", _finding()["evidence"][0])]
    assert engine._file_findings([finding], observations, engine._settings())[0] == 0
    assert not queued and not store_mod.get_store().list_cards()[0]
    assert "guest" not in str(telemetry)


def test_research_requires_a_new_card_and_a_supported_question(procfg, monkeypatch):
    procfg()
    queued = []
    engine = ProactiveEngine(make_assistant(run_thinking_task=lambda *a, **kw: queued.append(a)))
    observations = [("get_energy_overview", "energy", _finding()["evidence"][0])]
    with monkeypatch.context() as patch:
        patch.setattr(store_mod.get_store(), "create_card", lambda **kwargs: None)
        finding = _finding(deep_think="Why did guest AC runtime increase?")
        assert engine._file_findings([finding], observations, engine._settings())[0] == 0
    finding = _finding(deep_think="What does the local cinema charge?")
    assert engine._file_findings([finding], observations, engine._settings())[0] == 1
    assert not queued


def test_highest_quality_first_daily_cap_survives_dismissal(procfg):
    procfg()
    engine = ProactiveEngine(make_assistant())
    findings = [
        _finding(topic=topic, summary=topic, confidence=score, evidence=[topic])
        for topic, score in [
            ("Bedroom heating cost doubled", 0.81), ("Kitchen water usage doubled", 0.99),
            ("Front door opens nightly", 0.91),
        ]
    ]
    observations = [("get_home_overview", "home", f["summary"]) for f in findings]
    store = store_mod.get_store()
    for expected in (1, 2):
        assert engine._file_findings(findings, observations, engine._settings())[0] == 1
        cards, _ = store.list_cards()
        assert len(cards) == 1 and cards[0]["body"].startswith(findings[expected]["summary"])
        store.dismiss(cards[0]["id"])
    assert engine._file_findings(findings, observations, engine._settings())[0] == 0


def _fact(**changes):
    return {
        **_finding("Coffee preference", confidence=0.96, relevance=0.95),
        "summary": "I prefer black coffee.",
        "why_now": "Choose suitable breakfast recipes.",
        "evidence": ["I prefer black coffee.", "I usually drink black coffee."],
        "card": {"kind": "fact_suggestion", "title": "Coffee", "actions": []},
        **changes,
    }


@pytest.mark.parametrize("auto_save", [True, False])
def test_suggest_fact_auto_saves_by_default_and_falls_back_to_approval(
    tmp_path, monkeypatch, procfg, tool_calls, telemetry, auto_save,
):
    from tools import notes

    procfg()
    if not auto_save:
        monkeypatch.setattr("tools._config.config", {
            "proactive": {"enabled": True}, "facts": {"auto_save": False},
        })
    monkeypatch.setattr("tools.notes_root.get_notes_root", lambda: tmp_path)
    monkeypatch.setattr(notes, "_after_write", lambda _path: None)  # skip the embedder on writes
    monkeypatch.setattr(notes, "_semantic_search", lambda q: [(0.6, "Noise", "Irrelevant result", "noise.md")])
    for i, quote in enumerate(_fact()["evidence"]):
        (tmp_path / f"day{i}.md").write_text(quote)
    monkeypatch.setattr(tool_registry, "execute_tool", lambda name, args, kwargs: notes.search_notes(**kwargs))
    client = _scripted_client(
        ['{"tool":"search_notes","args":{"query":"black coffee"}}', '{"done":true}'],
        _findings_payload(_fact()),
    )
    ProactiveEngine(make_assistant(client))._run_investigation()
    assert "Irrelevant result" not in str(client.calls[-1]["history"])
    assert "Irrelevant result" in notes.search_notes("another query")  # ordinary floor restored
    cards, unread = store_mod.get_store().list_cards()
    assert unread == 1 and len(cards) == 1
    card = cards[0]
    assert "96%" in card["body"]
    assert {e["ref"] for e in card["evidence"]} == {"day0.md", "day1.md"}
    assert "black coffee" not in str(telemetry)
    if auto_save:
        # Memory smarts: the grounded finding saved itself; the inbox got a
        # read-only record instead of a question.
        assert [row["text"] for row in notes.list_facts()] == [_fact()["summary"]]
        assert card["kind"] == "learned"
        assert {a["type"] for a in card["actions"]} == {"read_aloud", "dismiss"}
    else:
        # Opt-out restores the reviewable card; dismissal never saves.
        assert not notes.list_facts()
        assert card["kind"] == "fact_suggestion"
        assert card["actions"][1] == {"type": "remember_fact", "fact": _fact()["summary"]}
        store_mod.get_store().dismiss(card["id"])
        assert not notes.list_facts()


@pytest.mark.parametrize("case", [
    "disabled", "weak", "expired", "same_note", "missing", "negated", "sensitive",
    "existing", "conflict", "invented_number", "unrelated", "third_party", "speculation",
])
def test_reject_weak_or_conflicting_fact_suggestions(case, procfg, monkeypatch):
    procfg(suggest_facts=case != "disabled")
    engine = ProactiveEngine(make_assistant())
    fact = _fact()
    saved = []
    monkeypatch.setattr("tools.notes.list_facts", lambda: saved)
    if case == "weak":
        fact["confidence"] = 0.89
    if case == "expired":
        fact["card"]["until"] = "2000-01-01"
    if case in {"existing", "conflict"}:
        saved.append({"text": "I avoid black coffee." if case == "conflict" else fact["summary"]})
    if case == "invented_number":
        fact["summary"] = "I prefer black coffee at 8."
    if case == "unrelated":
        fact["evidence"][1] = "I like black tea."
    if case == "third_party":
        fact["evidence"][1] = "My wife loves black coffee."
    if case == "speculation":
        fact["evidence"][1] = "Maybe I like black coffee."
    observations = [("search_notes", f"{i}.md", quote) for i, quote in enumerate(fact["evidence"])]
    if case == "missing":
        observations.pop()
    if case == "same_note":
        observations[1] = ("search_notes", "0.md", fact["evidence"][1])
    if case in {"sensitive", "negated"}:
        prefix = "My password: " if case == "sensitive" else "Never say "
        observations[1] = ("search_notes", "1.md", prefix + fact["evidence"][1])
    assert engine._file_findings([fact], observations, engine._settings())[0] == 0


def test_fact_auto_save_carries_quoted_expiry(tmp_path, monkeypatch, procfg):
    from tools import notes

    procfg()
    monkeypatch.setattr("tools.notes_root.get_notes_root", lambda: tmp_path)
    monkeypatch.setattr(notes, "_after_write", lambda _path: None)
    engine = _engine()
    fact = _fact()
    until = (proactive.local_time.today() + timedelta(days=2)).isoformat()
    fact["card"]["until"] = until

    def file(finding):
        observations = [("search_notes", f"{i}.md", q) for i, q in enumerate(finding["evidence"])]
        return engine._file_findings([finding], observations, engine._settings())[0]

    # A finding that never quotes its expiry date is rejected before saving.
    assert file(fact) == 0
    fact["evidence"][1] += f" Until {until}."
    assert file(fact) == 1
    # The fact saved itself, carrying the quoted expiry into the store.
    assert notes.list_facts()[0]["text"] == f"[until {until}] {_fact()['summary']}"
    store = store_mod.get_store()
    card = store.list_cards()[0][0]
    assert card["kind"] == "learned" and until in card["body"]
    assert {a["type"] for a in card["actions"]} == {"read_aloud", "dismiss"}
    store.dismiss(card["id"])
    # A second grounded finding learns too: the daily cap that governs the
    # card flow no longer blocks the auto path — the ledger cap does that.
    assert file(_fact(topic="Transport", summary="I prefer trains.",
                      evidence=["I prefer trains.", "I usually ride trains."])) == 1
    assert len(notes.list_facts()) == 2


def test_only_actual_user_statements_can_support_facts():
    from tools.ha_state import _format_conversation_history
    from utils.response_language import response

    first, second = _fact()["evidence"]
    events = [
        ({"state": first, "last_changed": "2026-10-01T12:00:00Z"}, response("history_user")),
        ({"state": "Yesterday — You: " + second, "last_changed": "2026-10-02T12:00:00Z"}, "Fulloch"),
    ]
    registry = RecordingRegistry(_format_conversation_history(events, "2026-10-01", None))
    observations = []
    ProactiveEngine._execute_tool(registry, "get_conversation_history", {}, observations)
    assert observations == [("get_conversation_history", "2026-10-01T12:00:00Z", first)]
    assert not ProactiveEngine._ground(_fact(), observations, fact=True)


# ---------------------------------------------------------------------------
# execute_tool sanitisation
# ---------------------------------------------------------------------------

class RecordingRegistry:
    def __init__(self, result="ok", raises=None):
        self.result = result
        self.raises = raises
        self.calls = []

    def execute_tool(self, name, args=None, kwargs=None):
        self.calls.append((name, args, kwargs))
        if self.raises is not None:
            raise self.raises
        return self.result


def test_execute_tool_sanitises_model_arguments():
    registry = RecordingRegistry()
    result = ProactiveEngine._execute_tool(registry, "get_entity_history", {
        "entity_id": "  climate.guest  ",
        "hours": 48,
        "nested": {"a": 1},          # non-scalar: dropped
        "blank": "   ",              # empty after cleaning: dropped
        "long": "y" * 400,           # truncated to 300
        42: "number key",            # non-string key: dropped
    })
    assert result == "ok"
    name, args, kwargs = registry.calls[0]
    assert (name, args) == ("get_entity_history", None)
    assert kwargs == {"entity_id": "climate.guest", "hours": 48, "long": "y" * 300}


def test_execute_tool_caps_argument_count():
    registry = RecordingRegistry()
    ProactiveEngine._execute_tool(registry, "search_notes", {f"k{i}": "v" for i in range(12)})
    assert len(registry.calls[0][2]) == 8


def test_execute_tool_bounds_and_reports_outcomes():
    long_registry = RecordingRegistry(result="z" * 5000)
    assert len(ProactiveEngine._execute_tool(long_registry, "search_notes", None)) == proactive.OBSERVATION_CHARS

    empty_registry = RecordingRegistry(result="")
    assert ProactiveEngine._execute_tool(empty_registry, "search_notes", None) == "(empty result)"

    broken = RecordingRegistry(raises=RuntimeError("boom"))
    assert "failed: RuntimeError" in ProactiveEngine._execute_tool(broken, "search_notes", None)

    # Non-dict args degrade to no kwargs, never a crash.
    plain = RecordingRegistry()
    ProactiveEngine._execute_tool(plain, "search_notes", "not a dict")
    assert plain.calls[0][2] == {}


# ---------------------------------------------------------------------------
# Chart artifacts on finding cards
# ---------------------------------------------------------------------------

def _temperature_chart(title="Guest AC"):
    return {
        "type": "temperature_history",
        "title": title,
        "unit": "°C",
        "current": 22.5, "min": 19.0, "max": 24.0, "target": 23.0,
        "points": [{"time": "2027-01-01T10:00:00+00:00", "value": 22.5}],
    }


def test_execute_tool_collects_chart_artifacts():
    from tools.tool_registry import ArtifactText

    chart = _temperature_chart()
    registry = RecordingRegistry(result=ArtifactText("History for Guest AC: 22.5°C", chart))
    observations, charts = [], []
    text = ProactiveEngine._execute_tool(
        registry, "get_entity_history", {"entity": "Guest AC"}, observations, charts,
    )
    assert charts == [chart]
    assert "History for Guest AC" in text


def test_execute_tool_ignores_non_chart_artifacts():
    from tools.tool_registry import ArtifactText

    registry = RecordingRegistry(result=ArtifactText("ok", {"type": "entity_history_records", "entity": "x"}))
    charts = []
    ProactiveEngine._execute_tool(registry, "get_entity_history", {}, None, charts)
    assert charts == []


def test_finding_card_carries_a_matching_chart(procfg, telemetry):
    procfg(quiet_hours=NEVER_QUIET)
    engine = ProactiveEngine(make_assistant())
    summary = "The Guest AC held 22.5°C overnight."
    quote = "History for Guest AC: held 22.5°C overnight."
    finding = _finding(
        topic="Guest AC", summary=summary, why_now="It is still running.",
        evidence=[quote],
        card={"kind": "insight", "title": "Guest AC overnight", "actions": []},
    )
    observations = [("get_entity_history", "get_entity_history", quote)]
    charts = [_temperature_chart("Guest AC")]
    assert engine._file_findings([finding], observations, engine._settings(), charts)[0] == 1
    card = store_mod.get_store().list_cards()[0][0]
    assert card["artifact"]["type"] == "temperature_history"
    assert card["artifact"]["title"] == "Guest AC"


def test_finding_card_without_a_matching_chart_has_none(procfg, telemetry):
    procfg(quiet_hours=NEVER_QUIET)
    engine = ProactiveEngine(make_assistant())
    quote = "The hallway light ran 6.2h/day vs a 4.4h baseline."
    finding = _finding(topic="Hallway light", summary=quote, evidence=[quote])
    observations = [("get_entity_history", "get_entity_history", quote)]
    # A chart for a different entity must not ride along.
    charts = [_temperature_chart("Guest AC")]
    assert engine._file_findings([finding], observations, engine._settings(), charts)[0] == 1
    card = store_mod.get_store().list_cards()[0][0]
    assert card["artifact"] is None


# ---------------------------------------------------------------------------
# Privacy helpers
# ---------------------------------------------------------------------------

def test_web_allowed_defaults_on_but_honours_opt_out(procfg):
    procfg(quiet_hours=NEVER_QUIET)  # allow_web absent
    assert proactive.web_allowed() is True
    procfg(allow_web=False)
    assert proactive.web_allowed() is False
    procfg(allow_web="false")  # a YAML string must still opt out
    assert proactive.web_allowed() is False
    procfg(allow_web=True)
    assert proactive.web_allowed() is True


def test_deep_think_is_local_only_for_proactive_jobs(procfg):
    procfg(quiet_hours=NEVER_QUIET)
    proactive_job = SimpleNamespace(snapshot=SimpleNamespace(origin_source="proactive"))
    assert proactive.deep_think_is_local_only(proactive_job) is False
    procfg(allow_web=False)
    assert proactive.deep_think_is_local_only(proactive_job) is True
    conversation_job = SimpleNamespace(snapshot=SimpleNamespace(origin_source="conversation"))
    assert proactive.deep_think_is_local_only(conversation_job) is False


# ---------------------------------------------------------------------------
# Report linking: finished Deep Think report -> originating card
# ---------------------------------------------------------------------------

def test_report_hook_links_proactive_card_instead_of_duplicating():
    # get_store() with no argument — the same resolution the hook uses
    # (FULLOCH_NOTIFICATIONS, isolated per test by conftest).
    store = store_mod.get_store()
    card = store.create_card(
        kind="insight",
        title="Guest lights past midnight",
        body="Three nights in a row.",
        evidence=[{"source": "deep_think_queued", "ref": "job42", "detail": "why?"}],
        actions=[{"type": "read_aloud"}, {"type": "dismiss"}],
        fingerprint="fp-proactive-1",
    )
    job = SimpleNamespace(
        id="job42",
        snapshot=SimpleNamespace(origin_source="proactive", task="Why do guest lights run past midnight?"),
    )
    artifact = {"title": "Guest lights report", "report_url": REPORT_URL, "summary": "summary"}
    reports._queue_report_card(job, artifact, "summary")

    updated = store.get(card["id"])
    assert updated["report_url"] == REPORT_URL
    assert updated["actions"][0]["type"] == "open_report"
    cards, _ = store.list_cards()
    assert len(cards) == 1  # linked, not duplicated


def test_report_hook_never_revives_a_dismissed_or_missing_finding():
    store = store_mod.get_store()
    card = store.create_card(
        kind="insight", title="Guest lights", body="Late nights",
        evidence=[{"source": "deep_think_queued", "ref": "job99", "detail": "why?"}],
    )
    store.dismiss(card["id"])
    job = SimpleNamespace(
        id="job99",
        snapshot=SimpleNamespace(origin_source="proactive", task="question"),
    )
    artifact = {"title": "Report", "report_url": REPORT_URL, "summary": "s"}
    reports._queue_report_card(job, artifact, "s")
    assert store.list_cards() == ([], 0)
    job.id = "missing"
    reports._queue_report_card(job, artifact, "s")
    assert store.list_cards() == ([], 0)


def test_report_hook_never_raises_on_store_failure(monkeypatch):
    def explode(*args, **kwargs):
        raise OSError("disk gone")

    monkeypatch.setattr(store_mod, "get_store", explode)
    job = SimpleNamespace(id="job1", snapshot=SimpleNamespace(origin_source="proactive", task="t"))
    reports._queue_report_card(job, {"title": "t", "report_url": REPORT_URL, "summary": "s"}, "s")


# ---------------------------------------------------------------------------
# Store query helpers used by the engine
# ---------------------------------------------------------------------------

def test_has_fingerprint_and_find_by_evidence(tmp_path):
    store = store_mod.NotificationStore(tmp_path / "n.json")
    card = store.create_card(
        kind="insight", title="T", body="B",
        evidence=[{"source": "investigation", "ref": "energy", "detail": "d"}],
        actions=[{"type": "dismiss"}],
        fingerprint="fp-1",
    )
    assert store.has_fingerprint("fp-1") is True
    assert store.has_fingerprint("fp-other") is False
    assert store.has_fingerprint("") is False
    assert store.has_fingerprint("fp-1", since_iso="2999-01-01") is False
    assert store.find_by_evidence("investigation", "energy")["id"] == card["id"]
    assert store.find_by_evidence("investigation", "nope") is None
    assert store.find_by_evidence("", "") is None

    # Dismissed cards are no longer linkable.
    store.dismiss(card["id"])
    assert store.find_by_evidence("investigation", "energy") is None


def test_attach_report_url_validates_and_merges(tmp_path):
    store = store_mod.NotificationStore(tmp_path / "n.json")
    card = store.create_card(
        kind="insight", title="T", body="B",
        actions=[{"type": "read_aloud"}, {"type": "dismiss"}],
    )
    assert store.attach_report_url(card["id"], "/reports/secret/file") is None  # bad URL
    assert store.attach_report_url("n-nope", REPORT_URL) is None               # bad id
    updated = store.attach_report_url(card["id"], REPORT_URL)
    assert updated is not None
    assert updated["report_url"] == REPORT_URL
    assert [a["type"] for a in updated["actions"]] == ["open_report", "read_aloud", "dismiss"]
    # Idempotent: no second open_report action.
    again = store.attach_report_url(card["id"], REPORT_URL)
    assert [a["type"] for a in again["actions"]] == ["open_report", "read_aloud", "dismiss"]


# ---------------------------------------------------------------------------
# Startup gating
# ---------------------------------------------------------------------------

def test_start_proactive_engine_gates(monkeypatch):
    from core.assistant import Assistant

    started = []
    monkeypatch.setattr(
        proactive, "ProactiveEngine",
        lambda assistant: SimpleNamespace(start=lambda: started.append(True)),
    )

    holder = SimpleNamespace(_proactive_start_lock=threading.Lock())
    # No home_assistant block: never start, even when enabled.
    monkeypatch.setattr("tools._config.config", {"proactive": {"enabled": True}})
    Assistant._start_proactive_engine(holder)
    assert started == []

    # An incomplete HA setup and explicit opt-outs keep the worker off.
    monkeypatch.setattr("tools.ha_client.HA_TOKEN", "")
    monkeypatch.setattr("tools._config.config", {"home_assistant": {"url": "http://ha"}})
    Assistant._start_proactive_engine(holder)
    monkeypatch.setattr("tools.ha_client.HA_TOKEN", "test")
    monkeypatch.setattr("tools._config.config", {"home_assistant": {}, "proactive": {"enabled": False}})
    Assistant._start_proactive_engine(holder)
    assert started == []
    assert not hasattr(holder, "_proactive_engine")

    # Configured HA defaults to local discovery; explicit on still works.
    monkeypatch.setattr("tools._config.config", {"home_assistant": {}})
    Assistant._start_proactive_engine(holder)
    Assistant._start_proactive_engine(holder)
    assert started == [True]
    holder = SimpleNamespace(_proactive_start_lock=threading.Lock())
    monkeypatch.setattr("tools._config.config", {"home_assistant": {}, "proactive": {"enabled": True}})
    Assistant._start_proactive_engine(holder)
    assert started == [True, True]
    assert holder._proactive_engine is not None


# ---------------------------------------------------------------------------
# Facts review nudge — deterministic housekeeping inside every investigation
# run (no model involvement): at most one quiet card per week, filed only when
# saved facts need attention.
# ---------------------------------------------------------------------------

@pytest.fixture
def nudge_engine(monkeypatch):
    """Engine whose run bails at the tool gate — right after the nudge step."""
    monkeypatch.setattr(tool_registry, "registered_names", lambda: set())
    return ProactiveEngine(make_assistant())


def _fake_facts(monkeypatch, facts, capacity=None):
    monkeypatch.setattr("tools.notes.list_facts", lambda: facts)
    monkeypatch.setattr(
        "tools.notes.facts_capacity",
        lambda: capacity or {"used": 10, "max": 1600, "warn": False, "full": False},
    )


def test_facts_review_nudge_files_for_expiring_fact(nudge_engine, monkeypatch):
    soon = (local_time.today() + timedelta(days=5)).isoformat()
    _fake_facts(monkeypatch, [
        {"index": 0, "date": "2026-01-01", "text": f"Allergic to peanuts [until {soon}]"},
    ])
    nudge_engine._run_investigation()
    cards, _ = store_mod.get_store().list_cards()
    assert len(cards) == 1
    card = cards[0]
    assert card["kind"] == "fact_review"
    assert "Allergic to peanuts" in card["body"]
    assert "expires" in card["body"]
    # The raw [until] marker never reaches the card.
    assert "[until" not in card["body"]


def test_facts_review_nudge_is_weekly(nudge_engine, monkeypatch):
    soon = (local_time.today() + timedelta(days=5)).isoformat()
    _fake_facts(monkeypatch, [
        {"index": 0, "date": "2026-01-01", "text": f"Temp [until {soon}]"},
    ])
    for _ in range(3):
        nudge_engine._run_investigation()
    cards, _ = store_mod.get_store().list_cards()
    assert len(cards) == 1


def test_facts_review_nudge_silent_when_healthy(nudge_engine, monkeypatch):
    far = (local_time.today() + timedelta(days=60)).isoformat()
    _fake_facts(monkeypatch, [
        {"index": 0, "date": "2026-01-01", "text": f"Long lived [until {far}]"},
    ])
    nudge_engine._run_investigation()
    cards, _ = store_mod.get_store().list_cards()
    assert cards == []


def test_facts_review_nudge_fires_at_capacity_warning(nudge_engine, monkeypatch):
    _fake_facts(
        monkeypatch, [],
        capacity={"used": 1400, "max": 1600, "warn": True, "full": False},
    )
    nudge_engine._run_investigation()
    cards, _ = store_mod.get_store().list_cards()
    assert len(cards) == 1
    assert "1400 of 1600 characters" in cards[0]["body"]


def test_facts_review_nudge_skipped_in_household_mode(nudge_engine, monkeypatch):
    monkeypatch.setattr(proactive, "shared_household", lambda: True)
    soon = (local_time.today() + timedelta(days=5)).isoformat()
    _fake_facts(monkeypatch, [
        {"index": 0, "date": "2026-01-01", "text": f"Temp [until {soon}]"},
    ])
    nudge_engine._run_investigation()
    cards, _ = store_mod.get_store().list_cards()
    assert cards == []


def test_facts_review_nudge_failure_never_breaks_a_run(nudge_engine, monkeypatch):
    def boom():
        raise OSError("facts file unreadable")

    monkeypatch.setattr("tools.notes.list_facts", boom)
    nudge_engine._run_investigation()  # must not raise
