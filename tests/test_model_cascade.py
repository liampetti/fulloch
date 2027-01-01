"""Run real agent turns with stubbed inference and no model downloads."""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from core import agent_loop
from core.assistant import SUMMARY_MAX_NEW_TOKENS, Assistant
from core.backends import resolve_models
from core.model_cascade import ModelCascade, Tier, research_prefer
from core.slm import ContextExhaustedError, RemoteUnreachable
from core.turn_stats import TurnStats
from server.config_store import read_config, write_models
from server.downloader import plan_assets

PRIMARY = {"backend": "external", "base_url": "http://strata.local:8080/v1", "model": "strata"}


def test_saved_fallbacks_include_downloads_and_respect_cpu_image(tmp_path, monkeypatch):
    path = str(tmp_path / "config.yml")
    llm = {**PRIMARY, "fallbacks": {"local": "ornith", "laya": True}}
    monkeypatch.setenv("FULLOCH_VARIANT", "gpu")
    write_models({"llm": llm}, path)
    models = read_config(path)["models"]
    assert models["llm"] == llm
    resolved = resolve_models(models)
    assert "fallbacks" not in resolved["llm"]["opts"]
    assert {"llm:ornith", "llm:laya"} <= {asset.key for asset in plan_assets(resolved)}
    monkeypatch.setenv("FULLOCH_VARIANT", "cpu")
    with pytest.raises(ValueError, match="not available"):
        write_models(models, path)
    write_models({"llm": {**PRIMARY, "fallbacks": {"laya": True}}}, path)


@pytest.mark.parametrize("backend, options", [
    ("external", {"laya": "false"}), ("external", {"local": "openai"}),
    ("local", {"local": "qwen"}), ("laya", {"laya": True}), ("none", {"laya": True}),
    ("external", {"unknown": 5}), ("external", []),
])
def test_invalid_tiers_rejected(backend, options):
    with pytest.raises(ValueError, match="fallbacks"):
        resolve_models({"llm": {"backend": backend, "fallbacks": options}})


def client(name, context):
    return SimpleNamespace(model=name, context_tokens=context, _fulloch_remote=True,
                           generate=Mock(), ping=Mock(return_value=(True, "")))


@pytest.fixture
def assistant(monkeypatch):
    monkeypatch.setattr(agent_loop, "catchAll", lambda _: None)
    models = {"llm": {**PRIMARY, "fallbacks": {"local": "ornith", "laya": True}}}
    remote, local = client("strata", 12000), client("default", 16384)
    remote.base_url = PRIMARY["base_url"]
    remote.generate.return_value = '{"reply": "From Strata."}'
    local.generate.return_value = '{"reply": "From local."}'
    with (patch("core.assistant.AudioCapture"), patch("core.laya.load_laya") as laya,
          patch("core.llm_openai.load_openai", return_value=(object(), remote)),
          patch("core.assistant.load_slm", return_value=(object(), local))):
        host = Assistant(barge_in="wakeword", wakeword="hey atticus", models=models)
        host.thinking_jobs = Mock()
        host.thinking_jobs.active.return_value = None
        host._load_language_models(host._models["llm"])
        host.model_cascade.models[0].ok = True
        laya.return_value.route.return_value = None
    host._speak_no_ai_fallback = Mock(return_value="No AI available.")
    host._speak_llm_error_fallback = Mock(return_value="Unavailable.")
    host._emit_agent_event = Mock()
    host.replan_stall_cache = []
    host._record_spoken = Mock()
    return host


def turn(host, stats=None):
    return agent_loop.AgentLoop(host, source="text", stats=stats).run("Tell me a story about the sea")


def test_same_turn_failover_cooldown_and_failback(assistant):
    cascade = assistant.model_cascade
    assert turn(assistant) == "From Strata."
    cascade.remote.ping.assert_not_called()
    cascade.local.generate.assert_not_called()
    cascade.remote.generate.side_effect = RemoteUnreachable("connection refused")
    stats = TurnStats()
    assert turn(assistant, stats) == "From local."
    assert "Ornith" in stats.llm_model
    assert assistant.remote_llm_unreachable
    assert assistant.endpoint_location is None
    assert not assistant.supports_image_attachments
    assert [row["state"] for row in cascade.status()] == ["offline", "active", "standby"]
    assert turn(assistant) == "From local."
    assert cascade.remote.generate.call_count == 2
    cascade.remote.generate.side_effect = None
    cascade.probe(cascade.models[0])
    assert assistant.endpoint_location == "lan"
    assert turn(assistant) == "From Strata."
    assistant.laya_router.route.assert_not_called()


def test_fast_commands_laya_and_local_restart(assistant, monkeypatch):
    cascade = assistant.model_cascade
    with monkeypatch.context() as m:
        m.setattr(agent_loop, "catchAll", lambda _: {"reply": "Quick answer."})
        assert turn(assistant) == "Quick answer."
        cascade.remote.generate.assert_not_called()
        cascade.local.generate.assert_not_called()
    cascade.remote.generate.side_effect = RemoteUnreachable("offline")
    cascade.local.generate.side_effect = RemoteUnreachable("restarting")
    assistant.laya_router.route.return_value = {"reply": "Handled."}
    stats = TurnStats()
    assert turn(assistant, stats) == "Handled."
    assert stats.route == "laya"
    assert stats.to_payload()["laya"]["model"].startswith("Laya")
    assistant.laya_router.route.return_value = None
    assert turn(assistant) == "No AI available."
    cascade.local.generate.assert_called_once()
    cascade.local._fulloch_process_generation = 2
    cascade.local.generate.side_effect = None
    assert turn(assistant) == "From local."


def test_cancellation_and_context_errors_do_not_cascade(assistant):
    cascade = assistant.model_cascade
    with pytest.raises(ContextExhaustedError):
        cascade.generate(Mock(side_effect=ContextExhaustedError("too big")))
    check = Mock(side_effect=[False, True])
    generate = Mock(side_effect=RemoteUnreachable("cancelled"))
    assert cascade.generate(generate, cancel_check=check) == ""
    generate.assert_called_once_with(cascade.remote)
    assert cascade.active is cascade.remote


def test_web_summary_reuses_results_and_token_limit_on_failover(assistant):
    cascade = assistant.model_cascade
    cascade.remote.generate.side_effect = RemoteUnreachable("connection refused")
    cascade.local.generate.return_value = "A short summary."
    assert assistant._summarise_search_result("raw snippets", cancel_check=None) == "A short summary."
    for model in (cascade.remote, cascade.local):
        model.generate.assert_called_once()
        assert model.generate.call_args.kwargs["user_prompt"] == "raw snippets"
        assert model.generate.call_args.kwargs["max_new_tokens"] == SUMMARY_MAX_NEW_TOKENS
    assert assistant.remote_llm_unreachable


def test_image_failure_skips_text_only_standby(assistant):
    cascade = assistant.model_cascade
    cascade.remote.image_input = True
    assert assistant.supports_image_attachments
    analyse = Mock(side_effect=RemoteUnreachable("offline"))
    with pytest.raises(RemoteUnreachable):
        cascade.generate(analyse, image=True)
    analyse.assert_called_once_with(cascade.remote)
    assert not assistant.supports_image_attachments
    assert cascade.active is cascade.local


def test_stale_probe_cannot_override_foreground_failure():
    cascade = ModelCascade([Tier("one", "api", "Strata", client("strata", 12000), ok=True)])

    def delayed_probe():
        with pytest.raises(RemoteUnreachable):
            cascade.generate(Mock(side_effect=RemoteUnreachable("down")))
        return True, ""

    cascade.remote.health_check = Mock(side_effect=delayed_probe)
    cascade.probe(cascade.models[0])
    assert cascade.active is None


def test_background_workers_are_independent_and_probe_healthy_models():
    slow, fast = client("slow", 1000), client("fast", 1000)
    started, release, checked = threading.Event(), threading.Event(), threading.Event()

    def wait():
        started.set()
        release.wait(3)
        return False, "offline"

    slow.ping.side_effect = wait
    fast.health_check = Mock(side_effect=lambda: (checked.set() or True, ""))
    cascade = ModelCascade([Tier("slow", "api", "Slow", slow), Tier("fast", "api", "Fast", fast, interval=.01)])
    cascade.start()
    try:
        assert started.wait(1) and checked.wait(1)
        assert cascade.status()[0]["state"] == "checking"
        assert cascade.generate(lambda model: model.model) == "fast"
        slow.ping.assert_called_once()
    finally:
        release.set()
        cascade.stop()
    assert not any(thread.is_alive() for thread in cascade._workers)


def test_idle_outage_and_recovery_without_foreground_probes():
    primary, backup = client("preferred", 1000), client("standby", 1000)
    retrying, allow_recovery, verified = threading.Event(), threading.Event(), threading.Event()

    def recover():
        retrying.set()
        return allow_recovery.wait(3), ""

    primary.ping.side_effect = recover
    primary.health_check = Mock(side_effect=[(False, "down"), (True, "")])
    cascade = ModelCascade([Tier("a", "api", "First", primary, ok=True, interval=.01),
                            Tier("b", "api", "Second", backup, ok=True)])
    backup.health_check = Mock(return_value=(True, ""))
    cascade.start()
    try:
        assert retrying.wait(1)
        assert cascade.generate(lambda m: m.model) == "standby"
        primary.health_check.side_effect = lambda: (verified.set() or True, "")
        allow_recovery.set()
        assert verified.wait(1)
        assert cascade.generate(lambda m: m.model) == "preferred"
        primary.ping.assert_called_once()
    finally:
        allow_recovery.set()
        cascade.stop()


def test_model_switch_rechecks_only_changed_server_and_persists_by_id(assistant, tmp_path):
    from server.config_store import set_llm_model_name

    primary = assistant.model_cascade.remote
    primary._priority_id = "first"
    primary.set_model = lambda name: setattr(primary, "model", name)
    primary.health_check = Mock(return_value=(True, ""))
    primary.ping.side_effect = lambda: (verified.set() or True, "")
    verified = threading.Event()
    assistant.model_cascade.local.health_check = Mock(return_value=(True, ""))
    assistant.model_cascade.start()
    try:
        result = assistant.set_llm_model("changed")
        assert result["ok"] and verified.wait(1)
        assert primary.model == "changed"
        path = str(tmp_path / "config.yml")
        # On disk the user has already moved the second endpoint to the top.
        rows = [dict(PRIMARY, id="second"), dict(PRIMARY, id="first")]
        write_models({"llm": {"priority": rows}}, path)
        set_llm_model_name(result["model"], path, endpoint_id=result["endpoint_id"])
        saved = read_config(path)["models"]["llm"]["priority"]
        assert [entry["model"] for entry in saved] == ["strata", "changed"]
    finally:
        assistant.model_cascade.stop()


def test_priority_attempts_two_endpoints_and_respects_local_first(assistant):
    entries = [dict(PRIMARY, id="a", name="Main"), dict(PRIMARY, id="b", name="Backup", base_url="http://b/v1"),
               {"id": "c", "backend": "local", "local_model": "ornith"}, {"id": "d", "backend": "laya"}]
    a, b, local = client("main", 1000), client("backup", 1000), client("local", 1000)
    a.generate.side_effect = RemoteUnreachable("failed")
    b.generate.return_value = '{"reply": "From backup."}'
    b.base_url = "https://example.org/v1"
    local.generate.return_value = '{"reply": "Local."}'
    with (patch("core.llm_openai.load_openai", side_effect=[(object(), a), (object(), b)] * 2),
          patch("core.laya.load_laya"), patch("core.assistant.load_slm", return_value=(object(), local))):
        assistant.slm_model = None
        assistant._load_language_models(resolve_models({"llm": {"priority": entries}})["llm"])
        for tier in assistant.model_cascade.models[:2]:
            assistant.model_cascade.probe(tier)
        stats = TurnStats()
        assert turn(assistant, stats) == "From backup."
        assert stats.model_route == ["Main · main (unavailable)", "Backup · backup"]
        assert assistant.endpoint_location == "external"
        assert turn(assistant) == "From backup."
        a.generate.assert_called_once()
        local.generate.assert_not_called()
        entries.insert(0, entries.pop(2))
        assistant.slm_model = None
        assistant._load_language_models(resolve_models({"llm": {"priority": entries}})["llm"])
        assert turn(assistant) == "Local."
        assert assistant.endpoint_location is None


def test_disabled_entries_are_not_provisioned(tmp_path, monkeypatch):
    monkeypatch.setenv("FULLOCH_VARIANT", "cpu")
    llm = {"priority": [dict(PRIMARY, id="a", enabled=False),
                        {"backend": "local", "local_model": "ornith", "id": "b", "enabled": False}]}
    write_models({"llm": llm}, str(tmp_path / "config.yml"))
    resolved = resolve_models({"llm": llm})
    assert resolved["llm"]["backend"] == "none"
    assert not any(asset.key.startswith("llm:") for asset in plan_assets(resolved))


@pytest.mark.parametrize("entries", [
    [dict(PRIMARY, id="a"), dict(PRIMARY, id="a")],
    [{"id": "a", "backend": "laya"}, dict(PRIMARY, id="b")],
    [{"id": "a", "backend": "llama"}, {"id": "b", "backend": "ornith"}],
    [dict(PRIMARY, id="a", api_key="bad")], [dict(PRIMARY, id="a", base_url="file:///tmp/model")],
])
def test_invalid_priority(entries):
    with pytest.raises(ValueError):
        resolve_models({"llm": {"priority": entries}})


def test_tier_usage_is_attributed_per_call(assistant):
    # The OpenAI-compatible client records usage on `stats` synchronously;
    # the cascade attributes the delta to the tier that served the call.
    cascade = assistant.model_cascade
    remote = cascade.models[0]

    def counting_generate(*args, **kwargs):
        stats = kwargs.get("stats")
        if stats is not None:
            stats.llm_prompt_tokens += 120
            stats.llm_output_tokens += 30
        return '{"reply": "From Strata."}'

    cascade.remote.generate.side_effect = counting_generate
    stats = TurnStats()
    assert turn(assistant, stats) == "From Strata."

    assert remote.calls == 1
    assert remote.failed_calls == 0
    assert remote.prompt_tokens == 120
    assert remote.completion_tokens == 30
    assert stats.llm_prompt_tokens == 120
    rows = {row["id"]: row for row in cascade.status()}
    assert rows[remote.id]["calls"] == 1
    assert rows[remote.id]["prompt_tokens"] == 120
    assert rows[remote.id]["completion_tokens"] == 30


def test_failed_over_calls_are_counted_per_tier(assistant):
    cascade = assistant.model_cascade
    remote, local = cascade.models[0], next(t for t in cascade.models if t.kind == "local")
    cascade.remote.generate.side_effect = RemoteUnreachable("connection refused")

    assert turn(assistant) == "From local."

    assert remote.calls == 1
    assert remote.failed_calls == 1
    assert local.calls == 1
    assert local.failed_calls == 0
    rows = {row["id"]: row for row in cascade.status()}
    assert rows[remote.id]["failed_calls"] == 1
    # The local mock records no usage: honest zeros, not invented numbers.
    assert rows[local.id]["prompt_tokens"] == 0
    # A tier that never served shows no usage rows at all.
    laya_row = next(row for row in cascade.status() if row["kind"] == "laya")
    assert "calls" not in laya_row


def test_tier_capability_defaults_to_compact():
    # The scaling label is declared in config, never inferred from names.
    assert Tier("t", "local", "Some 35B Model").capability == "compact"


# --- Query-aware routing to a capable tier ----------------------------------


def _capable_cascade():
    """Two ready API tiers: a compact first in list order, a capable second."""
    compact = client("compact", 12000)
    capable = client("capable", 32000)
    compact.generate.return_value = "compact answer"
    capable.generate.return_value = "capable answer"
    cascade = ModelCascade([
        Tier("first", "api", "First", compact, ok=True),
        Tier("cap", "api", "Capable", capable, capability="capable", ok=True),
    ])
    return cascade, compact, capable


def test_prefer_capable_tries_capable_tier_first():
    cascade, compact, capable = _capable_cascade()
    # Default ordering is untouched: first ready tier serves.
    assert cascade.generate(lambda m: m.generate()) == "compact answer"
    compact.generate.assert_called_once()
    # A research-shaped caller prefers the declared capable tier.
    assert cascade.generate(lambda m: m.generate(), prefer="capable") == "capable answer"
    capable.generate.assert_called_once()
    assert cascade.capable_active is capable


def test_prefer_capable_falls_back_when_capable_tier_is_down():
    cascade, compact, capable = _capable_cascade()
    cascade.models[1].ok = False
    # Availability failover is unchanged: the ready compact tier still answers.
    assert cascade.generate(lambda m: m.generate(), prefer="capable") == "compact answer"
    capable.generate.assert_not_called()
    assert cascade.capable_active is None


def test_prefer_capable_is_a_no_op_with_a_single_tier():
    # Graceful degradation: one tier configured, behaviour unchanged.
    only = client("only", 12000)
    only.generate.return_value = "only answer"
    cascade = ModelCascade([Tier("solo", "api", "Solo", only, ok=True, capability="capable")])
    assert cascade.capable_active is only
    assert cascade.generate(lambda m: m.generate(), prefer="capable") == "only answer"


def test_research_prefer_classification():
    # Explicit research requests upgrade; quick single-domain turns do not.
    assert research_prefer("research the history of fiji tourism") == "capable"
    assert research_prefer("turn off the hallway lights") is None
    assert research_prefer("what's the weather like today") is None
    # A continuation of an active plan counts as research-shaped work.
    assert research_prefer(None, plan_active=True) == "capable"
    assert research_prefer("any further thoughts on that?", plan_active=True) == "capable"
    # The research prompt profile upgrades too.
    assert research_prefer("and the conclusion?", profile="research") == "capable"
    # Ambiguous turns stay on the compact tier.
    assert research_prefer(None) is None


def test_agent_reply_routes_research_turns_to_capable_tier(assistant):
    cascade = assistant.model_cascade
    capable = client("capable", 32000)
    capable.generate.return_value = '{"reply": "From capable."}'
    cascade.models.append(Tier("cap", "api", "Capable", capable, capability="capable", ok=True))
    stats = TurnStats()
    loop = agent_loop.AgentLoop(assistant, source="text", stats=stats)

    # A quick conversational turn keeps the first-ready compact tier.
    assert loop._generate_agent_reply(
        [], cascade, plan_active=False, user_prompt="tell me a story about the sea",
    ) == '{"reply": "From Strata."}'
    capable.generate.assert_not_called()

    # An explicit research request prefers the capable tier.
    assert loop._generate_agent_reply(
        [], cascade, plan_active=False, user_prompt="research the history of fiji tourism",
    ) == '{"reply": "From capable."}'
    capable.generate.assert_called_once()


def test_research_model_prefers_capable_tier(assistant):
    cascade = assistant.model_cascade
    capable = client("capable", 32000)
    cascade.models.append(Tier("cap", "api", "Capable", capable, capability="capable", ok=True))
    # Research work prefers the capable tier…
    assert assistant._research_model() is capable
    # …unless the caller requires a local model (proactive origin).
    assert assistant._research_model(local_only=True) is cascade.remote
    # With no capable tier ready, the normal active model serves.
    cascade.models[-1].ok = False
    assert assistant._research_model() is cascade.remote


def test_capable_remote_timeouts_widen_only_when_unpinned(assistant, monkeypatch):
    from core import llm_openai

    def fake_load(**kwargs):
        # Mirror load_openai's timeout handling so config-pinned values land
        # on the client the way they do in production; absent values keep the
        # client's own defaults.
        timeouts = {}
        if kwargs.get("read_timeout"):
            timeouts["read_timeout"] = float(kwargs["read_timeout"])
        if kwargs.get("generation_timeout") is not None:
            timeouts["generation_timeout"] = float(kwargs["generation_timeout"])
        return object(), llm_openai.OpenAIClient(
            model="m", base_url="http://x/v1", api_key="k", **timeouts)

    # A capable tier gets roomier default timeouts than the compact 9B-sized
    # ones — only when config pinned nothing.
    with patch("core.llm_openai.load_openai", side_effect=fake_load):
        assistant._load_language_models(
            resolve_models({"llm": {**PRIMARY, "capability": "capable"}})["llm"])
    remote = assistant.model_cascade.remote
    assert remote._read_timeout == llm_openai.CAPABLE_DEFAULT_READ_TIMEOUT
    assert remote._generation_timeout == llm_openai.CAPABLE_DEFAULT_GENERATION_TIMEOUT

    # Config-pinned values always win.
    with patch("core.llm_openai.load_openai", side_effect=fake_load):
        assistant._load_language_models(
            resolve_models({"llm": {**PRIMARY, "capability": "capable",
                                    "read_timeout": 7, "generation_timeout": 9}})["llm"])
    remote = assistant.model_cascade.remote
    assert remote._read_timeout == 7.0
    assert remote._generation_timeout == 9.0

    # Compact tiers keep the defaults untouched.
    with patch("core.llm_openai.load_openai", side_effect=fake_load):
        assistant._load_language_models(resolve_models({"llm": dict(PRIMARY)})["llm"])
    remote = assistant.model_cascade.remote
    assert remote._read_timeout == llm_openai.DEFAULT_READ_TIMEOUT
    assert remote._generation_timeout == llm_openai.DEFAULT_GENERATION_TIMEOUT


def test_report_followup_prefers_capable_tier(assistant, monkeypatch):
    from core import thinking_reports

    assistant._completed_thinking_reports = {"satellite": {"note_id": "fulloch-reports/x-1"}}
    assistant.satellites = {"satellite": object()}
    monkeypatch.setattr(thinking_reports, "read_report", lambda _entry: "## Summary\n\nResult.")
    monkeypatch.setattr(thinking_reports, "read_evidence", lambda _entry: {})
    generate = MagicMock(return_value="Grounded answer.")
    import core.assistant as assistant_module
    monkeypatch.setattr(assistant_module, "generate_slm", generate)
    # Answering a completed report is research-shaped: prefer the capable tier.
    seen = {}

    def fake_generate(operation, **kwargs):
        seen.update(kwargs)
        return operation(assistant.model_cascade.remote)

    monkeypatch.setattr(assistant.model_cascade, "generate", fake_generate)
    assert (
        assistant.answer_completed_thinking_report("satellite", "What did it say?", Mock(return_value=False), None)
        == "Grounded answer."
    )
    assert seen.get("prefer") == "capable"
