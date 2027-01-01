"""Plan continuation and research routing regression tests."""

import json
import logging
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from core import agent_loop as al
from core.agent_emission import route_deep_think_only_tools
from core.agent_plan import TurnPlan, action_key
from core.agent_search import TurnSearch
from core.model_cascade import ModelCascade, Tier
from core.slm import RemoteUnreachable
from tests.test_assistant_web_search import _emissions, _search
from tests.test_assistant_web_search import turn as turn
from tools import ha_client, ha_devices, thinking
from tools.thinking_context import get_handoff
from tools.tool_registry import OutcomeText, ThinkingResult, ToolRegistry
from utils.intents import classify_step
from utils.voice_fastpath import VoiceFastPath


def research_tool(monkeypatch):
    job = {"id": "job-1", "status": "QUEUED"}
    assistant = SimpleNamespace(run_thinking_task=Mock(return_value=job),
                                active_thinking_task=lambda: job)
    monkeypatch.setattr(thinking, "get_current_assistant", lambda: assistant)
    al.tool_registry.register_tool(thinking.deep_think, name="deep_think", aliases=["investigate"])
    return assistant


def test_unrelated_voice_replan_cannot_search_or_queue_from_prior_chat(turn, monkeypatch):
    assistant = research_tool(monkeypatch)
    note = Mock(return_value="An unrelated saved note.")
    al.tool_registry.register_tool(note, name="read_note")
    turn.history.append({"role": "user", "content": "Do a deep analysis of Qwen4."})
    turn.catch.return_value = None
    turn.loop.source = "voice"
    _emissions(turn, {"actions": [{"intent": "read_note", "args": ["tree"]}]}, {
        "actions": [_search("Qwen4 release"), {"intent": "investigate", "args": ["Qwen4 release"]}],
    })

    answer = turn.loop.run("tree, read what's up the tree. i feel down. oh")

    note.assert_called_once_with("tree")
    turn.search.assert_not_called()
    assistant.run_thinking_task.assert_not_called()
    assert "Did you want a background research report?" in answer


def test_explicit_research_in_second_clause_keeps_current_request(turn, monkeypatch):
    assistant = research_tool(monkeypatch)
    turn.catch.return_value = None
    prompt = "So a new Qwen4 model just dropped, do a deep analysis on it."
    _emissions(turn, {"actions": [{"intent": "deep_think", "args": ["Qwen4 release"]}]})

    assert "I'll look into that" in turn.loop.run(prompt)
    assert assistant.run_thinking_task.call_args.args == (prompt,)


def test_action_free_reply_recovers_text_from_delivery(turn):
    turn.catch.return_value = None
    _emissions(turn, {"actions": [{"intent": "reply", "args": []}], "delivery": "No colour chosen."})

    assert turn.loop.run("What's your favourite colour?") == "No colour chosen."


def test_empty_pseudo_reply_retries_the_original_question(turn):
    question = "How can I use my gas BBQ to smoke brisket?"
    answer = "Use indirect heat with one burner on low and the brisket on the unlit side."
    _emissions(turn, {"actions": [{"intent": "reply", "args": []}], "delivery": ""}, {"reply": answer})

    assert turn.loop.run(question) == answer
    first, second = turn.host._generate_with_context_recovery.call_args_list
    # The fixture loop runs source="text", so the real prompt carries the
    # typed-shape Markdown guidance (voice brevity lines are voice-only).
    assert "The dashboard renders your reply as Markdown" in first.kwargs["system_prompt"]
    assert {"role": "user", "content": question} in second.kwargs["history"]
    assert turn.stats.tool_dispatches == 0


def test_sing_me_a_song_does_not_start_spotify(turn):
    playback = Mock(return_value="Playing music on Spotify.")
    al.tool_registry.register_tool(playback, name="play_song")
    turn.catch.return_value = None
    _emissions(turn, {"actions": [{"intent": "play_song", "args": []}]})

    assert "a little song" in turn.loop.run("Sing me a song")
    playback.assert_not_called()
    turn.host._generate_with_context_recovery.assert_not_called()


@pytest.mark.parametrize("name,result,args", [
    ("external_information", "User question: raw results", ["topic"]),
    ("read_note", "October rainfall averaged 80 mm in the retained station records.", ["weather"]),
    ("get_weather_forecast", "Reactive question: Which city?", []),
    ("get_weather_forecast", None, []),
    ("get_weather_forecast", ThinkingResult("Provider unavailable.", status="unavailable",
                                          scope="Weather provider failed."), []),
])
def test_every_replan_kind_preserves_independent_work_and_research(turn, monkeypatch, name, result, args):
    assistant = research_tool(monkeypatch)
    lookup = Mock(return_value=result)
    if name == "external_information":
        turn.search.return_value = result
        lookup = turn.search
    else:
        al.tool_registry.register_tool(lookup, name=name)
    pause = Mock(return_value="Music paused.")
    al.tool_registry.register_tool(pause, name="pause")
    turn.catch.return_value = {"actions": [
        {"intent": name, "args": args},
        {"intent": "pause", "args": [], "depends_on": []},
        {"intent": "investigate", "args": ["seasonal weather trends"]},
    ]}
    prompt = "Give me the forecast, pause music, and investigate seasonal weather trends."
    answer = turn.loop.run(prompt)
    assert "Music paused." in answer
    assert "I'll look into that" in answer
    lookup.assert_called_once()
    pause.assert_called_once()
    turn.host._generate_with_context_recovery.assert_not_called()
    assert assistant.run_thinking_task.call_args.args == (prompt,)
    assert assistant.run_thinking_task.call_args.kwargs["handoff"]["research_brief"]["objective"] == prompt
    assert get_handoff() is None


@pytest.mark.parametrize("search_status", ["evidence", "rejected", "unavailable"])
def test_quote_and_web_lookup_keep_the_full_report_request(turn, monkeypatch, search_status):
    assistant = research_tool(monkeypatch)
    quote = {"symbol": "NVDA", "price": "USD229.28", "numeric_price": 229.28,
             "currency": "USD", "exchange": "NASDAQ", "quoted_at": "2026-10-09T20:30:00-04:00",
             "retrieved_at": "2026-10-10T02:33:41+00:00", "cache_mode": "cache allowed",
             "source_url": "https://example.com/quote"}
    al.tool_registry.register_tool(lambda symbol: ThinkingResult(
        "NVIDIA's latest quoted price is USD229.28.", evidence={"quote": quote}, scope="One market snapshot.",
        artifact={"type": "finance_quote", "quote": quote}), name="get_finance_quote")
    source = {"url": "https://example.com/earnings", "evidence": "Revenue increased 10 percent in the reported quarter.",
              "published_at": "2026-09-01", "eligible": True}
    sources = [source] if search_status == "evidence" else []
    turn.search.return_value = ThinkingResult(
        "User question: NVIDIA results\nOriginal earnings source text.", status=search_status,
        evidence={"query": "NVIDIA results", "sources": sources}, scope="Bounded earnings search.",
        artifact={"type": "web_research", "sources": sources})
    turn.host._summarise_search_result.return_value = "A model-written summary, not source evidence."
    turn.catch.return_value = {"actions": [
        {"intent": "get_finance_quote", "args": ["NVDA"]},
        _search("NVIDIA results"),
        {"intent": "deep_think", "args": ["risks"]},
    ]}
    prompt = "Give me a deep NVIDIA briefing: quote, results, recent news, and uncertainty."
    answer = turn.loop.run(prompt)
    assert "USD229.28" in answer and "I'll look into that" in answer
    assert assistant.run_thinking_task.call_args.args == (prompt,)
    assert assistant.run_thinking_task.call_args.kwargs["handoff"]["research_brief"]["objective"] == prompt
    turn.host._generate_with_context_recovery.assert_not_called()


def test_premature_reply_cannot_drop_a_dependent_save(turn):
    turn.catch.return_value = {"actions": [_search(),
        {"intent": "append_to_today", "args": ["Unresearched guess"], "depends_on": [0]}]}
    _emissions(turn, {"reply": "Here is the news."}, {"actions": [
        {"intent": "append_to_today", "args": ["Grounded findings."], "step_id": 2}]})
    answer = turn.loop.run("Find news and save the findings.")
    assert "Grounded findings." in answer and "Saved the note." in answer
    turn.save.assert_called_once_with("Grounded findings.")
    assert turn.host._generate_with_context_recovery.call_count == 2
    progress = json.loads(turn.host._generate_with_context_recovery.call_args.kwargs["history"][-1]["content"])
    assert progress["steps"][1]["status"] == "pending"
    assert progress["steps"][1]["needs_revision"]


@pytest.mark.parametrize("empty_plan_first", [False, True])
def test_completed_mutation_is_not_repeated_on_replan(turn, empty_plan_first):
    light = Mock(return_value="Lamp on.")
    al.tool_registry.register_tool(lambda target: light(target), name="turn_on", aliases=["light_on"])
    turn.catch.return_value = {"actions": [{"intent": "turn_on", "args": ["lamp"]}, _search()]}
    repeated_action = {"actions": [{"intent": "light_on", "args": {"target": "lamp"}}]}
    emissions = [{"actions": []}, repeated_action] if empty_plan_first else [repeated_action]
    _emissions(turn, *emissions)
    answer = turn.loop.run("Turn on the lamp and find the news.")
    assert "Lamp on." in answer and "Grounded findings." in answer
    light.assert_called_once_with("lamp")
    assert turn.stats.tool_dispatches == 2
    assert turn.host._generate_with_context_recovery.call_count == len(emissions)


def test_exchange_conversion_is_spoken_without_card_metadata(turn):
    artifact = {"type": "finance_exchange_rate", "exchange_rate": {
        "amount": 214, "converted_amount": 148.40258, "quoted_at": "2026-11-06",
    }}
    al.tool_registry.register_tool(
        lambda base, quote, amount: ThinkingResult(
            "214 AUD is approximately 148.40 USD.", evidence={"exchange_rate": artifact["exchange_rate"]},
            artifact=artifact, scope="One exchange rate quote.",
        ), name="get_exchange_rate",
    )
    turn.catch.return_value = {"actions": [{"intent": "get_exchange_rate", "args": ["AUD", "USD", 214]}]}

    assert turn.loop.run("Convert 214 AUD to USD") == "214 AUD is approximately 148.40 USD."
    observations = [event.args[1] for event in turn.host._emit_agent_event.call_args_list
                    if event.args[0] == "observation"]
    assert observations[-1]["artifact"] == artifact


@pytest.mark.parametrize("prompt, fresh", [
    ("How are my shares doing?", False),
    ("How are my stocks going?", False),
    ("How are my shares going", False),
    ("What are my shares upto", False),
    ("What are my shares up to?", False),
    ("Can you check my share portfolio", False),
    ("How's my portfolio doing?", False),
    ("How’s my portfolio doing?", False),
    ("How are my shares doing today?", True),
    ("What are my shares up to now?", True),
])
def test_watchlist_status_is_a_direct_lookup_not_deep_think(turn, monkeypatch, prompt, fresh):
    assistant = research_tool(monkeypatch)
    brief = Mock(return_value="AVL +2.1%, DRGN -0.4%.")
    al.tool_registry.register_tool(lambda fresh=False: brief(fresh=fresh), name="get_watchlist_brief")
    quote = Mock(return_value="No matching ticker.")
    al.tool_registry.register_tool(quote, name="get_finance_quote")

    answer = turn.loop.run(prompt)

    assert "AVL +2.1%" in answer
    brief.assert_called_once_with(fresh=fresh)
    quote.assert_not_called()
    assistant.run_thinking_task.assert_not_called()
    turn.host._generate_with_context_recovery.assert_not_called()


def test_explicit_analysis_request_still_queues_deep_think(turn, monkeypatch):
    assistant = research_tool(monkeypatch)
    al.tool_registry.register_tool(lambda: "Watchlist", name="get_watchlist_brief")
    quote = Mock(return_value="No matching ticker.")
    al.tool_registry.register_tool(quote, name="get_finance_quote")
    prompt = "Do an analysis on my current stock positions"
    _emissions(turn, {"actions": [{"intent": "get_finance_quote", "args": ["portfolio"]}]})

    assert "I'll look into that" in turn.loop.run(prompt)

    assistant.run_thinking_task.assert_called_once()
    assert assistant.run_thinking_task.call_args.args == (prompt,)
    quote.assert_not_called()


def test_distinct_identical_actions_in_original_plan_are_not_suppressed(turn):
    timer = Mock(side_effect=["First timer started.", "Second timer started."])
    al.tool_registry.register_tool(lambda seconds: timer(seconds), name="start_countdown")
    turn.catch.return_value = {"actions": [
        {"intent": "start_countdown", "args": [60]}, {"intent": "start_countdown", "args": [60]}]}
    answer = turn.loop.run("Start two one-minute timers.")
    assert "First timer started." in answer and "Second timer started." in answer
    assert timer.call_count == 2


def test_uncertain_mutation_is_not_retried_blindly(turn):
    light = Mock(side_effect=RuntimeError("lost confirmation after dispatch"))
    al.tool_registry.register_tool(lambda target: light(target), name="toggle")
    turn.catch.return_value = {"actions": [{"intent": "toggle", "args": ["lamp"]}]}
    _emissions(turn, {"actions": [{"intent": "toggle", "args": ["lamp"]}]},
               {"reply": "I couldn't confirm the lamp state."})
    answer = turn.loop.run("Toggle the lamp.")
    # The blocked step's own outcome is still spoken; the canned
    # "Not completed" bookkeeping note is not appended to the reply.
    assert "couldn't confirm" in answer and "Not completed" not in answer
    light.assert_called_once_with("lamp")


@pytest.fixture
def upstairs_service(turn, monkeypatch):
    monkeypatch.setattr(ha_client, "_loaded", True)
    monkeypatch.setattr(ha_client, "_AREA_MAP", {"kitchen": "Kitchen"})
    monkeypatch.setattr(ha_client, "_FLOOR_MAP", {"upstairs": "Upstairs"})
    monkeypatch.setattr(ha_client, "_floor_entities", lambda *args: ["light.upstairs", "light.denied"])
    monkeypatch.setattr(ha_client, "get_denylist", lambda: {"light.denied"})
    service = Mock(side_effect=lambda domain, name, entities, data, text: OutcomeText(
        text, success=True, code="service_called", values={"domain": domain, "entity_id": entities},
    ))
    monkeypatch.setattr(ha_client, "_call_service", service)
    al.tool_registry.register_tool(ha_devices.hassil_area, name="ha_hassil_area")
    return service


def test_upstairs_brightness_voice_fastpath_dispatches_without_model(turn, upstairs_service):
    turn.loop.source = "voice"
    turn.host._hassil_fastpath = SimpleNamespace(voice_fastpath=VoiceFastPath(["en"], "./data/intents"))

    assert turn.loop.run("set upstairs brightness to a hundred percent") == "Lights in Upstairs at 100 percent"
    turn.host._generate_with_context_recovery.assert_not_called()
    upstairs_service.assert_called_once_with(
        "light", "turn_on", ["light.upstairs"], {"brightness": 255}, "Lights in Upstairs at 100 percent",
    )


@pytest.mark.parametrize("corrected", [True, False])
def test_scoped_control_replans_a_known_rejection(turn, upstairs_service, corrected):
    broken = {"intent": "ha_hassil_area", "args": ["upstairs", "light", "brightness", "set", 100]}
    claim = "Everything upstairs is all the way up."
    repair = {"actions": [{
        "intent": "ha_hassil_area", "args": ["floor", "upstairs", "light", "brightness", 100], "step_id": 1,
    }]} if corrected else {"reply": claim}
    _emissions(turn, {"actions": [broken], "delivery": claim}, repair)

    answer = turn.loop.run("set upstairs brightness to a hundred percent")

    if corrected:
        assert answer == "Lights in Upstairs at 100 percent"
        upstairs_service.assert_called_once()
    else:
        assert answer == "That device type is not supported. No command was sent."
        upstairs_service.assert_not_called()
    first, retry = turn.host._generate_with_context_recovery.call_args_list
    assert not any(claim in entry["content"] for entry in turn.history)
    assert not any(entry.get("name") == "argument_repair" for entry in first.kwargs["history"])
    assert any(entry.get("name") == "argument_repair" and "step_id 1" in entry["content"]
               for entry in retry.kwargs["history"])
    progress = json.loads(retry.kwargs["history"][-1]["content"])
    assert progress["steps"][0]["status"] == "blocked"


def test_explicit_independent_tasks_after_research_are_not_dropped(turn, monkeypatch):
    assistant = research_tool(monkeypatch)
    pause = Mock(return_value="Music paused.")
    al.tool_registry.register_tool(pause, name="pause")
    turn.catch.return_value = {"actions": [
        {"intent": "deep_think", "args": ["weather"]},
        {"intent": "append_to_today", "args": ["Guessed report"]},
        {"intent": "pause", "args": [], "depends_on": []}]}
    answer = turn.loop.run("Research weather, save its report when ready, and pause music.")
    assert "I'll look into that" in answer and "Music paused." in answer
    # The dependent save stays pending for the research report; the reply
    # carries no canned bookkeeping note about it.
    assert "Not completed" not in answer
    turn.save.assert_not_called()
    pause.assert_called_once()
    assistant.run_thinking_task.assert_called_once()
    turn.host._generate_with_context_recovery.assert_not_called()


@pytest.mark.parametrize("last_lookup,args", [
    ("get_conversation_history", ["2026-10-12"]),
    ("read_note", ["race context"]),
])
@pytest.mark.parametrize("empty_plan_first", [False, True])
def test_research_acknowledgement_omits_unexecuted_context_lookups(
    turn, monkeypatch, last_lookup, args, empty_plan_first,
):
    assistant = research_tool(monkeypatch)
    history = Mock(return_value="Earlier conversation.")
    note = Mock(return_value="Saved context.")
    al.tool_registry.register_tool(history, name="get_conversation_history")
    al.tool_registry.register_tool(note, name="read_note")
    turn.catch.return_value = None
    research = {"actions": [
        {"intent": "deep_think", "args": ["next Solar League race"]},
        {"intent": "get_conversation_history", "args": ["2026-10-11"]},
        {"intent": last_lookup, "args": args},
    ]}
    _emissions(turn, *([{"actions": []}] if empty_plan_first else []), research)

    prompt = "Give me a deep analysis on the next Solar League race coming up."
    answer = turn.loop.run(prompt)

    assert answer == "I'll look into that and let you know when I'm done."
    history.assert_not_called()
    note.assert_not_called()
    assistant.run_thinking_task.assert_called_once()
    assert turn.host._generate_with_context_recovery.call_count == (2 if empty_plan_first else 1)
    assert assistant.run_thinking_task.call_args.args == (prompt,)
    assert assistant.run_thinking_task.call_args.kwargs["handoff"]["research_brief"]["objective"] == prompt


@pytest.mark.parametrize("queued", [False, True])
def test_suppressing_context_lookup_notice_does_not_change_plan_state(queued):
    registry = ToolRegistry()
    registry.register_tool(lambda query: "", name="deep_think")
    registry.register_tool(lambda date: "", name="get_conversation_history")
    registry.register_tool(lambda content: "", name="append_to_today")
    plan = TurnPlan(registry, lambda name: "read")
    research, history, save = plan.stage([
        {"intent": "deep_think", "args": ["topic"]},
        {"intent": "get_conversation_history", "args": ["2026-10-12"]},
        {"intent": "append_to_today", "args": ["unverified placeholder"]},
    ])
    if queued:
        plan.record(research, classify_step("I'll look into that and let you know when I'm done."))
    history.status = save.status = "blocked"
    history.needs_revision = save.needs_revision = True
    before = plan.progress()

    answer = plan.finish(include_results=True)

    # finish() never tags unfinished work onto the reply; the diagnostic
    # itself still suppresses context lookups queued behind a research
    # handoff and still lists the blocked save — finish() logs it instead
    # of speaking it.
    notice = plan.unfinished()
    assert ("get conversation history" not in notice) is queued
    assert "append to today" in notice
    assert "Not completed" not in answer
    assert plan.progress() == before


def test_executed_lookup_failure_is_not_hidden_by_research_acknowledgement(caplog):
    registry = ToolRegistry()
    registry.register_tool(lambda query: "", name="deep_think")
    registry.register_tool(lambda date: "", name="get_conversation_history")
    plan = TurnPlan(registry, lambda name: "read")
    research, history = plan.stage([
        {"intent": "deep_think", "args": ["topic"]},
        {"intent": "get_conversation_history", "args": ["2026-10-12"], "depends_on": []},
    ])
    plan.record(research, classify_step("I'll look into that and let you know when I'm done."))
    plan.record(history, classify_step(None))

    with caplog.at_level(logging.INFO, logger="core.agent_plan"):
        answer = plan.finish(include_results=True)

    # The acknowledgement goes out clean; the failed lookup stays visible
    # where debugging happens — blocked in the plan state with a reason,
    # and named in the log entry finish() writes instead of tagging the
    # reply with a canned note.
    assert answer == "I'll look into that and let you know when I'm done."
    assert "Not completed" not in answer
    blocked = plan.progress()["steps"][1]
    assert blocked["status"] == "blocked" and blocked["reason"]
    assert any("get conversation history" in record.getMessage() for record in caplog.records)


def test_coalesce_reads_dedupes_equivalent_lookups_and_reindexes_dependencies():
    registry = ToolRegistry()
    registry.register_tool(lambda query: "", name="external_information")
    registry.register_tool(lambda content: "", name="append_to_today")
    plan = TurnPlan(registry, lambda name: "write" if name == "append_to_today" else "read")

    # Equivalent queries (case/spacing only) collapse through the normalised
    # search key, keeping the first occurrence.
    assert plan.coalesce_reads([_search(" Latest  NEWS! "), _search("latest news")]) == [
        _search(" Latest  NEWS! "),
    ]
    # Distinct lookups are all kept.
    assert len(plan.coalesce_reads([_search("news today"), _search("weather tomorrow")])) == 2
    # A write between two identical reads invalidates the cache: a write can
    # change the answer to a later identical read, so it must not be deduped.
    assert len(plan.coalesce_reads([
        _search("news"), {"intent": "append_to_today", "args": ["note"]}, _search("news"),
    ])) == 3

    # depends_on indices are remapped onto the deduplicated plan.
    remapped = plan.coalesce_reads([
        {"intent": "external_information", "args": ["news"], "depends_on": []},
        {"intent": "external_information", "args": ["news"]},
        {"intent": "append_to_today", "args": ["note"], "depends_on": [0, 1]},
    ])
    assert len(remapped) == 2
    assert remapped[-1]["depends_on"] == [0]

    # Malformed dependencies are left untouched for stage() to reject.
    malformed = [_search("news"), {"intent": "external_information", "args": ["news"], "depends_on": [5]}]
    assert plan.coalesce_reads(malformed) == malformed


def test_generation_failure_keeps_results_and_reports_remaining_work(turn):
    turn.catch.return_value = {"actions": [_search(),
        {"intent": "append_to_today", "args": ["Unresearched guess"], "depends_on": [0]}]}
    turn.host._generate_with_context_recovery.side_effect = RuntimeError("backend error")
    answer = turn.loop.run("Find news and save it.")
    assert "Grounded findings." in answer and "Not completed" not in answer
    assert "language model failed" in answer
    turn.save.assert_not_called()


@pytest.mark.parametrize("cascade", [False, True])
def test_remote_outage_after_a_model_plan_preserves_findings_and_pending_goals(turn, cascade):
    if cascade:
        turn.host.model_cascade = ModelCascade([
            Tier("strata", "api", "Strata", SimpleNamespace(model="strata"), ok=True),
            Tier("ornith", "local", "Ornith", object()), Tier("laya", "laya", "Laya", object()),
        ])
        turn.host.laya_enabled = True
        turn.host.laya_router = Mock()
    turn.catch.return_value = None
    turn.host._speak_llm_error_fallback = Mock(return_value="Language model unavailable.")
    turn.host._generate_with_context_recovery.side_effect = [
        json.dumps({"actions": [_search(), {"intent": "append_to_today", "args": ["Guess"], "depends_on": [0]}]}),
        RemoteUnreachable("backend down"),
    ]
    answer = turn.loop.run("Find news and save the actual findings.")
    assert "Grounded findings." in answer and "Not completed" not in answer
    turn.search.assert_called_once()
    turn.save.assert_not_called()
    if cascade:
        assert turn.host._generate_with_context_recovery.call_count == 2
        turn.host.laya_router.route.assert_not_called()


def test_replan_can_replace_a_pending_goal_with_an_alternative_tool(turn):
    lookup = Mock(return_value="Note results from the alternative source.")
    al.tool_registry.register_tool(lambda name: lookup(name), name="read_note")
    turn.catch.return_value = {"actions": [_search(), _search("more detail")]}
    _emissions(turn, {"actions": [{"intent": "read_note", "args": ["news"], "step_id": 2}]},
               {"reply": "The web and saved note agree on the news."})
    assert turn.loop.run("Look up the news and its details.") == "The web and saved note agree on the news."
    lookup.assert_called_once_with("news")
    turn.search.assert_called_once()


def test_each_distinct_raw_lookup_gets_a_composing_replan(turn):
    lookup = Mock(side_effect=["First raw note record.", "Second raw note record."])
    al.tool_registry.register_tool(lambda name: lookup(name), name="read_note")
    turn.catch.return_value = {"actions": [
        {"intent": "read_note", "args": ["first"]}, {"intent": "read_note", "args": ["second"]}]}
    _emissions(turn, {"actions": [{"intent": "read_note", "args": ["second"], "step_id": 2}]},
               {"reply": "The two notes agree on the result."})
    assert turn.loop.run("Compare both notes.") == "The two notes agree on the result."
    assert lookup.call_args_list == [call("first"), call("second")]
    assert turn.host._generate_with_context_recovery.call_count == 2


def test_operation_confirmation_does_not_erase_a_composed_lookup_answer(turn):
    al.tool_registry.register_tool(lambda: "Music paused.", name="pause")
    al.tool_registry.register_tool(lambda name: "Raw note: October rainfall was 80 millimetres.", name="read_note")
    turn.catch.return_value = {"actions": [
        {"intent": "pause", "args": []}, {"intent": "read_note", "args": ["weather"]}]}
    _emissions(turn, {"reply": "I've paused the music. The note records October rainfall of 80 millimetres."})
    answer = turn.loop.run("Pause music and tell me what my weather note says.")
    assert answer == "Music paused. The note records October rainfall of 80 millimetres."


def test_clarification_cannot_claim_an_unexecuted_dependent_action(turn):
    al.tool_registry.register_tool(lambda: ThinkingResult("Which city?", status="needs_input",
        scope="Forecast city is missing."), name="get_weather_forecast")
    turn.catch.return_value = {"actions": [
        {"intent": "get_weather_forecast", "args": []},
        {"intent": "append_to_today", "args": ["Guessed forecast"], "depends_on": [0]}]}
    _emissions(turn, {"reply": "I've saved the forecast. Which city should I use?"})
    answer = turn.loop.run("Get the forecast and save it.")
    assert "I've saved" not in answer and "Which city" in answer
    # The dependent save was never executed; that stays visible in the plan
    # state, not as a canned note on the reply.
    assert "Not completed" not in answer
    turn.save.assert_not_called()


def test_mixed_final_reply_is_not_replaced_by_search_failure(turn):
    al.tool_registry.register_tool(lambda symbol: "NVDA is quoted at USD229.28.", name="get_finance_quote")
    turn.host._summarise_search_result.return_value = "No usable news results."
    turn.catch.return_value = {"actions": [{"intent": "get_finance_quote", "args": ["NVDA"]}, _search()]}
    _emissions(turn, {"reply": "NVDA is quoted at USD229.28; I couldn't verify the news."})
    assert turn.loop.run("Get NVIDIA's quote and news.") == "NVDA is quoted at USD229.28; I couldn't verify the news."


def test_composed_reply_after_failed_lookups_carries_no_canned_tags(turn, caplog):
    """The scooter-price turn: failed lookups must not tag a composed answer.

    Two lookup tools failed, the web search answered the question, and the
    model composed its reply from the search findings. The canned
    "Not completed" suffix and raw failure text used to be appended anyway;
    failure detail now goes to the log and the turn trace instead.
    """
    notes = Mock(side_effect=TypeError("search_notes() takes 1 positional argument but 2 were given"))
    prices = Mock(side_effect=RuntimeError("price provider offline"))
    al.tool_registry.register_tool(notes, name="search_notes")
    al.tool_registry.register_tool(prices, name="find_product_prices")
    reply = "Short answer: $3k is a bit tight; clean examples list near $4,190."
    _emissions(
        turn,
        {"actions": [{"intent": "search_notes", "args": ["Kymco", "200i"]}]},
        {"actions": [{"intent": "find_product_prices", "args": ["Kymco 200i"]}]},
        {"actions": [_search("used Kymco Like 200i price Australia")]},
        {"reply": reply},
    )
    with caplog.at_level(logging.INFO, logger="core.agent_plan"):
        answer = turn.loop.run("how's a 2020 kymco like 200i for $3k?")

    assert answer == reply
    assert "Not completed" not in answer
    # The failures stay visible in the log: one entry per failed step, plus
    # the unfinished-work notice that would have been tagged onto the reply.
    omitted = [record.getMessage() for record in caplog.records if "omitted" in record.getMessage()]
    assert any("search_notes" in message and "failed" in message for message in omitted)
    assert any("find_product_prices" in message and "failed" in message for message in omitted)
    assert any("find product prices" in message for message in omitted)
    # ... and in the turn trace (the info dropdown).
    observations = [entry for entry in turn.host._emit_agent_event.call_args_list
                    if entry.args and entry.args[0] == "observation"]
    assert any(entry.args[1].get("intent") == "search_notes" for entry in observations)


def test_pending_optional_lookups_never_withhold_a_grounded_reply(turn):
    """The 30/12 15:18 scooter turn: a reply grounded in the user's own
    notes was withheld twice because optional web searches stayed pending,
    and the loop burned its remaining calls re-running price queries the
    listings never answered. The reply must be delivered instead — and no
    "Not completed" note tags it."""
    reply = ("Short answer: don't. For $3k a used Vespa is a gamble — an honest, "
             "serviced one is hard to find. Your notes already flag a 2020 Kymco "
             "Like 200i at $3,000 as the standout value in the Illawarra.")
    _emissions(
        turn,
        {"actions": [_search("second-hand Vespa price Illawarra"),
                     _search("best value second-hand scooters")]},
        {"reply": reply},
    )

    answer = turn.loop.run(
        "looking at scooters to buy second hand in the illawarra. should i be "
        "looking at getting a vespa? don't want to spend more than $3k."
    )

    # Delivered on the second call: no repair bounce, no re-search of the
    # pending lookup, and the spoken answer reaches history and TTS.
    assert answer == reply
    assert "Not completed" not in answer
    assert turn.search.call_count == 1
    assert turn.host._generate_with_context_recovery.call_count == 2
    assert turn.host._record_spoken.call_args.args == (reply,)
    assert json.loads(turn.history[-1]["content"]) == {"reply": reply}


def test_bare_acknowledgement_with_pending_lookups_speaks_the_grounded_findings(turn):
    # A "Done" reply over a pending optional lookup carries no answer of its
    # own; the findings already gathered speak instead of the stub.
    _emissions(
        turn,
        {"actions": [_search("Harbour green C timing"), _search("Harbour green C meaning")]},
        {"reply": "Done"},
    )

    answer = turn.loop.run("Search web and cross-check the Harbour green C meaning")

    assert answer == "Grounded findings."
    assert "Not completed" not in answer
    assert turn.search.call_count == 1
    assert turn.host._generate_with_context_recovery.call_count == 2


@pytest.mark.parametrize("error", [RemoteUnreachable("offline"), RuntimeError("summary failed")])
def test_summary_failure_preserves_research_and_never_repeats_mutation(turn, monkeypatch, error):
    assistant = research_tool(monkeypatch)
    light = Mock(return_value="Lamp off.")
    al.tool_registry.register_tool(light, name="turn_off")
    turn.host._summarise_search_result.side_effect = error
    turn.catch.return_value = {"actions": [
        {"intent": "turn_off", "args": []}, _search(), {"intent": "deep_think", "args": ["research"]}]}
    answer = turn.loop.run("Turn off the lamp and research the news.")
    assert "Lamp off." in answer and "I'll look into that" in answer
    light.assert_called_once()
    turn.search.assert_called_once()
    assistant.run_thinking_task.assert_called_once()


def test_cancellation_after_result_prevents_pending_research(turn, monkeypatch):
    assistant = research_tool(monkeypatch)
    def lookup():
        turn.session.stop()
        return "Forecast retrieved."
    al.tool_registry.register_tool(lookup, name="get_weather_forecast")
    turn.catch.return_value = {"actions": [
        {"intent": "get_weather_forecast", "args": []}, {"intent": "deep_think", "args": ["weather"]}]}
    assert turn.loop.run("Forecast and research.") == ""
    assistant.run_thinking_task.assert_not_called()
    assert get_handoff() is None


def test_cancellation_during_a_failed_generation_stays_silent(turn):
    turn.catch.return_value = None
    turn.host._speak_llm_error_fallback = Mock(return_value="Language model unavailable.")
    def generate(**kwargs):
        turn.session.stop()
        raise RemoteUnreachable("generation cancelled")
    turn.host._generate_with_context_recovery.side_effect = generate
    assert turn.loop.run("Research the news.") == ""
    turn.search.assert_not_called()
    turn.host._speak_llm_error_fallback.assert_not_called()


def test_invalid_tool_metadata_does_not_stop_independent_work(turn):
    al.tool_registry.register_tool(lambda: ThinkingResult("Invalid outcome.", status={},
        scope="Invalid provider status."), name="get_weather_forecast")
    pause = Mock(return_value="Music paused.")
    al.tool_registry.register_tool(pause, name="pause")
    turn.catch.return_value = {"actions": [
        {"intent": "get_weather_forecast", "args": []}, {"intent": "pause", "args": [], "depends_on": []}]}
    _emissions(turn, {"reply": "The forecast provider returned an invalid outcome."})
    answer = turn.loop.run("Get the forecast and pause music.")
    # The independent work still runs, and no canned bookkeeping note tags
    # the reply; the blocked forecast step stays visible in the plan state.
    assert "Music paused." in answer and "Not completed" not in answer
    pause.assert_called_once()


def test_real_clarification_completes_independent_work_and_defers_the_dependency(turn):
    al.tool_registry.register_tool(lambda: ThinkingResult("Which city?", status="needs_input",
        scope="Forecast city is missing."), name="get_weather_forecast")
    pause = Mock(return_value="Music paused.")
    al.tool_registry.register_tool(pause, name="pause")
    turn.catch.return_value = {"actions": [
        {"intent": "get_weather_forecast", "args": []},
        {"intent": "pause", "args": [], "depends_on": []},
        {"intent": "append_to_today", "args": ["Unknown forecast"], "depends_on": [0]}]}
    _emissions(turn, {"reply": "Which city should I use before saving the forecast?"})
    answer = turn.loop.run("Pause music, get the forecast, and save it.")
    assert "Music paused." in answer and "Which city" in answer
    # The dependent save stays deferred behind the clarification — visible in
    # the plan state, never as a canned note on the reply.
    assert "Not completed" not in answer
    turn.save.assert_not_called()
    pause.assert_called_once()


def test_no_model_still_completes_independent_steps_after_a_search(turn):
    pause = Mock(return_value="Music paused.")
    al.tool_registry.register_tool(pause, name="pause")
    turn.host._speak_no_ai_fallback = Mock(return_value="No language model.")
    answer = turn.loop._run_without_llm("Find news and pause music.", {"actions": [
        _search(), {"intent": "pause", "args": [], "depends_on": []}]})
    assert "Music paused." in answer
    assert "Not completed" not in answer
    pause.assert_called_once()
    turn.host._generate_with_context_recovery.assert_not_called()


def test_no_model_reads_notes_but_never_saves_a_dependent_placeholder(turn):
    al.tool_registry.register_tool(lambda name: "A real note body.", name="read_note")
    turn.host._speak_no_ai_fallback = Mock(return_value="No language model.")
    answer = turn.loop._run_without_llm("Read the note and save a summary.", {"actions": [
        {"intent": "read_note", "args": ["note"]},
        {"intent": "append_to_today", "args": ["Guessed summary"], "depends_on": [0]}]})
    assert "A real note body." in answer and "Not completed" not in answer
    turn.save.assert_not_called()
    turn.host._generate_with_context_recovery.assert_not_called()


def test_plan_progress_keeps_result_metadata_and_search_preserves_original_sources():
    registry = ToolRegistry()
    registry.register_tool(lambda query, fresh=False: "", name="lookup", aliases=["alias"])
    registry.register_tool(lambda query: "", name="deep_think")
    plan = TurnPlan(registry, lambda name: "read")
    step = plan.stage([{"intent": "lookup", "args": ["topic"]}])[0]
    assert action_key(step.action, registry) == action_key(
        {"intent": "alias", "args": {"query": "topic", "fresh": False}}, registry)
    original = classify_step(ThinkingResult("User question: topic", evidence={"sources": [{"evidence": "original"}]},
                                            scope="One source.", artifact={"sources": [{"evidence": "original"}]}))
    search = TurnSearch()
    summarised = search.accept("topic", "Summary", original)
    plan.record(step, summarised)
    progress = plan.progress()
    assert "task" not in progress
    assert progress["steps"][0]["status"] == "completed"
    assert progress["steps"][0]["outcome_ref"] == 1
    assert progress["outcome_refs"] == [{
        "id": 1, "tool": "lookup", "status": "evidence", "scope": "One source.",
    }]
    cached = search.cached("topic")
    assert cached.outcome == original.outcome and cached.artifact == original.artifact
    assert classify_step(ThinkingResult("No results.", status="rejected", scope="Empty search.")).should_replan


def test_explicit_step_ids_distinguish_two_pending_calls_to_same_tool():
    registry = ToolRegistry()
    registry.register_tool(lambda name: "", name="read_note")
    plan = TurnPlan(registry, lambda name: "read")
    first, second = plan.stage([{"intent": "read_note", "args": ["one"]},
                                {"intent": "read_note", "args": ["two"]}])
    revised = plan.stage([{"intent": "read_note", "args": ["corrected two"], "step_id": second.id}])[0]
    assert revised is second and first.action["args"] == ["one"]
    saved = deepcopy(plan.progress())
    plan.stage([{"intent": "read_note", "args": ["new"], "step_id": 99}])
    assert plan.steps[-1].needs_revision
    assert len(saved["steps"]) == 2


def test_specialist_routing_keeps_prefixes_and_never_moves_a_save_before_research():
    registry = ToolRegistry()
    for name in ("pause", "search_papers", "get_paper_detail", "append_to_today", "deep_think", "get_finance_quote"):
        registry.register_tool(lambda query="": "", name=name)
    def route(actions, task):
        return route_deep_think_only_tools({"actions": actions}, task,
            registry=registry, requires_deep_think=lambda name: name in {"search_papers", "get_paper_detail"})
    assert route([
        {"intent": "pause", "args": []}, {"intent": "get_finance_quote", "args": ["NVDA"]}],
        "Pause music and investigate whether I should buy NVIDIA.")["actions"] == [
            {"intent": "pause", "args": []},
            {"intent": "deep_think", "args": ["Pause music and investigate whether I should buy NVIDIA."]}]
    routed = route([
        {"intent": "search_papers", "args": ["weather"]},
        {"intent": "get_paper_detail", "args": ["guessed paper"]},
        {"intent": "append_to_today", "args": ["Guessed results"], "depends_on": [1]}], "Research and save results.")
    assert routed["actions"][0]["intent"] == "deep_think"
    assert routed["actions"][1]["intent"] == "append_to_today"
    assert routed["actions"][1]["depends_on"] == [0]
