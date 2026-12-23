"""Narrow prompt profiles never replace contextual or mixed-action routing."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core import agent_loop as al
from core.assistant import Assistant
from core.background_jobs import BackgroundJob, BackgroundJobManager
from core.foreground_context import (
    is_standalone_research_request,
    requests_research,
    research_uses_conversation,
    select_prompt_profile,
    select_turn_direction,
)
from core.satellite_context import current_conversation_id
from tests.test_agent_plan import research_tool
from tests.test_assistant_web_search import _emissions
from tests.test_assistant_web_search import turn as turn
from tools import thinking
from utils.intent_catch import catchAll
from utils.response_language import response

TEMPERATURE_REQUEST = (
    "Do a deep analysis of upstairs, downstairs and front yard temperatures over the last three days. "
    "Compare indoor and outdoor temperature stability and check how often the air conditioner ran."
)


def profile(prompt, prior=(), **kwargs):
    return select_prompt_profile(prompt, [*prior, {"role": "user", "content": prompt}], **kwargs)


@pytest.mark.parametrize("prompt", ["Hello!", "How are you?", "Good morning", "Thanks", "Tell me a joke"])
def test_standalone_social_turns_are_lean(prompt):
    assert profile(prompt) == "conversation"


@pytest.mark.parametrize("prompt", [
    "Research the latest local AI trends for running capable models at home",
    "Please investigate home AI privacy and performance",
    "Do a deep analysis of the drivers and teams in the next Formula 1 race.",
    TEMPERATURE_REQUEST,
    f"Yes, {TEMPERATURE_REQUEST}",
    "Find the cheapest return flights from Paris to Madrid from 17 January to 3 March next year.",
    "Find the best retrieved options for a return journey.",
])
def test_explicit_standalone_research_is_a_scoped_handoff(prompt):
    assert profile(prompt) == "research"


@pytest.mark.parametrize("prompt", [
    "can you find latest info on trending local models with 9B parameters? Keep sources recent",
    "Please look up current information on home AI models",
])
def test_current_discovery_request_is_a_scoped_handoff(prompt):
    assert is_standalone_research_request(prompt)
    assert profile(prompt) == "research"


@pytest.mark.parametrize("prompt", [
    "Yes", "Go ahead", "Do it", "Turn those lights off", "Look it up",
    "Research that", "Research AI again", "Research AI and save the report",
    "Research GPUs then play music", "Hello and turn on the lights",
    "Investigate our previous plan", "What's the weather in London?",
    "Can you find my keys?", "Search for recent information and save it to my notes",
])
def test_ambiguous_contextual_and_mixed_turns_keep_full_routing(prompt):
    assert profile(prompt) == "full"


@pytest.mark.parametrize("prior", [
    {"role": "assistant", "content": '{"reply":"Shall I dim the lights?"}'},
    {"role": "assistant", "content": '{"actions":[{"intent":"turn_on"}]}'},
    {"role": "tool", "content": "Reactive question: Which city?"},
    {"role": "system", "content": "Open task: confirm the route"},
])
def test_pending_work_and_clarifications_keep_context_even_for_social_turns(prior):
    assert profile("Hello", [prior]) == "full"


def test_replans_never_discard_tool_results_or_plan_state():
    assert profile("Hello", plan_active=True) == "full"


@pytest.mark.parametrize("prompt", [
    "When did I last have the garage heater on?",
    "When did I ask you about the garage heater?",
    "What did I write down about the garage heater?",
    "When did I last go for a run?",
])
def test_history_questions_keep_model_routing(turn, prompt, monkeypatch):
    monkeypatch.setattr(al, "catchAll", catchAll)
    al.tool_registry.register_tool(lambda entity: "", name="get_entity_history")
    _emissions(turn, {"reply": "Here's what I know."})
    assert turn.loop.run(prompt) == "Here's what I know."
    assert turn.stats.route == "agent"


def test_social_agent_call_omits_old_history_without_mutating_canonical_turns(turn):
    turn.history.extend([
        {"role": "user", "content": "old household request"},
        {"role": "tool", "name": "turn_on", "content": "old household outcome"},
        {"role": "assistant", "content": '{"reply":"The old task is complete."}'},
    ])
    _emissions(turn, {"reply": "Hello!"})
    assert turn.loop.run("Hello") == "Hello!"
    request = turn.host._generate_with_context_recovery.call_args.kwargs
    assert request["history"] == [{"role": "user", "content": "Hello"}]
    assert "Available tools:" not in request["system_prompt"]
    assert turn.history[0]["content"] == "old household request"
    assert turn.stats.prompt_profile == "conversation"


def test_confirmation_agent_call_keeps_previous_proposal(turn):
    proposal = {"role": "assistant", "content": '{"reply":"Shall I save the findings?"}'}
    turn.history.append(proposal)
    _emissions(turn, {"reply": "Please specify which note."})
    turn.loop.run("Yes")
    request = turn.host._generate_with_context_recovery.call_args.kwargs
    assert proposal in request["history"]
    assert "Available tools:" in request["system_prompt"]
    assert turn.stats.prompt_profile == "full"


def test_reply_guard_replan_restores_full_schema_and_current_outcomes(turn):
    _emissions(turn, {"reply": "I've saved the note."}, {"reply": "Hello!"})
    assert turn.loop.run("Hello") == "Hello!"
    first, second = turn.host._generate_with_context_recovery.call_args_list
    assert "Available tools:" not in first.kwargs["system_prompt"]
    assert "Available tools:" in second.kwargs["system_prompt"]
    assert any(item.get("name") == "reply_guard" for item in second.kwargs["history"])


def test_mid_plan_generation_uses_continuation_and_final_uses_compose(turn):
    """Phase 5: the profile follows plan state, not just the user prompt."""
    lookup = Mock(return_value="Note results from the alternative source.")
    al.tool_registry.register_tool(lambda name: lookup(name), name="read_note")
    turn.catch.return_value = {"actions": [
        {"intent": "external_information", "args": ["latest news"]},
        {"intent": "external_information", "args": ["more detail"]},
    ]}
    _emissions(turn, {"actions": [{"intent": "read_note", "args": ["news"], "step_id": 2}]},
               {"reply": "The web and saved note agree on the news."})
    assert turn.loop.run("Look up the news and its details.") == "The web and saved note agree on the news."
    first, second = turn.host._generate_with_context_recovery.call_args_list
    # Pending work remains: continuation keeps plan rules and signatures but
    # drops capability guidance and examples.
    assert "plan_progress" in first.kwargs["system_prompt"]
    assert "Available tools:" in first.kwargs["system_prompt"]
    assert "Examples:" not in first.kwargs["system_prompt"]
    # Every step complete: compose answers from observations, no plan machinery.
    assert "answer from the actual tool observations" in second.kwargs["system_prompt"]
    assert "plan_progress" not in second.kwargs["system_prompt"]
    assert turn.stats.prompt_profile == "compose"


def test_current_request_and_inflight_tool_results_are_not_character_clipped():
    from utils.prompts import assemble_foreground_history

    request = "Research AI. " + "constraint " * 100
    observation = "verified outcome " * 100
    history = [
        {"role": "user", "content": "old " * 1000},
        {"role": "assistant", "content": "old reply " * 1000},
        {"role": "user", "content": request},
        {"role": "tool", "content": observation},
    ]
    compact = assemble_foreground_history(history)
    assert compact[-2]["content"] == request
    assert compact[-1]["content"] == observation
    assert len(compact[0]["content"]) < len(history[0]["content"])


def test_scoped_research_agent_still_dispatches_original_request_to_worker(turn, monkeypatch):
    assistant = research_tool(monkeypatch)
    question = "Research the latest local AI trends for running capable models at home"
    _emissions(turn, {"actions": [{"intent": "deep_think", "args": [question]}]})
    assert "I'll look into that" in turn.loop.run(question)
    assert assistant.run_thinking_task.call_args.args == (question,)
    assistant.run_thinking_task.assert_called_once()
    request = turn.host._generate_with_context_recovery.call_args.kwargs
    assert "ha_set_climate" not in request["system_prompt"]
    assert "emit a deep_think action now" in request["system_prompt"]
    assert turn.stats.prompt_profile == "research"
    assert al.tool_registry.get_tool("deep_think") is not None


def test_deep_analysis_handoff_skips_foreground_lookups(turn, monkeypatch):
    assistant = research_tool(monkeypatch)
    question = TEMPERATURE_REQUEST
    _emissions(turn, {"actions": [
        {"intent": "find_calendar_event", "args": ["Formula 1"]},
        {"intent": "external_information", "args": ["Formula 1 schedule"]},
        {"intent": "deep_think", "args": ["invented race"]},
    ]})
    assert "I'll look into that" in turn.loop.run(question)
    assistant.run_thinking_task.assert_called_once()
    assert assistant.run_thinking_task.call_args.args == (question,)
    assert turn.stats.tool_dispatches == 1
    plans = [call.args[1] for call in turn.host._emit_agent_event.call_args_list if call.args[0] == "plan"]
    assert plans == [{"actions": [{"intent": "deep_think", "args": [question]}]}]


@pytest.mark.parametrize("prompt", [
    "deep research", "do the report based on what i said", "yes, do research as above",
    "investigate as above", "yes", "yes, what i said above",
])
def test_research_follow_up_queues_the_original_topic(turn, monkeypatch, prompt):
    assistant = research_tool(monkeypatch)
    turn.history.extend([
        {"role": "user", "content": TEMPERATURE_REQUEST},
        {"role": "user", "content": "do the report based on what i said"},
        {"role": "assistant", "content": response("research_request_clarification")},
    ])
    assert "I'll look into that" in turn.loop.run(prompt)
    assistant.run_thinking_task.assert_called_once()
    assert assistant.run_thinking_task.call_args.args == (TEMPERATURE_REQUEST,)
    turn.host._generate_with_context_recovery.assert_not_called()


def test_bare_yes_to_a_different_proposal_does_not_authorize_research(turn, monkeypatch):
    assistant = research_tool(monkeypatch)
    turn.history.extend([
        {"role": "user", "content": TEMPERATURE_REQUEST},
        {"role": "assistant", "content": '{"reply":"Shall I turn on the lights?"}'},
    ])
    _emissions(turn, {"actions": [{"intent": "deep_think", "args": [TEMPERATURE_REQUEST]}]})
    assert turn.loop.run("yes") == response("research_request_clarification")
    assistant.run_thinking_task.assert_not_called()


RESEARCH_PROMISE = (
    "Happy to dig into that. This is a substantial research task, so I'll queue "
    "a bounded background investigation and report back when it's ready."
)


@pytest.mark.parametrize("emission", [
    {"reply": RESEARCH_PROMISE},
    RESEARCH_PROMISE,
    {"actions": [{"intent": "reply", "args": [RESEARCH_PROMISE]}]},
    {"reply": "I've queued the investigation."},
])
def test_research_reply_without_dispatch_is_replaced_with_real_handoff(turn, monkeypatch, emission):
    assistant = research_tool(monkeypatch)
    question = "Research the latest local AI trends for running capable models at home"
    _emissions(turn, emission)

    answer = turn.loop.run(question)

    assistant.run_thinking_task.assert_called_once()
    queued = assistant.run_thinking_task.call_args
    assert queued.args == (question,)
    assert queued.kwargs["origin_satellite_id"] is None
    assert queued.kwargs["origin_source"] == "conversation"
    assert queued.kwargs["handoff"]["research_brief"]["objective"] == question
    assert answer == "I'll look into that and let you know when I'm done."
    assert turn.stats.tool_dispatches == 1
    turn.host._generate_with_context_recovery.assert_called_once()
    plan_events = [call.args[1] for call in turn.host._emit_agent_event.call_args_list if call.args[0] == "plan"]
    assert plan_events == [{"actions": [{"intent": "deep_think", "args": [question]}]}]
    assert not any(RESEARCH_PROMISE in entry["content"] for entry in turn.history)
    assert turn.history[-1] == {"role": "tool", "name": "deep_think", "content": answer}
    turn.host._record_spoken.assert_called_once_with(answer)


def test_research_guard_reports_queue_failure_instead_of_model_promise(turn, monkeypatch):
    assistant = research_tool(monkeypatch)
    assistant.run_thinking_task.side_effect = RuntimeError("The research queue is full.")
    _emissions(turn, {"reply": RESEARCH_PROMISE})

    answer = turn.loop.run("Research capable home AI models")

    assert "The research queue is full." in answer
    assert "I'll queue" not in answer and "I'll look into" not in answer
    assistant.run_thinking_task.assert_called_once()


@pytest.mark.parametrize("promise_only", [True, False])
def test_comparison_research_confirms_submission_and_drops_invented_independent_actions(turn, monkeypatch, promise_only):
    from unittest.mock import Mock

    assistant = research_tool(monkeypatch)
    countdown = Mock(return_value="Timer set.")
    al.tool_registry.register_tool(countdown, name="start_countdown")
    question = "Find cheapest return flights from City A to City B on fixed dates."
    _emissions(turn, {"reply": "I'll look into that."} if promise_only else {"actions": [
        {"intent": "deep_think", "args": ["Invent a date window and unrelated sports connections."]},
        {"intent": "start_countdown", "args": ["in 10 minutes"], "depends_on": []},
    ]})
    assert "I'll look into that" in turn.loop.run(question)
    assistant.run_thinking_task.assert_called_once()
    assert assistant.run_thinking_task.call_args.args == (question,)
    assert assistant.run_thinking_task.call_args.kwargs["handoff"]["research_brief"]["objective"] == question
    assert turn.stats.tool_dispatches == 1
    countdown.assert_not_called()


def test_research_guard_also_applies_when_prior_question_requires_full_profile(turn, monkeypatch):
    assistant = research_tool(monkeypatch)
    turn.history.append({"role": "assistant", "content": '{"reply":"How can I help?"}'})
    question = "Research the latest local AI trends for running capable models at home"
    _emissions(turn, {"reply": RESEARCH_PROMISE})

    assert turn.loop.run(question) == "I'll look into that and let you know when I'm done."
    assert turn.stats.prompt_profile == "full"
    assistant.run_thinking_task.assert_called_once()
    assert assistant.run_thinking_task.call_args.args == (question,)


@pytest.mark.parametrize("registered", [False, True])
def test_research_guard_cannot_claim_queued_work_when_tool_unavailable(turn, monkeypatch, registered):
    assistant = research_tool(monkeypatch) if registered else None
    if registered:
        al.tool_registry._availability["deep_think"] = lambda: False
    _emissions(turn, {"reply": RESEARCH_PROMISE})

    answer = turn.loop.run("Research capable home AI models")

    assert "unavailable" in answer.lower()
    assert "haven't queued" in answer
    assert turn.stats.tool_dispatches == 0
    if assistant:
        assistant.run_thinking_task.assert_not_called()


@pytest.mark.parametrize("question", ["Research that", "Research AI and save the report", "Hello"])
def test_research_guard_does_not_force_contextual_mixed_or_social_requests(turn, monkeypatch, question):
    assistant = research_tool(monkeypatch)
    _emissions(turn, {"reply": "Which topic would you like?"})
    assert turn.loop.run(question) == "Which topic would you like?"
    assistant.run_thinking_task.assert_not_called()


def test_cancelled_research_generation_never_queues_work(turn, monkeypatch):
    assistant = research_tool(monkeypatch)

    def generate(**_kwargs):
        turn.session.stop()
        return json.dumps({"reply": RESEARCH_PROMISE})

    turn.host._generate_with_context_recovery.side_effect = generate
    assert turn.loop.run("Research capable home AI models") == ""
    assistant.run_thinking_task.assert_not_called()


@pytest.mark.parametrize(("question", "preference", "report_request", "objective", "title"), [
    (
        "Could solar or a heat pump cut our heating costs?",
        "Keep the upfront budget under $8,000.",
        "Take our above conversation and create a deep report. Cover what happened to rebates and compare payback periods.",
        "Compare solar and heat pumps for heating, including payback periods and an $8,000 budget.",
        "Solar vs heat pumps: costs and payback",
    ),
    (
        "How would rail and coach compare between Lisbon and Madrid?",
        "We need space for two bicycles.",
        "Turn what we discussed into an in-depth report and include border rules.",
        "Compare rail and coach between Lisbon and Madrid for two bicycles, including border rules.",
        "Rail and coach options with bicycles",
    ),
    (
        "Should we move backups from disks to cloud storage?",
        "We need to recover within two hours.",
        "Yes, investigate the above topic.",
        "Compare disk and cloud backups with a two-hour recovery requirement.",
        "Disk vs cloud backup recovery",
    ),
])
def test_contextual_report_queues_a_titled_brief_from_the_originating_chat(
    turn, monkeypatch, question, preference, report_request, objective, title,
):
    research_tool(monkeypatch)
    assistant = Assistant.__new__(Assistant)
    assistant.thinking_jobs = BackgroundJobManager(lambda *_: ("", ""), admission_check=lambda: False)
    monkeypatch.setattr(thinking, "get_current_assistant", lambda: assistant)
    turn.host.answer_completed_thinking_report = Mock(return_value="An older report.")
    turn.host.research_task_follow_up = Mock(side_effect=assistant.research_task_follow_up)
    turn.history.append({"role": "user", "content": "Unrelated in-memory chat"})
    events = []

    def transcript(chat_id):
        assert chat_id == "report-chat"
        return events

    turn.host._chat_events_provider = transcript

    def submit(text, *emissions):
        events.append({"role": "user", "content": text, "ts": len(events) + 1.0})
        turn.loop.user_event_ts = events[-1]["ts"]
        _emissions(turn, *emissions)
        reply = turn.loop.run(text)
        events.append({"role": "assistant", "content": reply, "ts": len(events) + 1.0})
        return reply

    token = current_conversation_id.set("report-chat")
    try:
        assert submit(question, {"actions": [{"intent": "deep_think", "args": [question]}]}) == response(
            "research_request_clarification",
        )
        submit(
            "No, just do a quick web search and tell me your opinion.",
            {"actions": [{"intent": "external_information", "args": [question]}]},
            {"reply": "A short answer based on the quick search."},
        )
        turn.search.assert_called_once_with(question)
        assert not assistant.thinking_jobs.jobs_for_thread(conversation_id="report-chat")
        submit(preference, {"reply": "I'll take that into account."})
        answer = submit(report_request, {"actions": [{"intent": "deep_think", "args": [objective, title]}]})
        assert "I'll look into that" in answer
        turn.host.answer_completed_thinking_report.assert_not_called()
        assert all(call.args[1] != report_request for call in turn.host.research_task_follow_up.call_args_list)
        (job,) = assistant.thinking_jobs.jobs_for_thread(conversation_id="report-chat")
        restored = BackgroundJob.from_checkpoint(job.checkpoint())
        brief = restored.snapshot.task_record["research_brief"]
        assert restored.view()["title"] == title
        assert restored.snapshot.task == brief["objective"] == objective
        assert brief["request"] == report_request
        assert {"role": "user", "content": preference} in brief["conversation"]
        assert {"role": "user", "content": question} in brief["conversation"]
        assert "Unrelated in-memory chat" not in str(brief)
        call = turn.host._generate_with_context_recovery.call_args.kwargs
        assert any(msg["content"] == preference for msg in call["history"])
        assert "Resolve the topic" in call["system_prompt"]
        assistant.thinking_jobs.cancel(job.id)
    finally:
        current_conversation_id.reset(token)


def test_unresolved_research_reference_does_not_start_a_job(turn, monkeypatch):
    assistant = research_tool(monkeypatch)
    _emissions(turn, {"actions": [{"intent": "deep_think", "args": ["Investigate the above topic", "The above topic"]}]})
    assert turn.loop.run("Yes, investigate the above topic.") == response("thinking_topic_required")
    assistant.run_thinking_task.assert_not_called()


@pytest.mark.parametrize("prompt", [
    "Research warehouse temperatures above 30 degrees.",
    "Investigate price increases above 5 percent.",
])
def test_named_report_topics_with_thresholds_do_not_require_conversation(prompt):
    assert requests_research(prompt)
    assert not research_uses_conversation(prompt)


def test_contextual_report_recovers_from_an_acknowledgement_without_a_dispatch(turn, monkeypatch):
    assistant = research_tool(monkeypatch)
    turn.history.append({"role": "user", "content": "How do heat pumps compare with gas heating?"})
    _emissions(
        turn,
        {"reply": "I'll put the report together."},
        {"actions": [{"intent": "deep_think", "args": ["Compare heat pumps and gas heating.", "Heating options"]}]},
    )
    assert "I'll look into that" in turn.loop.run("Create a detailed report on what we've discussed.")
    assistant.run_thinking_task.assert_called_once()
    assert assistant.run_thinking_task.call_args.args == ("Compare heat pumps and gas heating.",)


def _direction_history(prior_content, prompt):
    """History as AgentLoop appends it: the current user message last."""
    return [{"role": "assistant", "content": prior_content}, {"role": "user", "content": prompt}]


class TestTurnDirection:
    """The single per-turn decision: profile plus focused narrowing."""

    def test_confident_single_domain_turn_narrows(self):
        history = _direction_history("The light is on.", "Turn on the kitchen light")
        direction = select_turn_direction("Turn on the kitchen light", history)
        assert direction.profile == "full"
        assert direction.sections == frozenset({"home_control"})
        assert direction.reason == "narrowed"
        # The narrowing removed owned signatures the turn can't dispatch.
        assert direction.hidden > 0

    def test_same_group_mixed_sections_narrow_together(self):
        prompt = "Dim the lights and check the kitchen temperature"
        direction = select_turn_direction(prompt, _direction_history("Done.", prompt))
        assert direction.sections == frozenset({"home_control", "home_readings"})
        assert direction.reason == "narrowed"

    def test_cross_group_mixed_turn_stays_full(self):
        prompt = "Play music and turn on the lights"
        direction = select_turn_direction(prompt, _direction_history("Done.", prompt))
        assert direction.sections is None
        assert direction.hidden == 0
        assert direction.reason == "no-signal"

    def test_unsignalled_turn_stays_full(self):
        prompt = "What's the best way to fix a leaky faucet?"
        direction = select_turn_direction(prompt, _direction_history("Interesting question.", prompt))
        assert direction.profile == "full"
        assert direction.sections is None
        assert direction.reason == "no-signal"

    @pytest.mark.parametrize("prior", [
        {"role": "assistant", "content": "Shall I dim the lights?"},
        {"role": "assistant", "content": '{"actions":[{"intent":"turn_on"}]}'},
        {"role": "tool", "content": "The light is on."},
        {"role": "system", "content": "Open task: confirm the route"},
    ])
    def test_unresolved_flow_keeps_full_catalogue_even_when_phrased_single_domain(self, prior):
        # The profile guard already refuses to narrow these; the catalogue
        # narrowing shares that guard instead of drifting from it. A follow-up
        # may still need tools the current phrasing never mentions.
        prompt = "Turn on the kitchen light"
        history = [prior, {"role": "user", "content": prompt}]
        direction = select_turn_direction(prompt, history)
        assert direction.profile == "full"
        assert direction.sections is None
        assert direction.hidden == 0
        assert direction.reason == "unresolved-context"

    def test_replan_iteration_never_narrows(self):
        history = _direction_history("The light is on.", "Turn on the kitchen light")
        direction = select_turn_direction("Turn on the kitchen light", history, iteration=1)
        assert direction.profile == "full"
        assert direction.sections is None
        assert direction.reason == "replan"

    @pytest.mark.parametrize(("steps", "expected"), [
        ([SimpleNamespace(status="pending")], "continuation"),
        ([SimpleNamespace(status="completed")], "compose"),
        ([SimpleNamespace(status="pending"), SimpleNamespace(status="completed")], "continuation"),
    ])
    def test_plan_state_selects_its_contracted_profile_without_narrowing(self, steps, expected):
        prompt = "Turn on the kitchen light"
        direction = select_turn_direction(prompt, _direction_history("Working on it.", prompt), plan_steps=steps)
        assert direction.profile == expected
        assert direction.sections is None
        assert direction.reason == expected

    def test_reply_only_retry_and_social_turns_keep_their_profiles(self):
        history = _direction_history("Done.", "Turn on the kitchen light")
        retry = select_turn_direction("Turn on the kitchen light", history, reply_only_retry=True)
        assert (retry.profile, retry.sections, retry.reason) == ("conversation", None, "conversation")
        social = select_turn_direction("Hello", _direction_history("Done.", "Hello"))
        assert (social.profile, social.sections, social.reason) == ("conversation", None, "conversation")

    def test_research_handoff_keeps_its_profile(self):
        prompt = "Research the latest local AI trends for running capable models at home"
        direction = select_turn_direction(prompt, _direction_history("Happy to.", prompt))
        assert (direction.profile, direction.sections, direction.reason) == ("research", None, "research")
