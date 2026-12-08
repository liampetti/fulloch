"""Thinking submission, foreground routing and Assistant callback integration."""

import importlib
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from core import assistant as assistant_module
from core.assistant import Assistant
from core.background_jobs import BackgroundJob, JobSnapshot, JobStatus
from core.satellite_context import current_conversation_id
from tools import thinking


def test_queues_conversational_job(monkeypatch):
    assistant = SimpleNamespace(
        run_thinking_task=MagicMock(return_value={"id": "job-1", "status": "QUEUED"}),
        active_thinking_task=lambda: {"id": "job-1", "status": "QUEUED"},
    )
    monkeypatch.setattr(thinking, "get_current_assistant", lambda: assistant)
    result = thinking.deep_think("research new models")
    assert "look into" in result
    assert assistant.run_thinking_task.call_args.args == ("research new models",)
    assert assistant.run_thinking_task.call_args.kwargs["origin_source"] == "conversation"


def test_started_job_is_not_mistaken_for_an_earlier_job(monkeypatch):
    assistant = SimpleNamespace(
        run_thinking_task=lambda *args, **kwargs: {"id": "job-1", "status": "QUEUED"},
        active_thinking_task=lambda: {"id": "job-1", "status": "RUNNING"},
    )
    monkeypatch.setattr(thinking, "get_current_assistant", lambda: assistant)
    assert thinking.deep_think("Investigate") == "I'll look into that and let you know when I'm done."


def test_is_exposed_without_a_thinking_config_block():
    from tools.tool_registry import tool_registry

    assert tool_registry.is_available("deep_think") is True


def test_oversized_slot_count_clamps_to_two():
    with patch("core.assistant.AudioCapture"):
        assistant = Assistant(wakeword="hey atticus", thinking={"server_slots": 3})
    assert assistant.thinking_enabled is True
    assert assistant.thinking_server_slots == 2


def test_integration_queues_the_report_question():
    assistant = Assistant.__new__(Assistant)
    assistant._history = [{"role": "user", "content": "Compare heating options"}]
    assistant.thinking_jobs = MagicMock()
    assistant.thinking_jobs.submit.return_value = "job-1"
    assistant.thinking_jobs.status.return_value = {"id": "job-1", "status": "QUEUED"}
    assert assistant.run_thinking_task("Investigate") == {"id": "job-1", "status": "QUEUED"}
    assistant.thinking_jobs.submit.assert_called_once_with(
        "Investigate",
        origin_satellite_id=None,
        origin_source="integration",
        origin_turn_id=None,
    )


def test_approval_queues_research_with_conversation_scope():
    from core.background_jobs import BackgroundJobManager

    assistant = Assistant.__new__(Assistant)
    assistant._history = []
    assistant._satellite_histories = {"thread": [
        {"role": "user", "content": "How are my shares doing?"},
        {"role": "user", "content": "Should I buy, sell or hold?"},
        {"role": "user", "content": "yes"},
    ]}
    assistant.thinking_jobs = BackgroundJobManager(lambda *_: ("", ""), admission_check=lambda: False)
    result = assistant.run_thinking_task(
        "yes", origin_satellite_id="thread", origin_source="conversation",
        handoff={"research_task": "Research the portfolio's outlook"},
    )
    job = assistant.thinking_jobs._jobs[result["id"]]
    assert "Research the portfolio's outlook" in job.snapshot.task
    assert "How are my shares doing?" in job.snapshot.task
    assert "Should I buy, sell or hold?" in job.snapshot.task
    assert result["title"] != "yes"
    assistant.thinking_jobs.cancel(result["id"])


def test_a_previous_report_does_not_make_an_undefined_topic_searchable():
    from core.background_jobs import BackgroundJobManager

    assistant = Assistant.__new__(Assistant)
    assistant._history = []
    assistant.thinking_jobs = BackgroundJobManager(lambda *_: ("", ""), admission_check=lambda: False)
    result = assistant.run_thinking_task("Research solar rebates", "thread", origin_source="conversation")

    with pytest.raises(RuntimeError, match="need the research topic"):
        assistant.run_thinking_task("Investigate the above topic", "thread", origin_source="conversation")
    assert [job.id for job in assistant.thinking_jobs.jobs_for_thread("thread")] == [result["id"]]
    assistant.thinking_jobs.cancel(result["id"])


def test_conversation_retry_keeps_task_identity_and_links_failed_predecessor():
    from core.background_jobs import BackgroundJobManager, JobStatus

    assistant = Assistant.__new__(Assistant)
    assistant._history = []
    assistant._satellite_histories = {
        "thread-a": [{"role": "user", "content": "Thread A only"}],
        "thread-b": [{"role": "user", "content": "Thread B secret context"}],
    }
    assistant.thinking_jobs = BackgroundJobManager(lambda *_: ("", ""), admission_check=lambda: False)

    initial = assistant.run_thinking_task(
        "Research latest local models with 9B parameters; keep sources recent",
        origin_satellite_id="thread-a", origin_source="conversation",
    )
    first_job = assistant.thinking_jobs._jobs[initial["id"]]
    first_job.status = JobStatus.FAILED

    retry = assistant.run_thinking_task(
        "just do it", origin_satellite_id="thread-a", origin_source="conversation",
    )
    retry_job = assistant.thinking_jobs._jobs[retry["id"]]

    assert retry["id"] != initial["id"]
    assert retry_job.snapshot.task == first_job.snapshot.task
    assert retry_job.snapshot.task_record["task_id"] == first_job.snapshot.task_record["task_id"]
    assert retry_job.snapshot.task_record["parent_job_id"] == initial["id"]
    assert retry_job.snapshot.task_record["attempt"] == 2
    assert "9B parameters" in retry_job.snapshot.task
    assert "sources recent" in retry_job.snapshot.task
    assistant.thinking_jobs.cancel(retry["id"])


def test_repeated_analysis_request_starts_a_fresh_report():
    from core.background_jobs import BackgroundJobManager

    assistant = Assistant.__new__(Assistant)
    assistant._history = []
    assistant._satellite_histories = {"thread-example": [{"role": "user", "content": "Example thread"}]}
    assistant.thinking_jobs = BackgroundJobManager(lambda *_: ("", ""), admission_check=lambda: False)

    initial = assistant.run_thinking_task(
        "give me a deep analysis on the next Solar League race coming up",
        origin_satellite_id="thread-example", origin_source="conversation",
    )
    first_job = assistant.thinking_jobs._jobs[initial["id"]]
    first_job.status = JobStatus.READY

    repeated = assistant.run_thinking_task(
        "deep analysis of the next Solar League race coming up",
        origin_satellite_id="thread-example", origin_source="conversation",
    )
    repeated_job = assistant.thinking_jobs._jobs[repeated["id"]]

    assert repeated["id"] != initial["id"]
    record = repeated_job.snapshot.task_record
    assert repeated_job.snapshot.task == "deep analysis of the next Solar League race coming up"
    assert record["task_id"] != first_job.snapshot.task_record["task_id"]
    assert record["attempt"] == 1
    assert record["parent_job_id"] == initial["id"]
    # The fresh flag is set on the resolved record (assistant gate), even though
    # submit's snapshot task_record is a fixed projection that omits it.
    from core.research_task import resolve_research_task
    _, resolved = resolve_research_task(
        "deep analysis of the next Solar League race coming up", first_job,
    )
    assert resolved.get("fresh") is True
    assistant.thinking_jobs.cancel(repeated["id"])


def test_new_research_topic_is_not_inherited_from_similar_request_wording():
    from core.background_jobs import BackgroundJobManager

    assistant = Assistant.__new__(Assistant)
    assistant._history = []
    assistant.thinking_jobs = BackgroundJobManager(lambda *_: ("", ""), admission_check=lambda: False)
    thread = {"origin_satellite_id": "thread-example", "origin_source": "conversation"}
    old_request = "Give me a deep analysis on the next Formula 1 race coming up"
    old_id = assistant.thinking_jobs.submit(
        old_request, task_record={"constraints": ["Use official race schedules"]}, **thread,
    )
    request = (
        "Give me a deep analysis on the latest iPhone release, including current pricing, "
        "availability, and how it compares to the previous generation."
    )
    new_job = assistant.run_thinking_task(request, **thread)
    snapshot = assistant.thinking_jobs._jobs[new_job["id"]].snapshot

    assert new_job["id"] != old_id
    assert snapshot.task == snapshot.task_record["objective"] == request
    assert snapshot.task_record["parent_job_id"] is None
    assert not snapshot.task_record["constraints"]
    assistant.thinking_jobs.cancel(old_id)
    assistant.thinking_jobs.cancel(new_job["id"])


def test_conversation_retry_reuses_same_thread_active_job():
    from core.background_jobs import BackgroundJobManager

    assistant = Assistant.__new__(Assistant)
    assistant._history = []
    assistant.thinking_jobs = BackgroundJobManager(lambda *_: ("", ""), admission_check=lambda: False)
    initial = assistant.run_thinking_task(
        "Research current local models", origin_satellite_id="thread-a", origin_source="conversation",
    )

    repeated = assistant.run_thinking_task(
        "just do it", origin_satellite_id="thread-a", origin_source="conversation",
    )

    assert repeated["id"] == initial["id"]
    assert len(assistant.thinking_jobs._jobs) == 1
    assistant.thinking_jobs.cancel(initial["id"])


def test_topicless_followup_without_thread_task_is_rejected():
    from core.background_jobs import BackgroundJobManager

    assistant = Assistant.__new__(Assistant)
    assistant._history = []
    assistant.thinking_jobs = BackgroundJobManager(lambda *_: ("", ""), admission_check=lambda: False)

    with pytest.raises(RuntimeError, match="research topic"):
        assistant.run_thinking_task(
            "just do it", origin_satellite_id="thread-empty", origin_source="conversation",
        )
    assert not assistant.thinking_jobs._jobs


def test_complaint_and_why_not_are_answered_from_thread_job_without_new_submission():
    from core.background_jobs import BackgroundJobManager, JobStatus

    assistant = Assistant.__new__(Assistant)
    assistant.thinking_jobs = BackgroundJobManager(lambda *_: ("", ""), admission_check=lambda: False)
    job_id = assistant.thinking_jobs.submit(
        "Research recent 9B local models", origin_source="conversation",
        origin_satellite_id="thread-status",
    )
    job = assistant.thinking_jobs._jobs[job_id]
    job.status = JobStatus.FAILED
    job.stage = "primary-source verification"
    job.error = "Lookup provider returned no eligible sources."
    job.snapshot.task_record.update({
        "failure_stage": "primary-source verification",
        "failure_reason": job.error,
        "partial_artifact_link": "/reports/partial-job",
    })

    complaint = assistant.research_task_follow_up("thread-status", "you didn't do anything")
    explanation = assistant.research_task_follow_up("thread-status", "why not?")

    assert "last attempt" in complaint
    assert "failed" in complaint
    assert "Lookup provider returned no eligible sources" in explanation
    assert "primary-source verification" in explanation
    assert "/reports/partial-job" in explanation
    assert len(assistant.thinking_jobs._jobs) == 1
    assistant.thinking_jobs.cancel(job_id)


def test_status_question_without_prior_thread_job_requests_a_topic():
    from core.background_jobs import BackgroundJobManager

    assistant = Assistant.__new__(Assistant)
    assistant.thinking_jobs = BackgroundJobManager(lambda *_: ("", ""), admission_check=lambda: False)

    reply = assistant.research_task_follow_up("empty-thread", "you didn't do anything")

    assert "What topic should I investigate?" in reply
    assert not assistant.thinking_jobs._jobs


def test_what_happened_uses_the_recent_job_in_its_own_chat():
    from core.background_jobs import BackgroundJobManager

    assistant = Assistant.__new__(Assistant)
    assistant.thinking_jobs = BackgroundJobManager(lambda *_: ("", ""), admission_check=lambda: False)
    job_id = assistant.thinking_jobs.submit(
        "Research recent local models", origin_source="conversation", origin_conversation_id="models",
    )
    job = assistant.thinking_jobs._jobs[job_id]
    job.status = JobStatus.FAILED
    job.stage = "Analysing evidence"
    job.error = "Review: the model request timed out."

    token = current_conversation_id.set("models")
    try:
        explanation = assistant.research_task_follow_up("dashboard-text", "what happened?")
        assert "timed out" in explanation
        assert "Analysing evidence" in explanation

        job.updated_at -= assistant_module.RECENT_RESEARCH_SECONDS + 1
        assert assistant.research_task_follow_up("dashboard-text", "what happened?") is None

        job.updated_at = job.created_at
        current_conversation_id.set("unrelated")
        assert assistant.research_task_follow_up("dashboard-text", "what happened?") is None
    finally:
        current_conversation_id.reset(token)


def test_refinement_records_source_turn_on_versioned_amendment():
    from types import SimpleNamespace

    from core.background_jobs import BackgroundJobManager, JobStatus

    assistant = Assistant.__new__(Assistant)
    assistant._history = []
    assistant._turn_local = SimpleNamespace(turn_id="turn-refinement")
    assistant.thinking_jobs = BackgroundJobManager(lambda *_: ("", ""), admission_check=lambda: False)
    original = assistant.thinking_jobs.submit(
        "Research the latest local AI trends for running capable models at home",
        origin_source="conversation", origin_satellite_id="thread-refinement",
        task_record={
            "task_id": "task-refinement", "objective": "Research the latest local AI trends for running capable models at home",
            "constraints": [], "amendments": [],
        },
    )
    assistant.thinking_jobs._jobs[original].status = JobStatus.FAILED

    refined = assistant.run_thinking_task(
        "can you find latest info on trending local models with 9B parameters? Keep sources recent",
        origin_satellite_id="thread-refinement", origin_source="conversation",
    )
    record = assistant.thinking_jobs._jobs[refined["id"]].snapshot.task_record

    # Related wording keeps lineage and the source turn but runs the current request.
    assert record["revision"] == 1
    assert "turn-refinement" in record["source_turn_ids"]
    assert record["amendments"][0]["source_turn_id"] == "turn-refinement"
    assert "9B parameters" in record["constraints"][-1]
    assert assistant.thinking_jobs._jobs[refined["id"]].snapshot.task == (
        "can you find latest info on trending local models with 9B parameters? Keep sources recent"
    )
    assistant.thinking_jobs.cancel(refined["id"])


def test_deep_think_action_stops_bundled_foreground_actions(monkeypatch):
    from core import agent_loop as al

    prompt = "Investigate heating costs for my three-bedroom home in Sydney"
    monkeypatch.setattr(
        al,
        "catchAll",
        lambda text: {
            "actions": [
                {"intent": "deep_think", "args": ["Heating costs"]},
                {"intent": "append_to_today", "args": ["An unresearched guess"]},
            ]
        },
    )
    monkeypatch.setattr(al.intents, "is_registered_tool", lambda name: True)
    dispatch = MagicMock(return_value="I'll investigate that.")
    monkeypatch.setattr(al.intents, "handle_action", dispatch)
    history = []
    host = SimpleNamespace(
        llm_enabled=True,
        _history_for=lambda sat: history,
        _compact_completed_turns=MagicMock(),
        _trim_history=MagicMock(),
        _emit_agent_event=MagicMock(),
        _record_spoken=MagicMock(),
        _generate_with_context_recovery=MagicMock(),
    )
    expected = "I'll investigate that. Not completed: append to today."
    assert al.AgentLoop(host, source="text").run(prompt) == expected
    dispatch.assert_called_once_with({"intent": "deep_think", "args": [prompt]})
    host._generate_with_context_recovery.assert_not_called()
    host._record_spoken.assert_called_once_with(expected)


@pytest.mark.parametrize(
    "intent,args,prompt",
    [
        ("plan_travel", ["Tokyo, Dubai, and Hawaii in one day"], "Can this itinerary work?"),
        ("search_papers", ["battery chemistry"], "Find papers on battery chemistry"),
        ("get_finance_quote", ["TSLA:NASDAQ"], "Should I buy TSLA?"),
    ],
)
def test_foreground_deep_think_tools_and_finance_advice_are_routed_to_worker(
    monkeypatch, intent, args, prompt
):
    monkeypatch.setitem(sys.modules, "arxiv", SimpleNamespace())
    importlib.import_module("tools.research")
    importlib.import_module("tools.travel")
    from core.agent_emission import route_deep_think_only_tools
    from tools.capabilities import native_requires_deep_think
    from tools.tool_registry import tool_registry

    monkeypatch.setattr(
        tool_registry, "is_available", lambda name: name == "deep_think"
    )
    assert route_deep_think_only_tools(
        {"actions": [{"intent": intent, "args": args}]}, prompt,
        registry=tool_registry, requires_deep_think=native_requires_deep_think,
    ) == {"actions": [{"intent": "deep_think", "args": [prompt]}]}


@pytest.mark.parametrize("prompt", ["Yes, give me a short summary.", "yes", "go ahead"])
def test_explicit_summary_request_consumes_the_completed_report(prompt):
    from core.agent_loop import AgentLoop

    host = SimpleNamespace(
        consume_completed_thinking_report=MagicMock(return_value="Grounded report conclusion."),
        _history_for=lambda _: [],
    )
    loop = AgentLoop.__new__(AgentLoop)
    loop.satellite_id = "satellite"
    assert loop._run(host, None, "voice", None, None, None, prompt) == "Grounded report conclusion."
    host.consume_completed_thinking_report.assert_called_once_with("satellite")


@pytest.mark.parametrize(
    "question,answer",
    [
        (
            "What did the report say about installation costs?",
            "The report lists installation costs of $4,000.",
        ),
        (
            "Does it say that the route is feasible?",
            "The report found no feasible option among the retrieved itineraries.",
        ),
    ],
)
def test_report_follow_up_uses_grounded_reader(question, answer):
    from core.agent_loop import AgentLoop

    host = SimpleNamespace(answer_completed_thinking_report=MagicMock(return_value=answer))
    loop = AgentLoop.__new__(AgentLoop)
    loop.satellite_id = "satellite"
    assert loop._run(host, None, "voice", None, None, None, question) == answer
    host.answer_completed_thinking_report.assert_called_once_with("satellite", question, None, None)


def test_report_routing_preserves_command_priority_and_bypass():
    from core.agent_follow_up import route_report_follow_up

    answer = MagicMock(return_value="Report answer")
    command = {"actions": [{"intent": "read_note", "args": ["report"]}]}
    catch = MagicMock(return_value=command)
    consume = MagicMock()
    services = {
        "satellite_id": "satellite", "cancel_check": None, "stats": None,
        "consume_report": consume, "answer_report": answer, "active_task": lambda: None,
        "catch_intent": catch,
    }
    route = route_report_follow_up("Read the report note", **services)
    assert route.caught == command
    assert route.reply is None
    catch.return_value = None
    assert route_report_follow_up("Search again for the report", **services).reply is None
    answer.assert_not_called()
    consume.assert_not_called()


@pytest.mark.parametrize("status", ["QUEUED", "RUNNING", "PAUSED"])
def test_report_routing_waits_for_active_report_after_completed_report_miss(status):
    from core.agent_follow_up import route_report_follow_up

    calls = []
    route = route_report_follow_up(
        "yes", satellite_id="satellite", cancel_check=None, stats=None,
        consume_report=lambda sid: calls.append(("consume", sid)),
        answer_report=None,
        catch_intent=lambda prompt: calls.append(("catch", prompt)),
        active_task=lambda: {"status": status},
    )
    assert calls == [("consume", "satellite"), ("catch", "yes")]
    assert route.reply == "I'm still working on that. I'll let you know as soon as the report is ready."


@pytest.mark.parametrize("with_chat_transcript", [False, True])
def test_terminal_job_callback_forwards_report_card_and_only_adds_history_without_transcript(
    monkeypatch, tmp_path, with_chat_transcript,
):
    from core import thinking_reports

    monkeypatch.setattr(thinking_reports.notes_root, "get_notes_root", lambda: tmp_path)
    monkeypatch.setattr(thinking_reports.notes, "_after_write", lambda _path: None)
    assistant = Assistant.__new__(Assistant)
    assistant._turn_lock = threading.Lock()
    assistant._history = []
    assistant._completed_thinking_reports = {}
    assistant._dispatch_event = MagicMock()
    assistant._emit_turn_event = MagicMock()
    chat_id = "research-chat" if with_chat_transcript else None
    if with_chat_transcript:
        assistant._chat_id_provider = lambda: chat_id
        assistant._chat_events_provider = lambda _chat_id: []

    job = BackgroundJob(
        "12345678",
        JobSnapshot(
            "Investigate", origin_source="conversation", origin_satellite_id="dashboard-text",
            origin_conversation_id=chat_id,
        ),
        status=JobStatus.READY,
        summary="## Summary\n\nResult.",
    )
    job.note_id = thinking_reports.save_report(job)
    assistant._on_thinking_job_status(job)
    if with_chat_transcript:
        assert assistant._history == []
    else:
        assert job.note_id in assistant._history[0]["content"]
    assert not assistant._turn_lock.locked()
    assert (
        assistant._emit_turn_event.call_args.kwargs["artifact"]["report_url"]
        == f"/reports/{job.note_id}"
    )


def test_report_followup_entrypoint_passes_live_model_and_request_services(monkeypatch):
    from core import thinking_reports

    assistant = Assistant.__new__(Assistant)
    assistant.slm_model = object()
    assistant.satellites = {"satellite": object()}
    assistant._completed_thinking_reports = {
        "satellite": {"note_id": "fulloch-reports/2026-08-27-12345678"}
    }
    monkeypatch.setattr(thinking_reports, "read_report", lambda _entry: "## Summary\n\nResult.")
    monkeypatch.setattr(thinking_reports, "read_evidence", lambda _entry: {})
    generate = MagicMock(return_value="Grounded answer.")
    monkeypatch.setattr(assistant_module, "generate_slm", generate)
    cancel, stats = MagicMock(return_value=False), object()
    assert (
        assistant.answer_completed_thinking_report("satellite", "What did it say?", cancel, stats)
        == "Grounded answer."
    )
    assert generate.call_args.args == (assistant.slm_model,)
    assert generate.call_args.kwargs["cancel_check"] is cancel
    assert generate.call_args.kwargs["stats"] is stats
