"""Vault report delivery and support for older saved reports."""

import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from core import thinking_reports as reports
from core.background_jobs import BackgroundJob, JobSnapshot, JobStatus


@pytest.fixture
def report_root(tmp_path, monkeypatch):
    monkeypatch.setattr(reports.notes_root, "get_notes_root", lambda: tmp_path)
    monkeypatch.setattr(reports.notes, "_after_write", lambda _path: None)
    return tmp_path


def test_vault_saves_the_reporter_markdown_as_a_single_named_file(report_root):
    markdown = "# Solar Costs\n\n## Executive Summary\n\nSolar costs fell. [S1]\n\n## Sources\n\n- **S1**: Example\n"
    job = BackgroundJob(
        "12acf010", JobSnapshot("Compare solar costs in Sydney"), summary=markdown,
        created_at=datetime(2026, 12, 1, 15, 4, 31, 123456, tzinfo=timezone.utc).timestamp(),
    )
    note_id = reports.save_report(job)
    assert note_id == "fulloch-reports/20261201T150431123456Z-compare-solar-costs-in-sydney-12acf010"
    path = report_root / (note_id + ".md")
    assert list(path.parent.iterdir()) == [path]
    assert reports.read_report({"note_id": note_id}) == markdown
    assert reports.report_summary(markdown) == "Solar costs fell."

    path.write_text("# Edited by user\n", encoding="utf-8")
    assert reports.save_report(job) == note_id
    assert path.read_text(encoding="utf-8") == "# Edited by user\n"


def test_spoken_report_summary_is_short_and_sentence_complete():
    report = "One finding is useful. Two finding is useful. Three finding is useful."
    assert reports.spoken_summary(report) == "One finding is useful. Two finding is useful."


def test_report_summary_keeps_the_first_three_summary_sentences():
    report = (
        "## Executive Summary\n\nFirst key finding. Second key finding. Third key finding. "
        "Fourth finding should not be spoken.\n\n## Details\n\nMore detail."
    )
    assert reports.report_summary(report) == "First key finding. Second key finding. Third key finding."


def test_completed_report_is_available_after_a_satellite_reconnect(monkeypatch):
    completed = {"old-session": {
        "note_id": "fulloch-reports/2026-08-27-12345678",
        "task": "Compare options",
        "summary_delivered": False,
    }}
    monkeypatch.setattr(reports, "read_report", lambda _pending: "Finding. Conclusion.")
    entry = reports.completed_entry("new-session", completed, {"new-session": object()})
    assert reports.consume_report(entry).startswith("Here's the short version. Finding. Conclusion.")
    assert set(completed) == {"new-session"}
    assert reports.consume_report(entry) == "Here is the full report. Finding. Conclusion."


def test_legacy_report_question_uses_saved_facts_but_not_debug_traces(report_root):
    note_id = "fulloch-reports/2026-08-27-12345678"
    report_path = report_root / (note_id + ".md")
    report_path.parent.mkdir()
    report_path.write_text("# Deep Think Report\n\nThe installation cost is $4,000.", encoding="utf-8")
    report_path.with_suffix(".evidence.json").write_text(
        json.dumps({"artifacts": {"artifact-001": {"data": {"price": 4000}}},
                    "model_budget": {"messages": ["DEBUG PROMPT AND TOKEN STATS"]}}), encoding="utf-8",
    )
    generate = MagicMock(return_value="The report lists $4,000.")
    assert reports.answer_report(
        {"note_id": note_id}, "What did it say about installation costs?",
        model=object(), generate=generate, max_new_tokens=256, cancel_check=None,
    ) == "The report lists $4,000."
    prompt = generate.call_args.kwargs["system_prompt"]
    assert "The installation cost is $4,000." in prompt
    assert '"price":4000' in prompt
    assert "DEBUG PROMPT AND TOKEN STATS" not in prompt


def test_legacy_followup_keeps_complete_linked_evidence_and_discloses_omissions():
    data = {
        "source_registry": {"source-1": {
            "title": "Example", "url": "https://example.test",
            "text": "The original statement includes a qualifier.",
        }},
        "fact_cards": [
            {"id": "kept", "source": "source-1", "claim": "A qualified statement."},
            {"id": "conflict", "status": "conflicted", "claim": "Disputed."},
            {"id": "secret", "record": {"api_key": "private"}},
            {"id": "large", "claim": "x" * 2_000},
        ],
    }
    packet = reports.followup_evidence(data, "What did the source say?", max_chars=800)
    assert [claim["id"] for claim in packet["claims"]] == ["kept"]
    assert packet["sources"][0]["id"] == "source-1"
    assert packet["passages"][0]["text"] == "The original statement includes a qualifier."
    assert "3 saved records were omitted" in packet["passages"][1]["notice"]
    serialized = json.dumps(packet, ensure_ascii=True)
    assert len(serialized) <= 800
    assert "private" not in serialized and "x" * 100 not in serialized


def test_legacy_followup_tolerates_malformed_optional_fields():
    packet = reports.followup_evidence({
        "fact_cards": [{"id": "example", "source": [], "scope_id": {}, "claim": "Example."}],
        "source_registry": {},
        "scope_registry": {},
    }, "What is shown?")
    assert packet["claims"][0]["claim"] == "Example."
    assert reports.followup_evidence({"artifacts": []}, "What is shown?")["claims"] == []


@pytest.mark.parametrize("note_id", ["../secret", "fulloch-reports/invalid", "fulloch-reports/2026-08-27-12345678"])
def test_missing_or_invalid_reports_do_not_generate(report_root, note_id):
    generate = MagicMock()
    pending = {"note_id": note_id}
    assert reports.read_report(pending) is None and reports.read_evidence(pending) == {}
    assert reports.answer_report(
        pending, "Read it", model=None, generate=generate, max_new_tokens=256, cancel_check=None,
    ) == "I can't retrieve that completed report right now."
    generate.assert_not_called()


def test_report_path_cannot_point_outside_the_reports_folder(report_root):
    note_id = "fulloch-reports/2026-08-27-12345678"
    path = report_root / (note_id + ".md")
    path.parent.mkdir()
    secret = report_root / "private.md"
    secret.write_text("private", encoding="utf-8")
    path.symlink_to(secret)
    assert reports.read_report({"note_id": note_id}) is None


def test_memory_cancel_reports_cooldown_without_retry():
    job = BackgroundJob(
        "job", JobSnapshot("research", origin_source="conversation"),
        status=JobStatus.CANCELLED, memory_safety_stop=True,
    )
    dispatch = MagicMock()
    emit = MagicMock()
    reports.publish_status(
        job, completed_reports={}, record_history=MagicMock(), dispatch_event=dispatch,
        emit_turn_event=emit, speak_proactive=MagicMock(),
    )
    assert "memory was overloaded" in dispatch.call_args.args[0]["summary"]
    assert "try again afterwards" in emit.call_args.args[1]


@pytest.mark.parametrize("status, saved", [(JobStatus.READY, True), (JobStatus.FAILED, False), (JobStatus.FAILED, True)])
def test_conversation_notifications_start_targeted_proactive_speech(monkeypatch, report_root, status, saved):
    class ImmediateThread:
        def __init__(self, *, target, daemon, name):
            assert daemon
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(reports.threading, "Thread", ImmediateThread)
    job = BackgroundJob(
        "12345678",
        JobSnapshot("Investigate", origin_source="conversation", origin_satellite_id="kitchen"),
        status=status,
        summary="# Example\n\nA finding.\n",
    )
    if saved:
        job.note_id = reports.save_report(job)
    speak = MagicMock()
    emit = MagicMock()
    reports.publish_status(
        job, completed_reports={}, record_history=MagicMock(), dispatch_event=MagicMock(),
        emit_turn_event=emit, speak_proactive=speak,
    )
    announcement = emit.call_args.args[1]
    speak.assert_called_once_with(
        announcement, emit_event=False, satellite_id="kitchen", follow_up=status == JobStatus.READY,
    )
    assert list(Path(report_root).rglob("*.md")) == ([report_root / f"{job.note_id}.md"] if saved else [])
    if status == JobStatus.FAILED and saved:
        assert "saved the supported partial work" in announcement
        artifact = emit.call_args.kwargs["artifact"]
        assert artifact["summary"] == ""
        assert artifact["report_url"] == f"/reports/{job.note_id}"
