"""Thinking-task integration API contract."""

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from server.dashboard import create_app  # noqa: E402
from server.lifecycle import READY, AppContext, Lifecycle  # noqa: E402


def _client(tmp_path: Path, assistant: MagicMock) -> TestClient:
    config_path = tmp_path / "config.yml"
    config_path.write_text("general: {}\n")
    lifecycle = Lifecycle(phase=READY)
    return TestClient(
        create_app(
            assistant,
            lifecycle=lifecycle,
            context=AppContext(lifecycle=lifecycle, config_path=str(config_path), assistant=assistant),
        )
    )


def test_run_and_read_thinking_task(tmp_path):
    from core.satellite_context import current_conversation_id

    assistant = MagicMock()
    assistant.greeting_text = ""
    client = _client(tmp_path, assistant)
    chat_id = client.get("/history?state=true").json()["conversation_id"]
    assistant.run_thinking_task.side_effect = lambda _: {
        "id": "job-1", "status": "QUEUED", "origin_conversation_id": current_conversation_id.get(),
    }
    assistant.thinking_task_status.return_value = {
        "id": "job-1", "status": "RUNNING", "origin_conversation_id": chat_id,
    }

    response = client.post("/thinking/run", json={"task": "Research local weather"})
    assert response.status_code == 200
    assert response.json()["id"] == "job-1"
    assert response.json()["origin_conversation_id"] == chat_id
    assistant.run_thinking_task.assert_called_once_with("Research local weather")

    response = client.get("/thinking/job-1")
    assert response.status_code == 200
    assert response.json()["status"] == "RUNNING"


def test_thinking_task_disabled_and_cancelled_job_errors(tmp_path):
    assistant = MagicMock()
    assistant.run_thinking_task.side_effect = RuntimeError("thinking is disabled")
    assistant.cancel_thinking_task.return_value = False
    client = _client(tmp_path, assistant)

    assert client.post("/thinking/run", json={"task": "Research"}).status_code == 409
    assert client.post("/thinking/job-1/cancel").status_code == 404


@pytest.mark.parametrize("cancel", [False, True])
def test_deep_think_job_writes_and_serves_one_report_unless_cancelled(tmp_path, monkeypatch, cancel):
    from core import thinking_reports
    from core.assistant import Assistant
    from core.background_jobs import JobStatus
    from tools import capabilities
    from tools.tool_registry import ThinkingResult

    vault = tmp_path / "vault"
    indexed = MagicMock()
    monkeypatch.setattr(thinking_reports.notes_root, "get_notes_root", lambda: vault)
    monkeypatch.setattr(thinking_reports.notes, "_after_write", indexed)
    monkeypatch.setattr("core.assistant.AudioCapture", MagicMock())
    finished = threading.Event()
    writing = threading.Event()
    release = threading.Event()
    on_status = Assistant._on_thinking_job_status

    def notify(assistant, job):
        on_status(assistant, job)
        if job.status in {JobStatus.READY, JobStatus.FAILED, JobStatus.CANCELLED}:
            finished.set()

    monkeypatch.setattr(Assistant, "_on_thinking_job_status", notify)
    search = MagicMock(return_value=ThinkingResult(
        "One source was retrieved.", scope="One public report.",
        evidence={"sources": [{
            "url": "https://example.test/solar", "eligible": True,
            "title": "Solar Cost Study", "evidence": "Installation costs fell in 2025.",
        }]},
    ))
    monkeypatch.setattr(capabilities, "native_capabilities", lambda _names: {
        "external_information": SimpleNamespace(access_class="read", invoke=search),
    })

    def generate(*, response_schema, user_prompt, cancel_check, **_kwargs):
        if response_schema is not None:
            return json.dumps({
                "RetrievalPlan": {"search_terms": ["solar costs"], "tool_calls": []},
                "Grouping": {"clusters": [{"title": "Costs", "source_ids": ["S1"]}]},
                "Review": {"findings": [], "gaps": [], "follow_up": {"search_terms": [], "tool_calls": []}},
            }[response_schema["title"]])
        if user_prompt.startswith("In at most 100 words"):
            return "Installation costs fell in 2025."
        writing.set()
        if cancel:
            assert release.wait(3)
            assert cancel_check()
        return "# Solar costs\n\n## Executive Summary\n\nInstallation costs fell in 2025. [S1]\n"

    assistant = Assistant(wakeword="hey atticus", thinking={"task_ledger_path": tmp_path / "tasks.json"})
    assistant.slm_model = SimpleNamespace(generate=generate)
    assistant.models_ready.set()
    client = _client(tmp_path, assistant)
    queued = client.post("/thinking/run", json={"task": "Compare solar costs"})
    assert queued.status_code == 200
    status_url = f"/thinking/{queued.json()['id']}"
    try:
        assert writing.wait(3), client.get(status_url).json()
        if cancel:
            assert client.post(f"{status_url}/cancel").status_code == 200
    finally:
        release.set()
    assert finished.wait(3)
    status = client.get(status_url).json()
    search.assert_called_once_with([], {"query": "solar costs", "profile": "research"})
    paths = list(vault.rglob("*.*"))
    if cancel:
        assert status["status"] == "CANCELLED"
        assert paths == []
        indexed.assert_not_called()
    else:
        assert status["status"] == "READY"
        assert paths == [vault / f"{status['note_id']}.md"]
        assert "-compare-solar-costs-" in paths[0].name
        report = paths[0].read_text(encoding="utf-8")
        assert "Installation costs fell in 2025. [S1]" in report
        assert "https://example.test/solar" in report
        indexed.assert_called_once_with(paths[0])
        link = status["partial_artifact_link"]
        page = client.get(link)
        assert page.status_code == 200
        assert 'href="https://example.test/solar"' in page.text
        assert client.put(link, json={"content": "# Edited report"}).status_code == 200
