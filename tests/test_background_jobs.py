"""Single-worker background thinking scheduler."""

import json
import logging
import threading
import time

from core.background_jobs import (  # noqa: E402
    BackgroundJob,
    BackgroundJobManager,
    JobSnapshot,
    JobStatus,
)


def test_job_runs_with_a_copy_of_the_task_record():
    done = threading.Event()
    seen = {}

    def worker(job, _cancelled):
        seen["constraints"] = job.snapshot.task_record["constraints"]
        done.set()
        return "complete", "saved state"

    admitted = threading.Event()
    manager = BackgroundJobManager(worker, admission_check=admitted.is_set)
    record = {"constraints": ["original"]}
    job_id = manager.submit("research", task_record=record)
    record["constraints"][0] = "mutated"
    admitted.set()
    manager.wake()
    assert done.wait(1)
    assert seen["constraints"] == ["original"]
    assert manager.status(job_id)["status"] == JobStatus.READY
    assert manager.status(job_id)["note_id"] == ""


def test_job_status_is_string_serializable_on_supported_python_versions():
    assert isinstance(JobStatus.QUEUED, str)
    assert str(JobStatus.QUEUED) == "QUEUED"
    assert JobStatus.QUEUED.value == "QUEUED"


def test_queued_job_can_be_cancelled():
    blocker = threading.Event()
    manager = BackgroundJobManager(lambda _job, _cancelled: (blocker.wait(), ""))
    first = manager.submit("first")
    second = manager.submit("second")
    assert manager.cancel(second) is True
    blocker.set()
    assert manager.status(second)["status"] == JobStatus.CANCELLED
    assert manager.status(first) is not None


def test_memory_pressure_cancels_running_and_queued_jobs_without_retry():
    started = threading.Event()
    finished = threading.Event()
    calls = []

    def worker(job, cancelled):
        calls.append(job.id)
        started.set()
        while not cancelled():
            finished.wait(0.01)
        return "", ""

    manager = BackgroundJobManager(worker)
    first = manager.submit("first")
    assert started.wait(1)
    second = manager.submit("second")
    manager.cancel_for_memory_pressure()
    for _ in range(100):
        if manager.status(first)["status"] == JobStatus.CANCELLED:
            break
        finished.wait(0.01)
    assert manager.status(first)["status"] == JobStatus.CANCELLED
    assert manager.status(second)["status"] == JobStatus.CANCELLED
    assert calls == [first]


def test_job_waits_for_idle_admission_and_resumes_after_pause():
    admitted = threading.Event()
    started = threading.Event()
    release = threading.Event()
    paused = threading.Event()
    runs = []

    def worker(job, cancelled):
        runs.append(job.id)
        started.set()
        while not release.wait(0.01):
            if cancelled():
                paused.set()
                return "", "checkpoint"
        return "complete", "state"

    manager = BackgroundJobManager(worker, admission_check=admitted.is_set)
    job_id = manager.submit("research")
    assert not started.wait(0.05)
    admitted.set()
    manager.wake()
    assert started.wait(1)
    admitted.clear()
    assert manager.pause_active() is True
    assert paused.wait(1)
    assert manager.status(job_id)["status"] == JobStatus.PAUSED
    next_job = manager.submit("later research")

    admitted.clear()
    manager.wake()
    assert manager.status(job_id)["status"] == JobStatus.PAUSED
    admitted.set()
    release.set()
    manager.wake()
    for _ in range(100):
        if manager.status(next_job)["status"] == JobStatus.READY:
            break
        threading.Event().wait(0.01)
    assert manager.status(job_id)["status"] == JobStatus.READY
    assert manager.status(next_job)["status"] == JobStatus.READY
    assert runs == [job_id, job_id, next_job]


def test_checkpoint_failure_preserves_last_good_file_and_reports_recovery(tmp_path, caplog):
    job = BackgroundJob("failure-job", JobSnapshot("Research"))
    manager = BackgroundJobManager(lambda *_: ("unused", ""), checkpoint_dir=tmp_path)
    manager.checkpoint(job)
    path = tmp_path / "failure-job.json"
    original = path.read_bytes()
    job.snapshot.task_record["unexpected_set"] = {"not silently discarded"}

    with caplog.at_level(logging.INFO, logger="core.background_jobs"):
        manager.checkpoint(job)
        manager.checkpoint(job)
        assert job.view()["checkpoint_error"] is True
        assert path.read_bytes() == original
        assert caplog.text.count("Could not persist thinking job checkpoint") == 1
        del job.snapshot.task_record["unexpected_set"]
        job.status = JobStatus.FAILED
        manager.checkpoint(job)

    assert not job.checkpoint_error
    assert json.loads(path.read_text())["status"] == "FAILED"
    assert "checkpoint persistence recovered" in caplog.text


def test_lifecycle_keeps_delivery_pending_until_report_is_saved():
    done = threading.Event()
    seen = {}

    def worker(job, _cancelled):
        seen["job"] = job
        done.set()
        return "A report.", ""

    manager = BackgroundJobManager(worker, admission_check=lambda: False, save_result=lambda _: "report-note")
    job_id = manager.submit("Research the requested comparison")
    queued = manager._jobs[job_id]
    assert queued.snapshot.task_record["execution_status"] == "queued"
    assert queued.snapshot.task_record["delivery_status"] == "pending"
    assert "completed" not in queued.stage.casefold()

    manager._admission_check = lambda: True
    manager.wake()
    assert done.wait(1)
    for _ in range(100):
        if manager.status(job_id)["status"] == JobStatus.READY:
            break
        threading.Event().wait(0.01)

    completed = seen["job"]
    assert completed.snapshot.task_record["execution_status"] == "completed"
    assert completed.snapshot.task_record["delivery_status"] == "ready"
    assert completed.note_id == "report-note"
    assert completed.stage == "Report ready"


def test_worker_failure_persists_actual_stage_and_exception_reason(tmp_path):
    done = threading.Event()

    def worker(job, _cancelled):
        job.stage = "card extraction"
        raise ValueError("source record failed schema validation")

    manager = BackgroundJobManager(
        worker, task_ledger_path=tmp_path / "tasks.json", checkpoint_dir=tmp_path / "checkpoints",
    )
    job_id = manager.submit("Research documented options")
    for _ in range(100):
        job = manager._jobs[job_id]
        if job.status == JobStatus.FAILED:
            done.set()
            break
        threading.Event().wait(0.01)

    assert done.wait(0)
    assert job.snapshot.task_record["failure_stage"] == "card extraction"
    assert job.snapshot.task_record["failure_reason"] == (
        "ValueError: source record failed schema validation"
    )
    assert job.snapshot.task_record["delivery_status"] == "blocked"


def test_save_failure_does_not_mark_report_ready(tmp_path):
    done = threading.Event()

    def save(_job):
        raise OSError("Vault is unavailable")

    def notify(job):
        if job.status == JobStatus.FAILED:
            done.set()

    manager = BackgroundJobManager(
        lambda *_: ("# Draft report", ""), status_listener=notify, checkpoint_dir=tmp_path, save_result=save,
    )
    job_id = manager.submit("Research")
    assert done.wait(2)
    job = manager._jobs[job_id]
    assert job.summary == ""
    assert job.note_id == ""
    assert job.snapshot.task_record["delivery_status"] == "blocked"
    for _ in range(100):
        if not (tmp_path / f"{job_id}.json").exists():
            break
        threading.Event().wait(0.01)
    assert not (tmp_path / f"{job_id}.json").exists()


def test_status_separates_acknowledgement_latency_from_active_job_duration():
    job = BackgroundJob("timed-job", JobSnapshot("Research"))
    job.snapshot.task_record.update({
        "acknowledgement_seconds": 0.0123,
        "started_at": time.time() - 4,
        "finished_at": time.time() - 1,
    })
    view = job.view()

    assert view["acknowledgement_seconds"] == 0.0123
    assert 2.9 <= view["job_duration_seconds"] <= 3.1


def test_terminal_checkpoints_are_archived_not_rerun(tmp_path):
    """A restart must not re-run jobs that already reached a terminal state.

    Checkpoints for READY/FAILED/CANCELLED jobs are recorded for status
    lookups and archived (file removed) so a fresh process does not spam the
    dashboard with stale "I couldn't complete that report" messages.
    In-flight jobs are re-queued instead.
    """
    def terminal_job(job_id, status, *, error="", execution_status=""):
        job = BackgroundJob(job_id, JobSnapshot("Research something"), status=status)
        job.error = error
        job.stage = "Thinking" if status is JobStatus.FAILED else "Report ready"
        if execution_status:
            job.snapshot.task_record["execution_status"] = execution_status
        return job

    writer = BackgroundJobManager(lambda *_: ("unused", ""), checkpoint_dir=tmp_path)
    writer.checkpoint(terminal_job("done-job", JobStatus.READY))
    writer.checkpoint(terminal_job(
        "failed-job", JobStatus.FAILED,
        error="RuntimeError: local language model is not loaded",
        execution_status="failed",
    ))
    writer.checkpoint(terminal_job("cancelled-job", JobStatus.CANCELLED, execution_status="cancelled"))
    # An in-flight job left RUNNING by a crashed process must resume, not archive.
    writer.checkpoint(terminal_job("queued-job", JobStatus.RUNNING, execution_status="running"))

    done = threading.Event()
    seen = {}

    def worker(restored, _cancelled):
        seen[restored.id] = restored
        done.set()
        return "resumed", "state"

    manager = BackgroundJobManager(worker, checkpoint_dir=tmp_path)
    assert done.wait(1)
    assert list(seen) == ["queued-job"], "terminal jobs must not be re-queued"

    # In-flight job was re-queued and ran.
    assert manager.status("queued-job")["status"] == JobStatus.READY
    # Terminal jobs are visible to status() for lookups...
    assert manager.status("failed-job")["status"] == JobStatus.FAILED
    assert manager.status("failed-job")["error"] == "RuntimeError: local language model is not loaded"
    assert manager.status("done-job")["status"] == JobStatus.READY
    assert manager.status("cancelled-job")["status"] == JobStatus.CANCELLED
    # ...and their checkpoint files are archived away.
    assert not (tmp_path / "done-job.json").exists()
    assert not (tmp_path / "failed-job.json").exists()
    assert not (tmp_path / "cancelled-job.json").exists()


def test_running_checkpoint_is_requeued_on_restart(tmp_path):
    """A job interrupted mid-run (checkpoint left RUNNING) resumes on restart."""
    writer = BackgroundJobManager(lambda *_: ("unused", ""), checkpoint_dir=tmp_path)
    job = BackgroundJob("inflight-job", JobSnapshot("Research something"), status=JobStatus.RUNNING)
    writer.checkpoint(job, research={"turn": 2})
    writer.checkpoint(BackgroundJob("earlier-filename", JobSnapshot("Still queued")))

    done = threading.Event()
    resumed = []

    def worker(restored, _cancelled):
        resumed.append((restored.id, restored.research_checkpoint))
        return "resumed", "state"

    def listener(job):
        if job.id == "earlier-filename" and job.status == JobStatus.READY:
            done.set()

    manager = BackgroundJobManager(worker, checkpoint_dir=tmp_path, status_listener=listener)
    assert done.wait(1)
    assert resumed == [("inflight-job", {"turn": 2}), ("earlier-filename", {})]
    assert manager.status("inflight-job")["status"] == JobStatus.READY
    # Once the resumed job finishes, its working checkpoint is removed.
    for _ in range(100):
        if not (tmp_path / "inflight-job.json").exists():
            break
        threading.Event().wait(0.01)
    assert not (tmp_path / "inflight-job.json").exists()
