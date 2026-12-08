"""Incompatible research checkpoints remain inspectable and untouched."""

import json
import threading

import pytest

from core.background_jobs import BackgroundJob, BackgroundJobManager, JobSnapshot, JobStatus


@pytest.mark.parametrize("status", [
    JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.PAUSED, JobStatus.NEEDS_INPUT,
])
def test_incompatible_checkpoint_is_preserved_without_resuming(tmp_path, status):
    old = BackgroundJob("old", JobSnapshot("Previous request"), status=status)
    checkpoints = tmp_path / "jobs"
    checkpoints.mkdir()
    path = checkpoints / "old.json"
    payload = old.checkpoint()
    payload["artifacts"] = {"source": {"source_ref": {"key": "old-source"}}}
    payload["snapshot"]["conversation"] = [{"role": "user", "content": "Original question"}]
    original = json.dumps(payload).encode()
    path.write_bytes(original)
    calls = []
    manager = BackgroundJobManager(
        lambda *args: calls.append(args),
        admission_check=lambda: False,
        checkpoint_dir=checkpoints,
        checkpoint_engine="rebuild",
    )

    saved = manager.status("old")
    assert saved["status"] == JobStatus.FAILED
    assert "cannot be resumed" in saved["stage"]
    manager.checkpoint(manager._jobs["old"])
    manager._notify(manager._jobs["old"])
    assert path.read_bytes() == original

    other = manager.submit("New request")
    assert manager.cancel(other)
    assert path.read_bytes() == original
    assert not calls
    restarted = BackgroundJobManager(
        lambda *args: calls.append(args),
        admission_check=lambda: False,
        checkpoint_dir=checkpoints,
        checkpoint_engine="rebuild",
    )
    assert restarted.status("old")["status"] == JobStatus.FAILED
    assert path.read_bytes() == original
    assert not calls


@pytest.mark.parametrize("status", [JobStatus.READY, JobStatus.FAILED, JobStatus.CANCELLED])
def test_legacy_terminal_checkpoint_is_not_deleted_or_replayed(tmp_path, status):
    checkpoints = tmp_path / "jobs"
    checkpoints.mkdir()
    old = BackgroundJob("finished", JobSnapshot("Previous request"), status=status)
    old.note_id = "fulloch-reports/2026-01-01-12345678"
    path = checkpoints / "finished.json"
    original = json.dumps(old.checkpoint()).encode()
    path.write_bytes(original)
    calls = []
    manager = BackgroundJobManager(
        lambda *args: calls.append(args),
        checkpoint_dir=checkpoints,
        checkpoint_engine="rebuild",
    )
    assert manager.status("finished")["status"] == status
    assert manager.status("finished")["note_id"] == old.note_id
    assert path.read_bytes() == original
    assert not calls


def test_compatible_checkpoint_can_resume(tmp_path):
    checkpoints = tmp_path / "jobs"
    checkpoints.mkdir()
    old = BackgroundJob("compatible", JobSnapshot("Resume this request"), status=JobStatus.RUNNING)
    old.checkpoint_engine = "rebuild"
    (checkpoints / "compatible.json").write_text(json.dumps(old.checkpoint()), encoding="utf-8")
    seen = []
    done = threading.Event()

    def worker(job, _cancelled):
        seen.append(job.snapshot.task)
        done.set()
        return "Finished", ""

    BackgroundJobManager(worker, checkpoint_dir=checkpoints, checkpoint_engine="rebuild")
    assert done.wait(5)
    assert seen == ["Resume this request"]
