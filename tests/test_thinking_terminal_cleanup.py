import logging
import time

import pytest

from core.background_jobs import BackgroundJobManager, JobStatus


def wait_terminal(manager, job_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        # Wait for terminal status and removal of the job's checkpoint.
        with manager._lock:
            job = manager._jobs[job_id]
            if job.status in {JobStatus.READY, JobStatus.FAILED} and not (
                manager._checkpoint_dir / f"{job_id}.json"
            ).exists():
                return job
        time.sleep(0.01)
    pytest.fail("job did not finish cleanup")


@pytest.mark.parametrize("fail", [False, True])
def test_terminal_job_deletes_working_files_and_logs_failure(tmp_path, caplog, fail):
    checkpoints = tmp_path / "jobs"
    ledger = tmp_path / "ledger.json"

    def worker(job, _cancelled):
        job.stage = "Synthesising report"
        if fail:
            raise RuntimeError("backend unavailable")
        return "Finished report", ""

    manager = BackgroundJobManager(worker, checkpoint_dir=checkpoints, task_ledger_path=ledger)
    with caplog.at_level(logging.ERROR):
        job_id = manager.submit("Research", origin_satellite_id="thread", origin_source="conversation")
        job = wait_terminal(manager, job_id)
    assert job.status == (JobStatus.FAILED if fail else JobStatus.READY)
    assert not checkpoints.exists()
    assert not ledger.exists()
    if fail:
        assert "Synthesising report" in caplog.text
        assert "backend unavailable" in caplog.text
    else:
        assert job.summary == "Finished report"


def test_terminal_cleanup_preserves_other_queued_job(tmp_path):
    manager = BackgroundJobManager(lambda *_: ("", ""), admission_check=lambda: False,
                                   checkpoint_dir=tmp_path / "jobs")
    first = manager.submit("first")
    second = manager.submit("second")
    assert manager.cancel(first)
    assert (tmp_path / "jobs" / f"{second}.json").is_file()
    assert manager.cancel(second)
    assert not (tmp_path / "jobs").exists()
