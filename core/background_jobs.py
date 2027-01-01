"""Bounded, single-worker background thinking job scheduler."""

import json
import logging
import os
import queue
import re
import threading
import time
import uuid
from copy import deepcopy
from dataclasses import dataclass, field, fields
from enum import Enum
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

MAX_QUEUED_JOBS = 16
MAX_STATE_CHARS = 12_000
MAX_PERSISTED_TASKS = 256


class JobStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    READY = "READY"
    NEEDS_INPUT = "NEEDS_INPUT"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    PAUSED = "PAUSED"

    def __str__(self) -> str:
        return self.value


class PartialReportError(RuntimeError):
    """The report failed, but there is an evidence brief worth saving."""

    def __init__(self, reason: str, report: str):
        super().__init__(reason)
        self.report = report


@dataclass(frozen=True)
class JobSnapshot:
    task: str
    origin_satellite_id: str | None = None
    origin_source: str = "integration"
    origin_turn_id: str | None = None
    task_record: dict = field(default_factory=dict)
    response_language: str = "en"
    response_intents_dir: str = "./data/intents"
    origin_conversation_id: str | None = None

    @property
    def thread_id(self) -> str | None:
        return self.origin_conversation_id or self.origin_satellite_id


@dataclass
class BackgroundJob:
    id: str
    snapshot: JobSnapshot
    status: JobStatus = JobStatus.QUEUED
    state: str = ""
    summary: str = ""
    error: str = ""
    note_id: str = ""
    title: str = ""
    progress: dict[str, int] = field(default_factory=dict)
    # Wall-clock generation seconds per reporter stage; attribution only.
    stage_seconds: dict[str, float] = field(default_factory=dict)
    research_checkpoint: dict = field(default_factory=dict, repr=False)
    memory_safety_stop: bool = False
    checkpoint_engine: str = ""
    stage: str = "Queued"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    checkpoint_error: bool = field(default=False, repr=False)
    incompatible_checkpoint: bool = field(default=False, repr=False)
    cancel_requested: threading.Event = field(default_factory=threading.Event, repr=False)
    pause_requested: threading.Event = field(default_factory=threading.Event, repr=False)
    # Household ownership: set when the job was queued under a resolved
    # profile identity. Unscoped consumers (HA integration) must not expose
    # or act on jobs carrying an owner until they can scope them.
    owner_user_id: str = ""

    def checkpoint(self) -> dict:
        """JSON-compatible job state, without threading primitives."""
        return deepcopy({
            item.name: dict(vars(self.snapshot)) if item.name == "snapshot" else getattr(self, item.name)
            for item in fields(self)
            if item.name not in {
                "cancel_requested", "pause_requested", "checkpoint_error", "incompatible_checkpoint",
            }
        })

    @classmethod
    def from_checkpoint(cls, value: dict):
        """Restore job metadata, ignoring removed fields in legacy checkpoints."""
        data = value["snapshot"]
        snapshot = {item.name: deepcopy(data[item.name]) for item in fields(JobSnapshot) if item.name in data}
        record = snapshot.get("task_record")
        if not isinstance(record, dict) or record and record.get("contract_version") != 2:
            from .research_task import version_task_contract

            snapshot["task_record"] = version_task_contract(
                record, snapshot["task"],
                thread_id=snapshot.get("origin_conversation_id") or snapshot.get("origin_satellite_id"),
                turn_id=snapshot.get("origin_turn_id"),
            )
        allowed = {item.name for item in fields(cls)} - {
            "snapshot", "cancel_requested", "pause_requested", "checkpoint_error", "incompatible_checkpoint",
        }
        saved = {key: deepcopy(item) for key, item in value.items() if key in allowed}
        saved["status"] = JobStatus(saved.get("status", "QUEUED"))
        return cls(snapshot=JobSnapshot(**snapshot), **saved)

    def view(self) -> dict:
        from urllib.parse import quote

        now = time.time()
        task_record = self.snapshot.task_record
        started_at = task_record.get("started_at")
        finished_at = task_record.get("finished_at")
        duration_end = finished_at if isinstance(finished_at, (int, float)) else now
        return {
            "id": self.id,
            "task": self.snapshot.task,
            "title": self.display_title(),
            "objective": task_record.get("objective") or self.snapshot.task,
            "status": self.status,
            "summary": self.summary,
            "error": self.error,
            "checkpoint_error": self.checkpoint_error,
            "note_id": self.note_id,
            "stage": self.stage,
            "origin_source": self.snapshot.origin_source,
            "origin_satellite_id": self.snapshot.origin_satellite_id,
            "origin_conversation_id": self.snapshot.origin_conversation_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "finished_at": finished_at,
            "elapsed_seconds": round(max(0.0, duration_end - self.created_at), 2),
            "progress": self.progress.copy(),
            "stage_seconds": {stage: round(seconds, 2) for stage, seconds in self.stage_seconds.items()},
            "partial_artifact_link": f"/reports/{quote(self.note_id, safe='/')}" if self.note_id else "",
            "acknowledgement_seconds": task_record.get("acknowledgement_seconds"),
            "job_duration_seconds": (
                round(max(0.0, duration_end - started_at), 3)
                if isinstance(started_at, (int, float)) else 0.0
            ),
        }

    def display_title(self) -> str:
        """Display a durable title without changing the task contract."""
        from .research_task import is_unresolved_task_reference

        record = self.snapshot.task_record
        brief = record.get("research_brief") or {}
        # A completed report's own heading (set from its H1) wins; while the
        # job is still queued the brief's title is the best available name.
        candidate = self.title or brief.get("title") or record.get("objective") or self.snapshot.task
        candidate = " ".join(str(candidate).split()).strip(" #*`\"'")
        if not candidate or re.fullmatch(r"(?:yes|yeah|yep|sure|okay|ok)[.!?]*", candidate, re.I) or is_unresolved_task_reference(candidate):
            return "Research investigation"
        return candidate[:160].rstrip()


Worker = Callable[[BackgroundJob, Callable[[], bool]], tuple[str, str]]
StatusListener = Callable[[BackgroundJob], None]
AdmissionCheck = Callable[[], bool]


def _resolve_owner_identity(user_id: str):
    """Resolve a job owner's id to a household identity, or None.

    Lazy-imports the household layer (core must not depend on server at
    module scope). A missing identity blocks private work.
    """
    try:
        from server.household import household_enabled, identity_for_user

        if not household_enabled():
            return None
        return identity_for_user(user_id)
    except Exception:
        logger.warning("Could not resolve identity for job owner %s", user_id, exc_info=True)
        return None


class BackgroundJobManager:
    """Own exactly one bounded background worker and FIFO queue."""

    def __init__(
        self,
        worker: Worker,
        status_listener: StatusListener | None = None,
        admission_check: AdmissionCheck | None = None,
        task_ledger_path: str | Path | None = None,
        checkpoint_dir: str | Path | None = None,
        checkpoint_engine: str | None = None,
        save_result: Callable[[BackgroundJob], str] | None = None,
    ):
        self._worker = worker
        self._checkpoint_engine = checkpoint_engine
        self._save_result = save_result
        self._status_listener = status_listener
        self._admission_check = admission_check or (lambda: True)
        self._jobs: dict[str, BackgroundJob] = {}
        configured_path = task_ledger_path or os.getenv("FULLOCH_TASK_LEDGER")
        self._task_ledger_path = Path(configured_path) if configured_path else None
        self._persisted_tasks = self._load_task_ledger()
        configured_checkpoints = checkpoint_dir or os.getenv(
            "FULLOCH_THINKING_CHECKPOINT_DIR", "./data/thinking-jobs",
        )
        self._checkpoint_dir = Path(configured_checkpoints) if configured_checkpoints else None
        self._queue: queue.Queue[str] = queue.Queue(MAX_QUEUED_JOBS)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._resume_job_id = self._restore_job_checkpoints()
        for saved in self._persisted_tasks.values():
            if saved.get("origin_conversation_id"):
                job = self._ledger_job(saved)
                self._jobs.setdefault(job.id, job)
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="thinking-background-worker"
        )
        self._thread.start()
        if self._resume_job_id or not self._queue.empty():
            self.wake()

    def _checkpoint_path(self, job_id: str) -> Path | None:
        if self._checkpoint_dir is None or not re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", job_id):
            return None
        return self._checkpoint_dir / f"{job_id}.json"

    def _persist_checkpoint(self, job: BackgroundJob) -> None:
        if job.incompatible_checkpoint:
            return
        path = self._checkpoint_path(job.id)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            temporary.write_text(
                json.dumps(job.checkpoint(), ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            os.replace(temporary, path)
            if job.checkpoint_error:
                logger.info("Thinking job checkpoint persistence recovered id=%s", job.id)
                job.checkpoint_error = False
        except (OSError, TypeError, ValueError):
            if not job.checkpoint_error:
                logger.exception("Could not persist thinking job checkpoint id=%s", job.id)
            job.checkpoint_error = True

    def checkpoint(self, job: BackgroundJob, *, research: dict | None = None) -> None:
        """Atomically persist job state."""
        with self._lock:
            if research is not None:
                job.research_checkpoint = research
            self._persist_checkpoint(job)

    def _restore_job_checkpoints(self) -> str | None:
        """Restore durable job state without re-running finished research.

        Checkpoints persist so an interrupted run can resume, but a process
        that exits (normally or not) leaves them behind. Re-running a job
        whose worker already finished — READY, FAILED or CANCELLED — on every
        startup would spam the dashboard with stale "I couldn't complete
        that report" messages and burn GPU on already-dead work (e.g. jobs
        that failed with "local language model is not loaded" because the
        models had not finished loading). Terminal jobs are recorded for
        status lookups and archive so they stop cluttering the checkpoint
        directory. In-flight jobs (QUEUED/RUNNING/PAUSED) are re-queued as
        before. Incompatible jobs are preserved for status lookups.
        """
        if self._checkpoint_dir is None or not self._checkpoint_dir.is_dir():
            return
        from server.household import household_enabled

        require_owner = household_enabled()
        archived = []
        pending = []
        for path in sorted(self._checkpoint_dir.glob("*.json")):
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                if (not isinstance(saved, dict) or (require_owner and "owner_user_id" not in saved)
                        or not isinstance(saved.get("owner_user_id", ""), str)):
                    raise ValueError("Missing or invalid checkpoint owner")
                job = BackgroundJob.from_checkpoint(saved)
            except (OSError, ValueError, TypeError, KeyError):
                logger.warning("Ignoring invalid thinking checkpoint file=%s", path.name)
                continue
            if path.stem != job.id:
                continue
            if (
                self._checkpoint_engine is not None
                and job.checkpoint_engine != self._checkpoint_engine
            ):
                job.incompatible_checkpoint = True
                if job.status in {JobStatus.RUNNING, JobStatus.PAUSED, JobStatus.QUEUED, JobStatus.NEEDS_INPUT}:
                    job.status = JobStatus.FAILED
                    job.stage = "Saved job cannot be resumed after the Deep Think rebuild"
                    job.summary = (
                        "This saved job uses an incompatible Deep Think version. "
                        "Its checkpoint has been preserved."
                    )
                    job.error = job.summary
                    job.snapshot.task_record["execution_status"] = "interrupted"
                self._jobs[job.id] = job
                continue
            if job.status in {JobStatus.RUNNING, JobStatus.PAUSED, JobStatus.QUEUED}:
                pending.append(job)
                continue
            elif job.status in {JobStatus.READY, JobStatus.FAILED, JobStatus.CANCELLED}:
                job.snapshot.task_record["execution_status"] = {
                    JobStatus.READY: "completed",
                    JobStatus.FAILED: "failed",
                    JobStatus.CANCELLED: "cancelled",
                }[job.status]
                archived.append(job)
            self._jobs[job.id] = job
        for job in archived:
            self._persist_task(job)
            self._cleanup_terminal(job)
        resume_job_id = None
        for job in sorted(pending, key=lambda job: (job.status == JobStatus.QUEUED, job.created_at)):
            was_active = job.status != JobStatus.QUEUED
            job.status = JobStatus.QUEUED
            job.stage = "Resuming saved research checkpoint"
            job.snapshot.task_record["execution_status"] = "queued"
            if was_active and resume_job_id is None:
                resume_job_id = job.id
            else:
                try:
                    self._queue.put_nowait(job.id)
                except queue.Full:
                    logger.warning("Thinking checkpoint queue limit reached id=%s", job.id)
                    break
            self._jobs[job.id] = job
        return resume_job_id

    def _load_task_ledger(self) -> dict[str, dict]:
        """Restore per-thread task pointers, skipping corrupt entries.

        A stale or corrupt ledger (left behind by a crashed run or a fresh
        reset that restored the file from git) must never block startup: any
        entry that fails to validate is dropped and the rest are restored.
        """
        if self._task_ledger_path is None:
            return {}
        payload = {}
        try:
            payload = json.loads(self._task_ledger_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            payload = {}
        tasks = payload.get("threads") if isinstance(payload, dict) else None
        if not isinstance(tasks, dict):
            return {}
        from server.household import household_enabled

        require_owner = household_enabled()
        restored = {}
        for thread_id, item in list(tasks.items())[-MAX_PERSISTED_TASKS:]:
            try:
                if (not isinstance(thread_id, str) or not isinstance(item, dict)
                        or (require_owner and "owner_user_id" not in item)
                        or not isinstance(item.get("owner_user_id", ""), str)
                        or not isinstance(item.get("task"), str)
                        or not isinstance(item.get("task_record"), dict)):
                    continue
                status = item.get("status", JobStatus.FAILED.value)
                JobStatus(status)
                float(item.get("created_at", 0))
                float(item.get("updated_at", 0))
                record = deepcopy(item["task_record"])
                if status in {"QUEUED", "RUNNING", "PAUSED", "NEEDS_INPUT"}:
                    status = JobStatus.FAILED.value
                    record["execution_status"] = "interrupted"
                restored[thread_id] = {**item, "status": status, "task_record": record}
            except (KeyError, TypeError, ValueError, AttributeError):
                # One bad entry must not poison the whole ledger.
                continue
        return restored

    def _persist_task(self, job: BackgroundJob) -> None:
        if job.incompatible_checkpoint:
            return
        snapshot = job.snapshot
        thread_id = snapshot.thread_id
        if self._task_ledger_path is None or not thread_id:
            return
        if not snapshot.origin_conversation_id and snapshot.origin_source != "conversation":
            return
        key = f"job:{job.id}" if snapshot.origin_conversation_id else thread_id
        current = self._persisted_tasks.get(key)
        if not snapshot.origin_conversation_id and job.status in {JobStatus.READY, JobStatus.FAILED, JobStatus.CANCELLED}:
            if current and current.get("task_record", {}).get("job_id") == job.id:
                del self._persisted_tasks[key]
                try:
                    if self._persisted_tasks:
                        self._task_ledger_path.write_text(
                            json.dumps({"version": 1, "threads": self._persisted_tasks}, ensure_ascii=False),
                            encoding="utf-8",
                        )
                    else:
                        self._task_ledger_path.unlink(missing_ok=True)
                except OSError:
                    logger.exception("Could not remove completed research task ledger entry")
            return
        if current and float(current.get("created_at", 0)) > job.created_at:
            # A slow older task must not replace a newer task's thread pointer
            # when it completes later.
            return
        self._persisted_tasks[key] = {
            "owner_user_id": job.owner_user_id,
            "task": snapshot.task,
            "task_record": deepcopy(snapshot.task_record),
            "status": job.status.value,
            "created_at": job.created_at,
            **({
                "origin_conversation_id": snapshot.origin_conversation_id,
                "origin_satellite_id": snapshot.origin_satellite_id,
                "origin_source": snapshot.origin_source,
                "origin_turn_id": snapshot.origin_turn_id,
                "stage": job.stage,
                "error": job.error,
                "note_id": job.note_id,
                "title": job.title,
                "progress": job.progress.copy(),
                "updated_at": job.updated_at,
            } if snapshot.origin_conversation_id else {}),
        }
        while len(self._persisted_tasks) > MAX_PERSISTED_TASKS:
            oldest = min(self._persisted_tasks, key=lambda key: self._persisted_tasks[key].get("created_at", 0))
            del self._persisted_tasks[oldest]
        try:
            self._task_ledger_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._task_ledger_path.with_name(f".{self._task_ledger_path.name}.{os.getpid()}.tmp")
            temporary.write_text(
                json.dumps({"version": 1, "threads": self._persisted_tasks}, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(temporary, self._task_ledger_path)
        except OSError:
            logger.exception("Could not persist conversation research task ledger")

    def _cleanup_terminal(self, job: BackgroundJob) -> None:
        """Remove the finished job's checkpoint."""
        if job.incompatible_checkpoint:
            return
        try:
            path = self._checkpoint_path(job.id)
            if path is not None:
                path.unlink(missing_ok=True)
                try:
                    path.parent.rmdir()
                except OSError:
                    pass
        except OSError:
            logger.exception("Could not clean up research working files id=%s", job.id)

    def _notify(self, job: BackgroundJob) -> None:
        try:
            if self._status_listener is not None:
                self._status_listener(job)
        except Exception:  # Observability must never stop the worker.
            logger.exception("Background thinking status listener failed")
        finally:
            # The listener may attach the durable report link or final delivery
            # classification to task state; persist those fields after it runs.
            with self._lock:
                self._persist_task(job)
                if job.status in {JobStatus.READY, JobStatus.FAILED, JobStatus.CANCELLED}:
                    self._cleanup_terminal(job)
                else:
                    self._persist_checkpoint(job)

    def wake(self) -> None:
        """Recheck idle admission after foreground activity finishes."""
        self._wake.set()

    def pause_active(self) -> bool:
        """Yield the active generation to a foreground request, if any."""
        with self._lock:
            job = next(
                (item for item in self._jobs.values() if item.status is JobStatus.RUNNING), None
            )
            if job is None:
                return False
            job.pause_requested.set()
            return True

    def submit(
        self,
        task: str,
        origin_satellite_id: str | None = None,
        origin_source: str = "integration",
        origin_turn_id: str | None = None,
        task_record: dict | None = None,
        *,
        origin_conversation_id: str | None = None,
        owner_user_id: str = "",
    ) -> str:
        from .satellite_context import current_response_intents_dir, current_response_language

        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string")
        acknowledged_started = time.monotonic()
        job_id = uuid.uuid4().hex
        from .research_task import version_task_contract

        thread_id = origin_conversation_id or origin_satellite_id
        record = version_task_contract(task_record, task.strip(), thread_id=thread_id, turn_id=origin_turn_id)
        source_turn_ids = list(dict.fromkeys(
            value for value in [*(record.get("source_turn_ids") or []), origin_turn_id]
            if isinstance(value, str) and value
        ))
        snapshot = JobSnapshot(
            task=task.strip(),
            origin_satellite_id=origin_satellite_id,
            origin_source=origin_source,
            response_language=current_response_language.get(),
            response_intents_dir=current_response_intents_dir.get(),
            origin_turn_id=origin_turn_id,
            origin_conversation_id=origin_conversation_id,
            task_record={
                "version": 2,
                "contract_version": 2,
                "task_id": record.get("task_id") or uuid.uuid4().hex,
                "thread_id": thread_id,
                "objective": str(record.get("objective") or task.strip()),
                "constraints": deepcopy(record.get("constraints") or []),
                "amendments": deepcopy(record.get("amendments") or []),
                "revision": max(1, int(record.get("revision", 1))),
                "source_turn_ids": source_turn_ids,
                "job_id": job_id,
                "parent_job_id": record.get("parent_job_id"),
                "attempt": max(1, int(record.get("attempt", 1))),
                "execution_status": "queued",
                "delivery_status": "pending",
                "typed_constraints": deepcopy(record.get("typed_constraints") or []),
                "assumptions": deepcopy(record.get("assumptions") or []),
                "answer_format": deepcopy(record.get("answer_format") or {
                    "type": "concise_report", "detail": "match the user's requested form",
                }),
                **({"research_brief": deepcopy(record["research_brief"])} if "research_brief" in record else {}),
            },
        )
        job = BackgroundJob(job_id, snapshot)
        job.owner_user_id = owner_user_id
        job.checkpoint_engine = self._checkpoint_engine or ""
        job.snapshot.task_record["acknowledged_at"] = time.time()
        with self._lock:
            self._jobs[job.id] = job
        try:
            self._queue.put_nowait(job.id)
        except queue.Full:
            with self._lock:
                self._jobs.pop(job.id, None)
            raise RuntimeError("thinking job queue is full") from None
        with self._lock:
            self._persist_task(job)
            if job.status not in {JobStatus.READY, JobStatus.FAILED, JobStatus.CANCELLED}:
                self._persist_checkpoint(job)
        self._notify(job)
        self.wake()
        job.snapshot.task_record["acknowledgement_seconds"] = round(
            time.monotonic() - acknowledged_started, 4,
        )
        with self._lock:
            self._persist_task(job)
            if job.status not in {JobStatus.READY, JobStatus.FAILED, JobStatus.CANCELLED}:
                self._persist_checkpoint(job)
        return job.id

    def status(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.view() if job else None

    def owner_of(self, job_id: str) -> str:
        """The household profile a job was queued under, or "" for household jobs."""
        with self._lock:
            job = self._jobs.get(job_id)
            return job.owner_user_id if job else ""

    def latest_for_thread(self, thread_id: str | None = None, *, conversation_id: str | None = None) -> BackgroundJob | None:
        """Return the newest conversation-origin job for exactly one thread."""
        return next(iter(self.jobs_for_thread(thread_id, conversation_id=conversation_id)), None)

    @staticmethod
    def _ledger_job(saved: dict, legacy_thread_id: str | None = None) -> BackgroundJob:
        record = deepcopy(saved["task_record"])
        created = float(saved.get("created_at", 0))
        return BackgroundJob(
            str(record.get("job_id") or "persisted-task"),
            JobSnapshot(
                saved["task"], origin_satellite_id=saved.get("origin_satellite_id", legacy_thread_id),
                origin_source=saved.get("origin_source", "conversation"), task_record=record,
                origin_turn_id=saved.get("origin_turn_id"), origin_conversation_id=saved.get("origin_conversation_id"),
            ),
            status=JobStatus(saved.get("status", "FAILED")), created_at=created,
            owner_user_id=saved.get("owner_user_id", ""),
            updated_at=float(saved.get("updated_at", created)),
            stage=saved.get("stage", "Research interrupted"), error=saved.get("error", ""),
            note_id=saved.get("note_id", ""), title=saved.get("title", ""), progress=saved.get("progress") or {},
        )

    def jobs_for_thread(self, thread_id: str | None = None, *, conversation_id: str | None = None) -> list[BackgroundJob]:
        """Return conversation jobs and the durable thread pointer, newest first."""
        from .satellite_context import current_user_identity

        owner = getattr(current_user_identity.get(), "user_id", "")
        if not conversation_id and (not isinstance(thread_id, str) or not thread_id):
            return []
        with self._lock:
            jobs = sorted(
                (job for job in self._jobs.values()
                 if job.owner_user_id == owner and job.snapshot.origin_conversation_id == conversation_id
                 and (conversation_id or (
                     job.snapshot.origin_source == "conversation" and job.snapshot.origin_satellite_id == thread_id
                 ))),
                key=lambda job: (job.created_at, job.id), reverse=True,
            )
            if jobs or conversation_id:
                return jobs
            saved = self._persisted_tasks.get(thread_id)
            if saved is not None and saved.get("owner_user_id", "") == owner:
                return [self._ledger_job(saved, thread_id)]
            return []

    def active(self, conversation_id: str | None = None, *, skip_private: bool = False,
               owner_user_id: str | None = None) -> dict | None:
        """Internal admission checks see all jobs; callers serving a user supply their scope."""
        with self._lock:
            job = next(
                (
                    item
                    for item in self._jobs.values()
                    if item.status in {JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.PAUSED}
                    and (conversation_id is None or item.snapshot.origin_conversation_id == conversation_id)
                    and (not skip_private or not item.owner_user_id)
                    and (owner_user_id is None or item.owner_user_id == owner_user_id)
                ),
                None,
            )
            return job.view() if job else None

    def update_stage(self, job: BackgroundJob, stage: str, *, progress: dict[str, int] | None = None) -> None:
        """Publish a concise worker milestone without exposing internal reasoning."""
        with self._lock:
            job.stage = stage[:160]
            if progress is not None:
                job.progress = progress.copy()
            job.updated_at = time.time()
            job.snapshot.task_record["execution_status"] = "running"
            self._persist_task(job)
            self._persist_checkpoint(job)
        self._notify(job)

    def cancel(self, job_id: str) -> bool:
        notify = False
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status in {
                JobStatus.READY,
                JobStatus.NEEDS_INPUT,
                JobStatus.FAILED,
                JobStatus.CANCELLED,
            }:
                return False
            job.cancel_requested.set()
            if job.status in {JobStatus.QUEUED, JobStatus.PAUSED}:
                job.status = JobStatus.CANCELLED
                job.updated_at = time.time()
                job.snapshot.task_record["execution_status"] = "cancelled"
                self._persist_task(job)
                self._persist_checkpoint(job)
                notify = True
        if notify:
            self._notify(job)
        return True

    def cancel_for_memory_pressure(self) -> None:
        """Cancel all pending work, including queued jobs, without replaying it."""
        with self._lock:
            jobs = [job for job in self._jobs.values() if job.status in {
                JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.PAUSED,
            }]
            for job in jobs:
                job.memory_safety_stop = True
        for job in jobs:
            self.cancel(job.id)

    def _wait_for_admission(self, job: BackgroundJob) -> bool:
        """Wait without polling hot while a foreground turn owns the one slot."""
        while not job.cancel_requested.is_set() and not self._admission_check():
            self._wake.wait(timeout=0.1)
            self._wake.clear()
        return not job.cancel_requested.is_set()

    def _run(self) -> None:
        while True:
            if self._resume_job_id is not None:
                job_id, self._resume_job_id = self._resume_job_id, None
            else:
                try:
                    job_id = self._queue.get_nowait()
                except queue.Empty:
                    self._wake.clear()
                    if self._queue.empty():
                        self._wake.wait()
                    continue
            with self._lock:
                job = self._jobs[job_id]
                if job.status is JobStatus.CANCELLED:
                    continue
            if not self._wait_for_admission(job):
                continue
            with self._lock:
                if job.cancel_requested.is_set():
                    continue
                job.status = JobStatus.RUNNING
                job.stage = "Resuming saved research checkpoint" if job.research_checkpoint else "Thinking"
                job.updated_at = time.time()
                job.snapshot.task_record["execution_status"] = "running"
                job.snapshot.task_record.setdefault("started_at", time.time())
                self._persist_task(job)
                self._persist_checkpoint(job)
            self._notify(job)
            identity_token = None
            try:
                from .satellite_context import (
                    current_conversation_id,
                    current_response_intents_dir,
                    current_response_language,
                    current_user_identity,
                )

                # Carry the owner's household identity across the whole run —
                # worker, report save and delivery — so a private job's writes
                # and events land only in that person's vault. Unowned
                # (household) jobs stay unbound.
                if job.owner_user_id:
                    owner_identity = _resolve_owner_identity(job.owner_user_id)
                    if owner_identity is None:
                        raise RuntimeError("Private research owner unavailable")
                    identity_token = current_user_identity.set(owner_identity)

                language_token = current_response_language.set(job.snapshot.response_language)
                directory_token = current_response_intents_dir.set(job.snapshot.response_intents_dir)
                chat_token = current_conversation_id.set(job.snapshot.origin_conversation_id)
                partial_error = None
                try:
                    summary, state = self._worker(
                        job,
                        lambda job=job: job.cancel_requested.is_set() or job.pause_requested.is_set(),
                    )
                except PartialReportError as exc:
                    logger.error("Background thinking job %s failed at %s: %s", job.id, job.stage, exc, exc_info=True)
                    partial_error = str(exc)
                    summary, state = exc.report, ""
                finally:
                    current_conversation_id.reset(chat_token)
                    current_response_intents_dir.reset(directory_token)
                    current_response_language.reset(language_token)
                if job.owner_user_id and _resolve_owner_identity(job.owner_user_id) != owner_identity:
                    raise RuntimeError("Private research owner changed before delivery")
                with self._lock:
                    if job.cancel_requested.is_set():
                        job.status = JobStatus.CANCELLED
                    elif job.pause_requested.is_set():
                        job.status = JobStatus.PAUSED
                        job.stage = "Paused for foreground conversation"
                    else:
                        job.summary = summary
                        job.state = state[:MAX_STATE_CHARS]
                        if partial_error is not None:
                            job.error = partial_error[:MAX_STATE_CHARS]
                            job.status = JobStatus.FAILED
                            job.snapshot.task_record.update(
                                execution_status="failed", failure_stage=job.stage, failure_reason=job.error,
                                delivery_status="blocked",
                            )
                            if self._save_result is not None:
                                try:
                                    job.note_id = self._save_result(job)
                                except Exception:
                                    logger.exception("Could not save partial report for thinking job %s", job.id)
                                else:
                                    job.snapshot.task_record["delivery_status"] = "partial"
                        else:
                            if self._save_result is not None:
                                job.stage = "Saving report"
                                job.note_id = self._save_result(job)
                            job.status = JobStatus.READY
                            job.stage = "Report ready"
                            job.snapshot.task_record["execution_status"] = "completed"
                            job.snapshot.task_record["delivery_status"] = "ready"
                        job.snapshot.task_record["finished_at"] = time.time()
                    if job.status is JobStatus.CANCELLED:
                        job.snapshot.task_record["execution_status"] = "cancelled"
                    if job.status is not JobStatus.PAUSED:
                        job.research_checkpoint = {}
                    job.updated_at = time.time()
                    self._persist_task(job)
                    self._persist_checkpoint(job)
                self._notify(job)
                if job.status is JobStatus.PAUSED and not job.cancel_requested.is_set():
                    job.pause_requested.clear()
                    self._resume_job_id = job.id
            except Exception as exc:  # Worker failures must not kill the scheduler.
                logger.error(
                    "Background thinking job %s failed at %s: %s",
                    job.id, job.stage, str(exc)[:400], exc_info=True,
                )
                with self._lock:
                    job.error = f"{type(exc).__name__}: {exc}"[:MAX_STATE_CHARS]
                    job.snapshot.task_record["failure_stage"] = job.stage
                    job.snapshot.task_record["failure_reason"] = job.error
                    job.snapshot.task_record["finished_at"] = time.time()
                    job.summary = ""
                    job.snapshot.task_record["delivery_status"] = "blocked"
                    job.status = JobStatus.FAILED
                    job.research_checkpoint = {}
                    job.snapshot.task_record["execution_status"] = "failed"
                    job.updated_at = time.time()
                    self._persist_task(job)
                    self._persist_checkpoint(job)
                self._notify(job)
            finally:
                if identity_token is not None:
                    # Re-import locally: the try body may have failed before
                    # its own import completed.
                    from .satellite_context import current_user_identity

                    current_user_identity.reset(identity_token)
