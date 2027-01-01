"""Vault storage, delivery, and follow-ups for completed Deep Think reports."""

import json
import logging
import re
import threading
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from tools import notes, notes_root
from tools.notes_storage import REPORT_DIR, slugify, write_atomic
from utils.prompts import get_thinking_report_answer_prompt
from utils.response_language import research_stage, response

from .background_jobs import BackgroundJob, JobStatus
from .satellite_context import (
    current_conversation_id,
    current_response_intents_dir,
    current_response_language,
)
from .telemetry import event as telemetry_event
from .text_utils import split_sentences

logger = logging.getLogger(__name__)
REPORT_ID = re.compile(
    rf"{REPORT_DIR}/(?:[0-9]{{8}}T[0-9]{{12}}Z-[a-z0-9-]{{1,64}}-[0-9a-f]{{8}}(?:-partial)?"
    r"|[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9a-f]{8})"
)
SUMMARY_HEADING = re.compile(
    r"(?ims)^## (?:Executive Summary|Summary|Résumé exécutif|Résumé|"
    r"Zusammenfassung|Resumen ejecutivo|Resumen)[ \t]*\n+(.*?)(?=^#{1,2}\s|\Z)"
)
SOURCE_CITATION = re.compile(r"\s*\[S\d+(?:\s*[,;]\s*S\d+)*\]")


def is_report_note_id(note_id: object) -> bool:
    return isinstance(note_id, str) and REPORT_ID.fullmatch(note_id) is not None


def report_path(note_id: object, suffix: str = ".md") -> Path | None:
    if not is_report_note_id(note_id):
        return None
    root = notes_root.get_notes_root().resolve()
    path = root / f"{note_id}{suffix}"
    return path if path.resolve() == path else None


def report_note_id(job: BackgroundJob, *, partial: bool = False) -> str:
    title = unicodedata.normalize("NFKD", job.snapshot.task).encode("ascii", "ignore").decode("ascii")
    slug = slugify(title)[:64].rstrip("-")
    stamp = datetime.fromtimestamp(job.created_at, timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    suffix = "-partial" if partial else ""
    return f"{REPORT_DIR}/{stamp}-{slug}-{job.id[:8]}{suffix}"


def save_report(job: BackgroundJob) -> str:
    """Save the reporter's Markdown unchanged under a stable job filename."""
    note_id = report_note_id(job, partial=job.status == JobStatus.FAILED)
    path = report_path(note_id)
    if path is None or not job.summary.strip():
        raise ValueError("No valid Deep Think report could be saved.")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            write_atomic(path, job.summary, prefix=".report-")
    except OSError as exc:
        logger.exception("Failed to save thinking report %s", job.id)
        raise OSError("The Deep Think report could not be saved to the Vault.") from exc
    return note_id


def completed_entry(satellite_id, completed: dict, satellites) -> dict | None:
    """Carry over a sole disconnected session's report after browser reconnect."""
    if satellite_id is None:
        return None
    pending = completed.get(satellite_id)
    if pending is not None:
        return pending
    disconnected = [sid for sid in completed if sid not in satellites]
    if len(disconnected) != 1:
        return None
    pending = completed.pop(disconnected[0])
    completed[satellite_id] = pending
    return pending


def read_report(pending: dict) -> str | None:
    try:
        path = report_path(pending.get("note_id"))
        return path.read_text(encoding="utf-8") if path is not None else None
    except (OSError, RuntimeError, ValueError):
        return None


def read_evidence(pending: dict) -> dict:
    """Read optional companion evidence from reports saved by older versions."""
    try:
        path = report_path(pending.get("note_id"), ".evidence.json")
        data = json.loads(path.read_text(encoding="utf-8")) if path is not None else {}
        return data if isinstance(data, dict) else {}
    except (OSError, RuntimeError, ValueError):
        return {}


def _has_sensitive_field(value) -> bool:
    if isinstance(value, dict):
        return any(
            re.search(r"(?:api.?key|authorization|credential|password|secret|token)", str(key), re.I)
            or _has_sensitive_field(item)
            for key, item in value.items()
        )
    return isinstance(value, list) and any(_has_sensitive_field(item) for item in value)


def followup_evidence(evidence: dict, question: str, *, max_chars: int = 8_000) -> dict:
    """Read complete, bounded legacy records without exposing job diagnostics."""
    del question
    result = {"sources": [], "scopes": [], "claims": [], "passages": []}
    registry = evidence.get("source_registry")
    scopes = evidence.get("scope_registry")
    records = evidence.get("fact_cards")
    records = records if isinstance(records, list) else []
    if not records:
        artifacts = evidence.get("artifacts")
        if isinstance(artifacts, dict):
            records = [
                {"id": identifier, "record": item["data"]}
                for identifier, item in artifacts.items()
                if isinstance(item, dict) and isinstance(item.get("data"), dict)
            ]
        if not records and isinstance(entries := evidence.get("evidence"), list):
            records = [
                {"id": f"result-{index}", "record": item["evidence"]}
                for index, item in enumerate(entries, 1)
                if isinstance(item, dict) and isinstance(item.get("evidence"), dict)
            ]
    omitted = 0
    for record in records:
        if (
            not isinstance(record, dict)
            or record.get("status") == "conflicted"
            or record.get("compatibility") in ("incompatible", "scope_conflict")
            or _has_sensitive_field(record)
        ):
            omitted += 1
            continue
        candidate = {key: list(value) for key, value in result.items()}
        source_id = record.get("source")
        source = registry.get(source_id) if isinstance(registry, dict) and isinstance(source_id, str) else None
        if isinstance(source, dict):
            metadata = {
                key: source[key] for key in ("id", "title", "url", "class", "retrieved_at", "published_at")
                if key in source
            }
            metadata.setdefault("id", source_id)
            if metadata not in candidate["sources"]:
                candidate["sources"].append(metadata)
            text = source.get("text") or source.get("source_text")
            if isinstance(text, str):
                passage = {"source": source_id, "text": text}
                if passage not in candidate["passages"]:
                    candidate["passages"].append(passage)
        scope_id = record.get("scope_id")
        scope = scopes.get(scope_id) if isinstance(scopes, dict) and isinstance(scope_id, str) else None
        if isinstance(scope, dict) and not _has_sensitive_field(scope):
            scoped = {"id": scope_id, **scope}
            if scoped not in candidate["scopes"]:
                candidate["scopes"].append(scoped)
        candidate["claims"].append(record)
        if len(json.dumps(candidate, ensure_ascii=True)) <= max(0, max_chars - 100):
            result = candidate
        else:
            omitted += 1
    if omitted:
        notice = {"notice": f"{omitted} saved records were omitted from this bounded view."}
        candidate = {**result, "passages": [*result["passages"], notice]}
        if len(json.dumps(candidate, ensure_ascii=True)) <= max_chars:
            result = candidate
    return result


def spoken_summary(report: str, *, fallback: str | None = None) -> str:
    summary = SUMMARY_HEADING.search(report)
    text = summary[1] if summary else re.sub(r"(?m)^#{1,6}\s+.*$", "", report)
    selected = []
    total = 0
    for sentence in split_sentences(SOURCE_CITATION.sub("", text).strip()):
        if len(selected) == 2 or total + len(sentence) > 450:
            break
        selected.append(sentence)
        total += len(sentence) + 1
    return " ".join(selected) or fallback or response("report_completed_fallback")


def report_summary(report: str, *, fallback: str | None = None) -> str:
    match = SUMMARY_HEADING.search(report)
    if match:
        sentences = split_sentences(" ".join(SOURCE_CITATION.sub("", match[1]).split()))
        if sentences:
            return " ".join(sentences[:3])
    return spoken_summary(report, fallback=fallback)


def consume_report(pending: dict | None) -> str | None:
    if pending is None:
        return None
    report = read_report(pending)
    if report is None:
        return response("report_unavailable")
    if pending.get("summary_delivered"):
        return response("report_full_prefix") + report
    pending["summary_delivered"] = True
    return response("report_short_prefix") + report_summary(report) + response("report_full_offer")


def answer_report(pending, question, *, model, generate, max_new_tokens, cancel_check, stats=None):
    """Ground the answer in the saved Markdown and any legacy companion evidence."""
    if pending is None:
        return None
    report = read_report(pending)
    if report is None:
        return response("report_unavailable")
    evidence = read_evidence(pending)
    answer = generate(
        model,
        user_prompt=question,
        system_prompt=get_thinking_report_answer_prompt(
            report, followup_evidence(evidence, question) if evidence else None,
        ),
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        cancel_check=cancel_check,
        stats=stats,
    )
    return (answer or response("report_no_answer")).strip()


def _job_response(job: BackgroundJob, key: str, **values: object) -> str:
    language_token = current_response_language.set(job.snapshot.response_language)
    dir_token = current_response_intents_dir.set(job.snapshot.response_intents_dir)
    try:
        return response(key, **values)
    finally:
        current_response_intents_dir.reset(dir_token)
        current_response_language.reset(language_token)


def report_artifact(job: BackgroundJob) -> dict | None:
    if job.status not in {JobStatus.READY, JobStatus.FAILED} or not job.note_id:
        return None
    partial = job.status == JobStatus.FAILED
    summary = "" if partial else report_summary(job.summary, fallback=_job_response(job, "report_completed_fallback"))
    return {
        "type": "generated_report",
        "title": job.display_title(),
        "created_at": job.created_at,
        "summary": summary,
        "partial": partial,
        "report_url": f"/reports/{quote(job.note_id, safe='/')}",
    }


def _queue_report_card(job: BackgroundJob, artifact: dict, summary: str) -> None:
    """File a notification card when a Deep Think report completes.

    Purely additive: a card is a suggestion in the dashboard inbox, never an
    action. Failures are logged and dropped — report delivery must not depend
    on the notifications store.
    """
    try:
        from . import notifications

        store = notifications.get_store()
        if job.snapshot.origin_source == "proactive":
            # The investigation that queued this job already filed its own
            # card; link the finished report onto it instead of filing a
            # second one. Never revive a dismissed, expired or trimmed finding.
            source_card = store.find_by_evidence("deep_think_queued", job.id)
            if source_card is not None:
                store.attach_report_url(source_card["id"], artifact.get("report_url") or "")
            return
        store.create_card(
            kind="report",
            title=artifact["title"],
            body=summary,
            evidence=[{
                "source": "deep_think",
                "ref": job.id,
                "detail": job.snapshot.task[:300],
            }],
            actions=[{"type": "open_report"}, {"type": "read_aloud"}],
            report_url=artifact.get("report_url"),
            fingerprint=notifications.fingerprint_of("report", job.id),
        )
    except Exception:
        logger.debug("Could not queue a report notification card", exc_info=True)


def publish_status(
    job: BackgroundJob, *, completed_reports: dict, record_history, dispatch_event,
    emit_turn_event, speak_proactive,
) -> None:
    """Publish lifecycle events and attach the Vault document on completion."""
    from .satellite_context import current_user_identity

    identity = current_user_identity.get()
    if job.owner_user_id and (not identity or identity.user_id != job.owner_user_id):
        return
    satellite_id = job.snapshot.origin_satellite_id
    chat_id = job.snapshot.origin_conversation_id
    conversational = job.snapshot.origin_source == "conversation"
    task_record = job.snapshot.task_record
    artifact = report_artifact(job)
    summary = ""
    announcement = ""
    reason = ""
    if artifact is not None:
        path = report_path(job.note_id)
        if path is not None and path.is_file():
            try:
                notes._after_write(path)
            except Exception:
                logger.exception("Failed to index thinking report %s", job.id)
        if job.status == JobStatus.READY:
            _queue_report_card(job, artifact, artifact.get("summary", ""))
    if job.owner_user_id:
        return  # profile inbox only; no shared events, history or announcements
    if job.status == JobStatus.FAILED:
        summary = _job_response(job, "report_failed_partial" if artifact is not None else "report_failed")
        reason = job.error
        announcement = summary
    elif artifact is not None:
        summary = artifact["summary"]
        reason = task_record.get("delivery_status") or "ready"
        announcement = _job_response(job, "report_saved")
    elif job.status == JobStatus.CANCELLED:
        reason = "cancelled"
        if job.memory_safety_stop:
            summary = announcement = _job_response(job, "report_memory_stop")

    view = job.view()
    telemetry_event(
        "thinking_job_status", job_id=job.id, turn_id=job.snapshot.origin_turn_id,
        status=job.status, stage=job.stage, elapsed_seconds=view["elapsed_seconds"], terminal_reason=reason,
    )
    dispatch_event({
        "role": "thinking",
        "ts": time.time(),
        "job_id": job.id,
        "turn_id": job.snapshot.origin_turn_id,
        "conversation_id": chat_id,
        "status": job.status,
        "summary": summary[:500],
        "error": view["error"],
        "note_id": view["note_id"],
        "partial_artifact_link": view["partial_artifact_link"],
        "elapsed_seconds": view["elapsed_seconds"],
        "terminal_reason": reason,
        "task": view["task"],
        "title": view["title"],
        "objective": view["objective"],
        "stage": research_stage(job.stage, render=lambda key, **values: _job_response(job, key, **values)),
        "progress": view["progress"],
        "acknowledgement_seconds": view["acknowledgement_seconds"],
        "job_duration_seconds": view["job_duration_seconds"],
    })
    if artifact is not None and job.status == JobStatus.READY and conversational:
        record_history({
            "role": "tool",
            "name": "deep_think",
            "content": (
                f"Deep-think report for: {job.snapshot.task}\n"
                f"Summary: {summary}\nReport note: {job.note_id}"
            ),
        })
        if report_thread := chat_id or satellite_id:
            completed_reports[report_thread] = {
                "note_id": job.note_id, "task": job.snapshot.task, "summary_delivered": False,
            }
        if satellite_id and satellite_id != "dashboard-text":
            announcement += " " + _job_response(job, "report_summary_question")
    if job.snapshot.origin_source == "proactive" or not announcement or (not conversational and artifact is None):
        return
    if emit_turn_event is not None:
        emit_turn_event("assistant", announcement, "proactive", satellite_id=satellite_id, artifact=artifact)

    if speak_proactive is not None and conversational and satellite_id and satellite_id != "dashboard-text":
        def deliver():
            language_token = current_response_language.set(job.snapshot.response_language)
            directory_token = current_response_intents_dir.set(job.snapshot.response_intents_dir)
            chat_token = current_conversation_id.set(chat_id)
            try:
                speak_proactive(
                    announcement, emit_event=False, satellite_id=satellite_id, follow_up=job.status == JobStatus.READY,
                    **({"requires_current_chat": True} if chat_id else {}),
                )
            finally:
                current_conversation_id.reset(chat_token)
                current_response_intents_dir.reset(directory_token)
                current_response_language.reset(language_token)

        threading.Thread(target=deliver, daemon=True, name=f"thinking-report-{job.id[:8]}").start()
