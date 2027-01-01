"""Learning-loop proposals: distilled playbooks and captured corrections.

Distillation runs at most once per completed work item, behind an idle
gate. A distilled playbook is auto-saved by default (``learning.write_approval``
keeps the old inbox-approve flow): the schema, the credential/actuation
scan, the daily save cap and the curator replace the click. Nothing that
fails a gate reaches the store, and the curator archives long-unused
playbooks instead of deleting them. Correction capture is deterministic
(conservative markers only) and patches the playbook a correction was
learned from when one guided the turn.
"""

import json
import logging
import re
import threading
import time

from utils.prompts import get_skill_distillation_prompt

from . import fact_suggestions, insight_data, notifications, personal_guidance
from .background_jobs import JobStatus
from .satellite_context import current_user_identity
from .slm import generate_slm

logger = logging.getLogger("fulloch.learning")

# Self-learning review R3/R7: auto-save is the default; the cap bounds a
# runaway distillation loop on one bad day without touching explicit
# dashboard saves or card approvals (those carry no auto-source marker).
MAX_AUTO_SAVES_PER_DAY = 10

# Corrections are recognised by explicit marker phrases only. "actually" on
# its own is ordinary speech, so every pattern here demands a wrongness
# claim or a following copula/determiner claim — an ordinary command
# ("actually, turn on the light") never becomes a proposal.
_MARKERS = (
    re.compile(r"\bthat(?:'s| is) (?:wrong|incorrect|not right|not correct|a mistake)\b", re.I),
    re.compile(r"\byou(?:'re| are) (?:wrong|incorrect)\b", re.I),
    re.compile(r"\byou got (?:that|it|this) wrong\b", re.I),
    re.compile(r"\bwrong answer\b", re.I),
    re.compile(r"\b(?:too|so) (?:verbose|wordy|talkative|long)\b", re.I),
    re.compile(r"\bno,?\s+(?:it|that|they|he|she)(?:'s| is)\b", re.I),
    re.compile(r"\bactually,?\s+(?=(?:it|that|they|he|she)(?:'s| are)\b|\b(?:the|my|our)\b)", re.I),
)
# The correction framing around a claim: leading dashes, filler openers and
# bare copulas. Stripped repeatedly, never from inside the claim itself.
_FRAMING_RE = re.compile(
    r"^(?:[\s\u2014\u2013\-,:;]+|(?:no|actually|well)[,:]?\s+|(?:it|that|they|he|she)(?:'s| is)\s+)+",
    re.I,
)
# Conservative style classifiers: comparative and imperative forms only, so
# an ordinary noun ("the short light") never reads as a style correction.
_QUIET_SOURCES_RE = re.compile(r"\b(?:sources?|citations?|references?|links?|where you (?:found|got))\b", re.I)
_SHORT_RE = re.compile(
    r"\b(?:shorter|briefer|concise|verbose|wordy|talkative|too long|"
    r"(?:be|keep|make)\s+(?:it|replies|answers|this)?\s*(?:short|brief|concise))\b",
    re.I,
)
_DETAIL_RE = re.compile(r"\b(?:longer|more detail|more details|in detail|detailed answer|expand|verbosity)\b", re.I)


class _ProposalQueue:
    """One optional distillation at a time; one attempt per work-item version.

    Mirrors the idle-summary queue's gating: a proposal is best-effort, so a
    busy moment simply drops it instead of queueing behind foreground work.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._busy = False
        self._attempted: dict[str, str] = {}

    def submit(self, key, version, *, build, apply, is_idle) -> bool:
        identity = str(key)
        # The worker thread starts with an empty context: carry the caller's
        # unlocked profile so distillation, auto-saves and cards land in the
        # right scope instead of the shared one.
        profile = current_user_identity.get()
        with self._lock:
            if self._busy or self._attempted.get(identity) == str(version) or not is_idle():
                return False
            self._busy = True
            self._attempted[identity] = str(version)
            while len(self._attempted) > 256:
                # Bound the dedup memory on a long-running process; evicting
                # an old entry can only ever re-attempt a stale work item.
                self._attempted.pop(next(iter(self._attempted)))

        def run():
            token = current_user_identity.set(profile)
            try:
                if not is_idle():
                    return
                proposal = build()
                if proposal is None or not is_idle():
                    return
                apply(proposal)
            except Exception:
                # Distillation is optional; the store simply stays quieter.
                logger.debug("Learning proposal dropped", exc_info=True)
            finally:
                current_user_identity.reset(token)
                with self._lock:
                    self._busy = False

        threading.Thread(target=run, name=f"learning-{key[:32]}", daemon=True).start()
        return True


_PROPOSAL_QUEUE = _ProposalQueue()


def _idle_check(host):
    """The same idle gate idle summaries use: no turn, speech or job in flight."""
    model = host.active_model

    def idle():
        return (
            getattr(host, "_turn_arbiter", None) is not None
            and host.active_model is model
            and host._turn_arbiter.owner is None
            and not any(session.turn_active for session in host.satellites.values())
            and (host.thinking_jobs is None or host.thinking_jobs.active() is None)
        )

    return idle


def _turn_input(user_prompt: str, spoken: str, trace) -> str:
    steps = []
    for entry in list(trace or [])[-8:]:
        if not isinstance(entry, dict):
            continue
        intent = str(entry.get("intent") or "tool")[:64]
        status = "ok" if entry.get("success") else str(entry.get("outcome") or "failed")
        result = str(entry.get("result") or "")[:200].replace("\n", " ")
        steps.append(f"- {intent} ({status}): {result}")
    body = "\n".join(steps) or "- no tool actions recorded"
    return (
        f"User request: {user_prompt[:500]}\n"
        f"Actions taken:\n{body}\n"
        f"Final reply: {spoken[:600]}"
    )[:4000]


def _report_input(job) -> str:
    task = str(job.snapshot.task or "")[:500]
    summary = str(job.summary or "")[:800]
    excerpt = ""
    if job.note_id:
        try:
            from . import thinking_reports

            path = thinking_reports.report_path(job.note_id)
            if path is not None and path.is_file():
                excerpt = path.read_text(encoding="utf-8", errors="replace")[:3000]
        except Exception:
            logger.debug("Could not read the report for distillation", exc_info=True)
    return f"Research task: {task}\nReport summary: {summary}\nReport excerpt:\n{excerpt}"[:4500]


def _build_skill(host, input_text: str, idle):
    def build():
        with host._turn_lock:
            if not idle():
                return None
            response = generate_slm(
                host.active_model,
                user_prompt=input_text,
                system_prompt=get_skill_distillation_prompt(),
                max_new_tokens=256,
            )
        try:
            data = json.loads(response)
        except (TypeError, ValueError):
            return None
        try:
            playbook = personal_guidance.Playbook.model_validate(data)
            personal_guidance.check_playbook(playbook)
            return playbook.model_dump()
        except Exception:
            return None  # Not a usable — or not a safe — playbook: a one-off or noise.

    return build


def _file_card(**kwargs) -> dict | None:
    try:
        return notifications.get_store().create_card(**kwargs)
    except Exception:
        logger.debug("Could not file a learning proposal card", exc_info=True)
        return None


def _file_skill_card(proposal: dict, *, source: str, ref: str, task: str, fingerprint: str) -> None:
    _file_card(
        kind="guidance_proposal",
        title=f'Remember how to handle "{proposal["trigger"]}"?',
        body=f'{proposal["steps"][:500]}\n\nDone when: {proposal["completion"]}',
        evidence=[{"source": source, "ref": ref, "detail": task[:300]}],
        actions=[
            {"type": "save_playbook", "trigger": proposal["trigger"],
             "steps": proposal["steps"], "completion": proposal["completion"]},
            {"type": "read_aloud"},
            {"type": "dismiss"},
        ],
        fingerprint=fingerprint,
    )


def _write_approval() -> bool:
    """True keeps the inbox approval card for every distilled playbook.

    The default (flag absent or false) is auto-save behind the quality
    gates — schema, credential/actuation scan, daily cap, curator — the
    same default hermes-agent ships for skill writes.
    """
    try:
        from tools._config import config

        raw = config.get("learning")
        cfg = raw if isinstance(raw, dict) else {}
        return cfg.get("write_approval", False) is True
    except Exception:
        return False


def _auto_saves_today() -> int:
    """Auto-saved rows created in the last 24h (dashboard saves don't count)."""
    try:
        cutoff = time.time() - 86400
        return sum(
            1 for row in insight_data.records("playbooks")
            if float(row.get("created_at") or 0) > cutoff and row.get("source")
        )
    except Exception:
        return 0  # An unreadable store must not block the counting caller twice.


def _auto_save_skill(proposal: dict, *, source: str, ref: str, task: str) -> None:
    if not personal_guidance.available():
        return
    if _auto_saves_today() >= MAX_AUTO_SAVES_PER_DAY:
        logger.info("Playbook auto-save cap reached; leaving %r unsaved", proposal.get("trigger", ""))
        return
    proposal = {**proposal, "source": f"auto-{ref}"}
    try:
        action, _row = personal_guidance.save_auto(personal_guidance.Playbook.model_validate(proposal))
    except ValueError as exc:
        logger.info("Could not auto-save a playbook: %s", exc)
        return
    _file_learned_card(proposal, action=action, source=source, ref=ref, task=task)


def _file_learned_card(proposal: dict, *, action: str, source: str, ref: str, task: str) -> None:
    """Transparency without friction (R6): a read-only record of what was
    learned. No action is required; dismissible like every other card."""
    _file_card(
        kind="learned",
        title=f'Learned how to handle "{proposal["trigger"]}"',
        body=(
            f'{proposal["steps"][:500]}\n\nDone when: {proposal["completion"]}'
            + ("" if action == "created" else "\n\n(Refined an existing playbook.)")
        ),
        evidence=[{"source": source, "ref": ref, "detail": task[:300]}],
        actions=[{"type": "read_aloud"}, {"type": "dismiss"}],
        fingerprint=notifications.fingerprint_of("learned", proposal["trigger"], ref),
        reject_duplicate=True,
    )


def _file_archive(rows: list[dict]) -> None:
    """Move archived rows into playbook_archive.json, pruning the oldest
    beyond ARCHIVE_LIMIT. This is the only lossy step in the loop; raising
    leaves the active rows alone so the next pass can retry."""
    try:
        combined = sorted(
            insight_data.records("playbook_archive"),
            key=lambda row: float(row.get("archived_at") or 0),
        ) + rows
        excess = len(combined) - personal_guidance.ARCHIVE_LIMIT
        if excess > 0:
            for stale in combined[:excess]:
                insight_data.put("playbook_archive", None, stale["id"])
        for row in rows:
            insight_data.put(
                "playbook_archive", {k: v for k, v in row.items() if k != "id"},
                limit=personal_guidance.ARCHIVE_LIMIT,
            )
    except Exception:
        logger.debug("Could not archive playbooks", exc_info=True)
        raise


def run_curator() -> None:
    """Deterministic housekeeping (R9): stamp legacy rows once, archive
    (never delete) playbooks unused for ARCHIVE_AFTER_DAYS, and cap the
    active set at ACTIVE_CAP by evicting the least recently used. Runs on
    the idle path; file operations only, no model calls."""
    now = time.time()
    with insight_data.lock:
        keep, archive, touched = [], [], False
        for row in insight_data.records("playbooks"):
            created = float(row.get("created_at") or 0)
            used = float(row.get("last_used") or 0)
            if created <= 0:
                # Saved before the learning loop: stamp once, keep it active.
                row["created_at"] = row["last_used"] = now
                created = used = now
                touched = True
            last = used or created
            if now - last >= personal_guidance.ARCHIVE_AFTER_DAYS * 86400:
                row["archived_at"] = now
                archive.append(row)
            else:
                keep.append((row, last))
        if len(keep) > personal_guidance.ACTIVE_CAP:
            keep.sort(key=lambda item: item[1])
            for row, _ in keep[: len(keep) - personal_guidance.ACTIVE_CAP]:
                row["archived_at"] = now
                archive.append(row)
            keep = keep[len(keep) - personal_guidance.ACTIVE_CAP:]
        if touched:
            for row, _ in keep:
                insight_data.put("playbooks", row, row["id"])
        if not archive:
            return
        _file_archive(archive)
        for row in archive:
            insight_data.put("playbooks", None, row["id"])


def _apply_proposal(proposal: dict, *, source: str, ref: str, task: str, fingerprint: str) -> None:
    if _write_approval():
        _file_skill_card(proposal, source=source, ref=ref, task=task, fingerprint=fingerprint)
    else:
        _auto_save_skill(proposal, source=source, ref=ref, task=task)
    try:
        run_curator()
    except Exception:
        logger.debug("Playbook maintenance skipped", exc_info=True)


def _detect_correction(user_prompt: str) -> str | None:
    """The claim inside a correction, or None when no marker fired."""
    for pattern in _MARKERS:
        match = pattern.search(user_prompt)
        if match:
            text = user_prompt[match.end():]
            previous = None
            while previous != text:
                previous = text
                text = _FRAMING_RE.sub("", text).strip()
            return text.strip(" ,;:-")
    return None


def _classify_style(text: str) -> str | None:
    if _QUIET_SOURCES_RE.search(text):
        return "quiet_sources"
    if _SHORT_RE.search(text):
        return "short"
    if _DETAIL_RE.search(text):
        return "detail"
    return None


def _style_known(kind: str) -> bool:
    return any(row["kind"] == kind and row["trigger"].casefold() == "always"
               for row in personal_guidance.corrections())


def _file_style_card(kind: str, user_prompt: str, fingerprint: str) -> None:
    if not personal_guidance.available():
        return
    if _style_known(kind):
        return  # The preference is already saved; a second card is noise.
    _file_card(
        kind="guidance_proposal",
        title="Save this response preference?",
        body=f"{personal_guidance.STYLES[kind]}\n\nYou said: \"{user_prompt[:400]}\"",
        evidence=[{"source": "conversation", "ref": fingerprint[:16], "detail": user_prompt[:300]}],
        actions=[
            {"type": "save_correction", "trigger": "always", "kind": kind,
             "target": "", "room": "", "channel": "all"},
            {"type": "read_aloud"},
            {"type": "dismiss"},
        ],
        fingerprint=fingerprint,
    )


def _fact_known(text: str) -> bool:
    try:
        from tools.notes import list_facts

        fact_suggestions.check_saved(text, [row["text"] for row in list_facts()])
    except ValueError:
        return True  # A similar or conflicting fact is already saved.
    except Exception:
        return False  # Notes unreadable: still propose; approval rechecks.
    return False


def _capture_correction(user_prompt: str) -> None:
    content = _detect_correction(user_prompt)
    if content is None:
        return
    fingerprint = notifications.fingerprint_of("correction", user_prompt[:300])
    style_kind = _classify_style(content) or _classify_style(user_prompt)
    if style_kind is not None:
        _file_style_card(style_kind, user_prompt, fingerprint)
        return
    if fact_suggestions.valid_text(content) and not _fact_known(content):
        _file_card(
            kind="fact_suggestion",
            title="Remember this correction?",
            body=content,
            evidence=[{"source": "conversation", "ref": fingerprint[:16], "detail": user_prompt[:300]}],
            actions=[{"type": "remember_fact", "fact": content}, {"type": "read_aloud"}, {"type": "dismiss"}],
            fingerprint=fingerprint,
        )


def _queue_skill(host, *, input_text: str, key: str, version: str, source: str,
                 ref: str, task: str, fingerprint: str) -> None:
    if not personal_guidance.available():
        return
    idle = _idle_check(host)
    _PROPOSAL_QUEUE.submit(
        key, version,
        build=_build_skill(host, input_text, idle),
        apply=lambda proposal: _apply_proposal(
            proposal, source=source, ref=ref, task=task, fingerprint=fingerprint,
        ),
        is_idle=idle,
    )


def _patch_injected(injected, content: str) -> bool:
    """Record a correction on the playbooks that guided the turn (R10)."""
    patched = False
    for trigger in injected or []:
        try:
            if personal_guidance.append_correction(str(trigger), content):
                patched = True
        except Exception:
            logger.debug("Could not patch a playbook correction", exc_info=True)
    return patched


def _file_learned_fact_card(text: str, *, ref: str, detail: str) -> None:
    """Read-only record of an auto-saved fact (memory transparency)."""
    _file_card(
        kind="learned",
        title=f'Remembered: "{text[:100]}"',
        body=(
            f"{text}\n\nSaved automatically to your facts. Say \"forget the fact "
            f"about …\" to remove it, or manage it in the dashboard Facts list."
        ),
        evidence=[{"source": "conversation", "ref": ref, "detail": detail}],
        actions=[{"type": "read_aloud"}, {"type": "dismiss"}],
        fingerprint=notifications.fingerprint_of("learned", text),
        reject_duplicate=True,
    )


def _capture_correction(user_prompt: str, injected=None) -> None:
    content = _detect_correction(user_prompt)
    if content is None:
        return
    # A correction learned on a turn a playbook guided patches that playbook
    # first; the fact card is noise once the claim is recorded where it
    # will be reused. Response-preference corrections stay independent.
    captured = _patch_injected(injected, content) if injected else False
    fingerprint = notifications.fingerprint_of("correction", user_prompt[:300])
    style_kind = _classify_style(content) or _classify_style(user_prompt)
    if style_kind is not None:
        _file_style_card(style_kind, user_prompt, fingerprint)
        return
    if captured:
        return
    if not fact_suggestions.valid_text(content) or _fact_known(content):
        return
    # Memory smarts: the correction saves itself behind the auto-save gates
    # (sensitive/third-party filters, conflict check, daily cap) and the
    # inbox gets a read-only record instead of a question.
    saved = fact_suggestions.auto_save(content, source="conversation", ref=fingerprint[:16])
    if saved is not None:
        _file_learned_fact_card(saved, ref=fingerprint[:16], detail=user_prompt[:300])
        return
    # Any gate rejected it (opt-out, cap, sensitive claim): the reviewable
    # card is the fallback — exactly the old flow, a human still decides.
    _file_card(
        kind="fact_suggestion",
        title="Remember this correction?",
        body=content,
        evidence=[{"source": "conversation", "ref": fingerprint[:16], "detail": user_prompt[:300]}],
        actions=[{"type": "remember_fact", "fact": content}, {"type": "read_aloud"}, {"type": "dismiss"}],
        fingerprint=fingerprint,
    )


def capture_turn(host, user_prompt: str, spoken: str, *, trace=None, dispatches: int = 0,
                 injected_playbooks=None) -> None:
    """Best-effort learning proposals after a foreground turn. Never raises.

    Correction capture is a cheap regex on every turn; distillation only
    queues for multi-step turns and then runs on the idle gate, so an
    immediate follow-up question never competes with the proposal.
    ``injected_playbooks`` carries the triggers of playbooks that guided
    this turn so corrections can patch them in place.
    """
    if not user_prompt or not spoken:
        return
    try:
        _capture_correction(user_prompt, injected_playbooks)
    except Exception:
        logger.debug("Correction capture failed", exc_info=True)
    if dispatches >= 2:
        try:
            fingerprint = notifications.fingerprint_of("skill-turn", user_prompt[:200], spoken[:200])
            _queue_skill(
                host,
                input_text=_turn_input(user_prompt, spoken, trace),
                key="foreground",
                version=fingerprint,
                source="conversation",
                ref=fingerprint[:16],
                task=user_prompt,
                fingerprint=fingerprint,
            )
        except Exception:
            logger.debug("Could not queue a turn distillation", exc_info=True)


def queue_report_proposal(host, job) -> None:
    """Distil one completed Deep Think report into learned guidance.

    Best-effort and background-only: report delivery never depends on it.
    The distilled playbook is auto-saved behind the quality gates (or
    filed as a proposal card when ``learning.write_approval`` is on).
    """
    try:
        if job.status != JobStatus.READY:
            return
        task = str(getattr(job.snapshot, "task", "") or "").strip()
        summary = str(getattr(job, "summary", "") or "").strip()
        if not task and not summary:
            return  # Nothing to distil from an empty report.
        input_text = _report_input(job)
        _queue_skill(
            host,
            input_text=input_text,
            key=f"report-{job.id}",
            version=str(job.id),
            source="deep_think",
            ref=str(job.id),
            task=str(job.snapshot.task or ""),
            fingerprint=notifications.fingerprint_of("skill-report", str(job.id)),
        )
    except Exception:
        logger.debug("Could not queue a report distillation", exc_info=True)
