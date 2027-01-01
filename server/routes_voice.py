"""Voice ID wizard routes for the dashboard.

The wizard (see ``server/voice_id_wizard.py`` and ``static/js/voice-id.js``)
is bound to a profile (PIN) session and enrols **its own** voice only:

* ``POST   /me/voice-id/start``   — create/reuse the session's in-memory draft
* ``POST   /me/voice-id/sample``  — upload one prompt clip (quality-checked)
* ``POST   /me/voice-id/test``    — score the trial phrase against the draft
* ``POST   /me/voice-id/commit``  — fresh PIN confirmation, atomic save
* ``DELETE /me/voice-id``         — remove the stored reference and cached vector
* ``POST   /me/voice-id/cancel``  — drop the draft

Raw clips are decoded to 16 kHz PCM and kept in memory only; drafts are
purged on commit, cancel, lock, PIN reset and TTL expiry. The persisted
artefact is the reference embedding (owner-only JSON at
``data/people/<user_id>/voice.json``) plus model revision, preprocessing
version and quality metadata — never audio, transcripts or embeddings in
logs. Enrolment does not bump ``session_revision``, so the wizard cannot
log the person out mid-flow; the previous reference stays in place until a
replacement commits successfully.
"""

import logging
import os

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from core.voice_id import (
    MIN_SIMILARITY,
    MODEL_REVISIONS,
    PREPROCESS_VERSION,
    VoiceExtractor,
    VoiceIdentifier,
    load_reference,
    pcm_from_wav,
    save_reference,
)

from .household import household_enabled, people_dir
from .lifecycle import AppContext
from .profile_sessions import PROFILE_COOKIE, verify_session
from .profile_store import get_profile, update_profile, verify_pin
from .voice_id_wizard import (
    DRAFT_TTL_SECONDS,
    DRAFTS,
    MAX_CLIP_BYTES,
    MAX_CLIP_SECONDS,
    MAX_SAMPLE_ATTEMPTS,
    MIN_CLIP_SECONDS,
    build_reference,
    clip_metrics,
    clip_quality_reasons,
    close_match,
    consistency_weak_indices,
    draft_reference,
    prompts_for,
)

logger = logging.getLogger(__name__)

VOICE_REF_NAME = "voice.json"


def voice_ref_path(user_id: str) -> str:
    """The private voice-reference file for a profile (path as string)."""
    return str(people_dir() / user_id / VOICE_REF_NAME)


def _model_name() -> str:
    return os.environ.get("FULLOCH_VOICE_MODEL", "speechbrain").strip().lower() or "speechbrain"


class StartRequest(BaseModel):
    language: str = ""


class CommitRequest(BaseModel):
    pin: str = ""


def register_voice_routes(app: FastAPI, context: AppContext) -> None:
    """Register the /me/voice-id wizard routes."""

    # Lazy extractor/identifier; the heavy model loads on first use.
    state = {"extractor": None, "identifier": None, "loaded": False}

    def get_identifier() -> VoiceIdentifier:
        if state["extractor"] is None:
            state["extractor"] = VoiceExtractor(model_name=_model_name())
            state["identifier"] = VoiceIdentifier(state["extractor"])
        if not state["loaded"]:
            # Seed in-memory references from disk so post-restart recognition
            # (and close-match checks) work before anybody re-enrolls.
            from .profile_store import list_profiles

            for profile in list_profiles():
                ref = _load_for(profile.user_id)
                if ref is not None:
                    state["identifier"].enroll(ref)
            state["loaded"] = True
        return state["identifier"]

    def _load_for(user_id: str):
        return load_reference(people_dir() / user_id / VOICE_REF_NAME)

    def _require_household() -> None:
        if not household_enabled():
            raise HTTPException(
                status_code=409,
                detail="Voice ID requires household mode (household.enabled)",
            )

    def _me(request: Request):
        """The wizard is session-bound: a valid PIN session acting on itself."""
        session = verify_session(request.cookies.get(PROFILE_COOKIE, ""))
        if session is None:
            raise HTTPException(status_code=401, detail="profile sign-in required")
        profile = get_profile(session.user_id)
        if profile is None or not profile.enabled:
            raise HTTPException(status_code=401, detail="profile sign-in required")
        return session, profile

    def _draft_for(session, profile):
        draft = DRAFTS.get(session.session_id)
        if draft is None or draft.user_id != profile.user_id:
            raise HTTPException(status_code=409, detail="Start the Voice ID wizard first")
        return draft

    async def _decode_clip(file: UploadFile) -> np.ndarray:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Empty recording")
        if len(content) > MAX_CLIP_BYTES:
            raise HTTPException(status_code=413, detail="Recording too large")
        try:
            return pcm_from_wav(content)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    async def _embed(identifier: VoiceIdentifier, pcm: np.ndarray) -> np.ndarray:
        try:
            return await run_in_threadpool(identifier.extractor.extract, pcm)
        except RuntimeError as e:
            # Model missing/unloadable: tell the person, keep the profile usable.
            logger.warning("Voice model unavailable: %s", e)
            raise HTTPException(
                status_code=503,
                detail="Voice model unavailable on this server — contact the household operator.",
            ) from e

    @app.post("/me/voice-id/start")
    async def voice_id_start(request: Request, body: StartRequest) -> JSONResponse:
        """Begin (or resume) this session's enrolment draft."""
        _require_household()
        session, profile = _me(request)
        DRAFTS.purge_expired()
        draft = DRAFTS.start(session.session_id, profile.user_id)
        prompts = prompts_for(body.language)
        existing = _load_for(profile.user_id)
        stale = bool(existing is not None and (
            existing.is_stale() or existing.model_name != _model_name()
        ))
        return JSONResponse({
            "ok": True,
            "language": prompts["language"],
            "prompts": prompts["prompts"],
            "trial": prompts["trial"],
            "enrolled": existing is not None and not stale,
            "stale": stale,
            "clips_done": draft.accepted_count(),
            "limits": {
                "clip_seconds": [MIN_CLIP_SECONDS, MAX_CLIP_SECONDS],
                "clip_bytes": MAX_CLIP_BYTES,
                "attempts": MAX_SAMPLE_ATTEMPTS,
                "draft_ttl_seconds": DRAFT_TTL_SECONDS,
            },
        })

    @app.post("/me/voice-id/sample")
    async def voice_id_sample(
        request: Request,
        index: int = Form(...),
        file: UploadFile = File(...),  # noqa: B008 — FastAPI idiom
    ) -> JSONResponse:
        """Upload one prompt clip; quality-check, embed and remember it.

        Only the weak clip is re-asked: the response lists every index the
        person must record again (the uploaded one when it fails a gate or
        sounds inconsistent with the accepted set).
        """
        _require_household()
        session, profile = _me(request)
        draft = _draft_for(session, profile)
        if index not in (0, 1, 2):
            raise HTTPException(status_code=400, detail="index must be 0, 1 or 2")
        if draft.attempts >= DRAFTS.max_attempts:
            raise HTTPException(status_code=429, detail="Too many attempts — start over in a quieter room")

        pcm = await _decode_clip(file)
        draft.attempts += 1
        metrics = clip_metrics(pcm)
        reasons = clip_quality_reasons(metrics)

        if not reasons:
            identifier = get_identifier()
            embedding = await _embed(identifier, pcm)
            draft.clips[index] = pcm
            draft.embeddings[index] = embedding
            draft.quality[index] = metrics
            draft.touch()
            # Consistency across the accepted set; a new clip that sounds
            # unlike the rest is dropped and re-asked immediately.
            weak = consistency_weak_indices(draft)
            if index in weak:
                del draft.clips[index]
                del draft.embeddings[index]
                del draft.quality[index]
                reasons = ["inconsistent"]
            record_again = [i for i in weak if i != index]
        else:
            record_again = []

        return JSONResponse({
            "ok": True,
            "index": index,
            "accepted": not reasons,
            "reasons": reasons,
            "quality": metrics,
            "record_again": record_again,
            "accepted_count": draft.accepted_count(),
            "all_complete": draft.is_complete(),
            "attempts_left": max(0, DRAFTS.max_attempts - draft.attempts),
        })

    @app.post("/me/voice-id/test")
    async def voice_id_test(request: Request, file: UploadFile = File(...)) -> JSONResponse:  # noqa: B008
        """Score the trial phrase against the draft; never stored in the reference."""
        _require_household()
        session, profile = _me(request)
        draft = _draft_for(session, profile)
        if not draft.is_complete():
            raise HTTPException(status_code=409, detail="Record all three phrases first")

        pcm = await _decode_clip(file)
        identifier = get_identifier()
        trial_embedding = await _embed(identifier, pcm)
        own = draft_reference(draft)
        similarity = float(np.dot(trial_embedding, own))
        passed = similarity >= MIN_SIMILARITY
        close = close_match(
            trial_embedding, own, identifier.stored(), profile.user_id, identifier.extractor.model_name,
        )
        draft.trial = {"similarity": round(similarity, 4), "passed": passed, "close_match": close}
        draft.touch()
        logger.info(
            "Voice trial for user %s: similarity %.3f passed=%s", profile.user_id, similarity, passed,
        )
        return JSONResponse({"ok": True, "passed": passed, "similarity": round(similarity, 4), "close_match": close})

    @app.post("/me/voice-id/commit")
    async def voice_id_commit(request: Request, body: CommitRequest) -> JSONResponse:
        """Save the reference atomically after a fresh PIN confirmation."""
        _require_household()
        session, profile = _me(request)
        draft = _draft_for(session, profile)
        if not draft.is_complete():
            raise HTTPException(status_code=409, detail="Record all three phrases first")
        if not draft.trial or not draft.trial.get("passed"):
            raise HTTPException(status_code=409, detail="Complete the trial phrase first")
        if not verify_pin(profile.user_id, body.pin):
            raise HTTPException(status_code=403, detail="PIN confirmation failed")

        identifier = get_identifier()
        model_name = identifier.extractor.model_name
        reference = build_reference(
            draft,
            model_name=model_name,
            model_revision=MODEL_REVISIONS.get(model_name, ""),
            preprocess_version=PREPROCESS_VERSION,
        )
        path = people_dir() / profile.user_id / VOICE_REF_NAME
        try:
            await run_in_threadpool(save_reference, reference, path)
        except OSError as e:
            logger.exception("Could not store voice reference")
            raise HTTPException(status_code=500, detail="Could not store the voice reference") from e
        identifier.enroll(reference)
        # Enrolment state only — session_revision stays put.
        update_profile(profile.user_id, voice_ref=VOICE_REF_NAME)
        DRAFTS.purge_session(session.session_id)
        logger.info("Voice enrolled for user %s (model %s)", profile.user_id, model_name)
        return JSONResponse({
            "ok": True,
            "enrolled": True,
            "model": model_name,
            "quality": reference.quality,
        })

    @app.delete("/me/voice-id")
    def voice_id_delete(request: Request) -> JSONResponse:
        """Remove the stored reference and cached vectors immediately."""
        _require_household()
        session, profile = _me(request)
        DRAFTS.purge_session(session.session_id)
        identifier = get_identifier()
        identifier.unenroll(profile.user_id)
        path = people_dir() / profile.user_id / VOICE_REF_NAME
        try:
            path.unlink(missing_ok=True)
        except OSError as e:
            logger.warning("Could not remove voice reference %s: %s", path, e)
        update_profile(profile.user_id, voice_ref=None)
        logger.info("Voice enrollment deleted for user %s", profile.user_id)
        return JSONResponse({"ok": True})

    @app.post("/me/voice-id/cancel")
    def voice_id_cancel(request: Request) -> JSONResponse:
        """Drop this session's in-progress draft; the stored reference (if any) stays."""
        _require_household()
        session, profile = _me(request)
        DRAFTS.purge_session(session.session_id)
        return JSONResponse({"ok": True})
