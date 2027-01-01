"""Pure-helper tests for the Voice ID wizard (server/voice_id_wizard.py).

Covers the localised prompt catalog, clip quality gates, consistency and
close-match logic, reference metadata, the in-memory draft store, the
stdlib-WAV decoder and reference file round-tripping. No models, no
network: everything here is deterministic arithmetic on numpy arrays.
"""

import io
import json
import wave

import numpy as np
import pytest

from core.voice_id import (
    MODEL_REVISIONS,
    PREPROCESS_VERSION,
    VoiceReference,
    load_reference,
    pcm_from_wav,
    save_reference,
)
from server.voice_id_wizard import (
    CONSISTENCY_COSINE,
    ENROL_PROMPTS,
    MAX_SAMPLE_ATTEMPTS,
    MIN_CLIP_SECONDS,
    PROMPT_TRANSLATIONS,
    TRIAL_PHRASE,
    Draft,
    DraftStore,
    build_reference,
    clip_metrics,
    clip_quality_reasons,
    close_match,
    consistency_weak_indices,
    draft_reference,
    prompts_for,
)


def _tone(freq: float, seconds: float = 3.0, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(16000 * seconds)) / 16000.0
    return (np.sin(2 * np.pi * freq * t) * amp).astype(np.float32)


def _unit(vec: np.ndarray) -> np.ndarray:
    return vec / np.linalg.norm(vec)


# --- Prompts ---------------------------------------------------------------


class TestPrompts:
    def test_english_default(self):
        out = prompts_for("")
        assert out["language"] == "en"
        assert out["prompts"] == list(ENROL_PROMPTS)
        assert out["trial"] == TRIAL_PHRASE

    def test_region_tags_normalise(self):
        for tag, base in (("pt-BR", "pt"), ("zh-CN", "zh"), ("de-CH", "de"), ("es-419", "es")):
            assert prompts_for(tag)["language"] == base

    def test_unknown_language_falls_back_to_english(self):
        out = prompts_for("qq-XX")
        assert out["language"] == "en"
        assert out["prompts"] == list(ENROL_PROMPTS)

    def test_every_catalog_entry_has_three_prompts_and_a_trial(self):
        from server.voice_id_wizard import PROMPT_TRANSLATIONS

        for lang, (prompts, trial) in PROMPT_TRANSLATIONS.items():
            assert len(prompts) == 3, lang
            assert trial and isinstance(trial, str), lang

    def test_trial_phrase_is_excluded_from_reference_prompts(self):
        # The plan: the trial phrase is scored but never enrolled.
        assert TRIAL_PHRASE not in ENROL_PROMPTS
        for prompts, _ in PROMPT_TRANSLATIONS.values():
            assert TRIAL_PHRASE not in prompts


# --- Clip quality ----------------------------------------------------------


class TestClipQuality:
    def test_empty_clip(self):
        m = clip_metrics(np.zeros(0, dtype=np.float32))
        assert m["duration_s"] == 0.0
        assert clip_quality_reasons(m) == ["too_short", "too_quiet"]

    def test_good_clip_passes_all_gates(self):
        m = clip_metrics(_tone(440.0, seconds=MIN_CLIP_SECONDS + 1))
        assert clip_quality_reasons(m) == []
        assert m["duration_s"] > MIN_CLIP_SECONDS
        assert m["rms"] > 0.0

    def test_too_short(self):
        m = clip_metrics(_tone(440.0, seconds=1.0))
        assert clip_quality_reasons(m) == ["too_short"]

    def test_too_long(self):
        m = clip_metrics(_tone(440.0, seconds=13.0))
        assert "too_long" in clip_quality_reasons(m)

    def test_too_quiet(self):
        m = clip_metrics(_tone(440.0, amp=0.0005))
        assert clip_quality_reasons(m) == ["too_quiet"]

    def test_clipped(self):
        t = np.arange(16000 * 3) / 16000.0
        loud = np.sign(np.sin(2 * np.pi * 440 * t)).astype(np.float32)  # square: hard clipping
        m = clip_metrics(loud)
        assert "clipped" in clip_quality_reasons(m)

    def test_reasons_combine(self):
        m = clip_metrics(np.zeros(16000, dtype=np.float32))  # 1 s of silence
        assert set(clip_quality_reasons(m)) == {"too_short", "too_quiet"}


# --- Consistency -----------------------------------------------------------


class TestConsistency:
    def _draft(self, embeddings):
        d = Draft(session_id="s", user_id="u", created_at=0.0, last_activity=0.0)
        d.embeddings = dict(embeddings)
        return d

    def test_fewer_than_two_clips_is_never_weak(self):
        assert consistency_weak_indices(self._draft({0: _unit(np.array([1.0, 0.0]))})) == []

    def test_consistent_set_has_no_weak_clips(self):
        base = _unit(np.array([1.0, 0.2]))
        d = self._draft({i: _unit(base + np.array([0.01 * i, 0.0])) for i in range(3)})
        assert consistency_weak_indices(d) == []

    def test_dissimilar_clip_is_flagged(self):
        d = self._draft({
            0: _unit(np.array([1.0, 0.0])),
            1: _unit(np.array([0.0, 1.0])),
            2: _unit(np.array([1.0, 0.05])),
        })
        # Clip 1 is orthogonal to the others; 0 and 2 match each other.
        assert consistency_weak_indices(d) == [1]

    def test_threshold_is_meaningful(self):
        assert 0.0 < CONSISTENCY_COSINE < 1.0


# --- Reference building ----------------------------------------------------


class TestBuildReference:
    def _draft(self):
        d = Draft(session_id="s", user_id="u1", created_at=0.0, last_activity=0.0)
        d.clips = {0: np.zeros(16), 1: np.zeros(16), 2: np.zeros(16)}
        d.embeddings = {
            0: _unit(np.array([1.0, 0.0])),
            1: _unit(np.array([0.9, 0.1])),
            2: _unit(np.array([0.8, 0.2])),
        }
        d.quality = {0: {"rms": 0.2}, 1: {"rms": 0.3}, 2: {"rms": 0.25}}
        d.trial = {"similarity": 0.88, "passed": True, "close_match": False}
        return d

    def test_metadata_is_recorded(self):
        ref = build_reference(self._draft(), model_name="speechbrain")
        assert ref.user_id == "u1"
        assert ref.model_name == "speechbrain"
        assert ref.model_revision == MODEL_REVISIONS["speechbrain"]
        assert ref.preprocess_version == PREPROCESS_VERSION
        assert ref.quality["trial_similarity"] == 0.88
        assert set(ref.quality["clips"]) == {"0", "1", "2"}
        assert ref.embedding.shape == (2,)
        assert abs(np.linalg.norm(ref.embedding) - 1.0) < 1e-6

    def test_embedding_is_mean_of_clips(self):
        ref = build_reference(self._draft(), model_name="speechbrain")
        assert np.allclose(ref.embedding, draft_reference(self._draft()))

    def test_no_audio_is_stored(self):
        ref = build_reference(self._draft(), model_name="speechbrain")
        data = ref.to_dict()
        # quality holds per-clip metrics only, never audio samples.
        for metrics in data["quality"]["clips"].values():
            assert all(isinstance(v, (int, float)) for v in metrics.values())
        assert "embedding" in data  # the vector is fine; raw PCM is not stored


# --- Close match -----------------------------------------------------------


class TestCloseMatch:
    def _ref(self, user_id, vec, model="speechbrain"):
        return VoiceReference(
            user_id=user_id, embedding=_unit(np.array(vec)),
            model_name=model, created_at="2026-01-01T00:00:00+00:00",
        )

    def test_no_other_references_never_flags(self):
        trial = _unit(np.array([1.0, 0.0]))
        draft_emb = _unit(np.array([1.0, 0.0]))
        assert close_match(trial, draft_emb, {}, "u1", "speechbrain") is False

    def test_similar_other_voice_flags(self):
        trial = _unit(np.array([1.0, 0.02]))
        draft_emb = _unit(np.array([1.0, 0.0]))
        others = {"u2": self._ref("u2", [1.0, 0.01])}
        assert close_match(trial, draft_emb, others, "u1", "speechbrain") is True

    def test_different_voice_does_not_flag(self):
        trial = _unit(np.array([1.0, 0.0]))
        draft_emb = _unit(np.array([1.0, 0.0]))
        others = {"u2": self._ref("u2", [0.0, 1.0])}
        assert close_match(trial, draft_emb, others, "u1", "speechbrain") is False

    def test_own_reference_is_ignored(self):
        trial = _unit(np.array([1.0, 0.0]))
        draft_emb = _unit(np.array([1.0, 0.0]))
        others = {"u1": self._ref("u1", [1.0, 0.0])}  # only the person themself
        assert close_match(trial, draft_emb, others, "u1", "speechbrain") is False

    def test_other_model_references_are_ignored(self):
        trial = _unit(np.array([1.0, 0.0]))
        draft_emb = _unit(np.array([1.0, 0.0]))
        others = {"u2": self._ref("u2", [1.0, 0.0], model="pyannote")}
        assert close_match(trial, draft_emb, others, "u1", "speechbrain") is False


# --- Draft store -----------------------------------------------------------


class TestDraftStore:
    def test_start_is_idempotent_for_same_user(self):
        store = DraftStore()
        d1 = store.start("s1", "u1")
        d2 = store.start("s1", "u1")
        assert d1 is d2
        assert store.get("s1") is d1

    def test_start_resets_when_user_changes(self):
        store = DraftStore()
        d1 = store.start("s1", "u1")
        d1.clips[0] = np.zeros(8)
        d2 = store.start("s1", "u2")  # different session user
        assert d2 is not d1
        assert d2.clips == {}

    def test_get_returns_none_for_unknown_session(self):
        assert DraftStore().get("nope") is None

    def test_purge_session(self):
        store = DraftStore()
        store.start("s1", "u1")
        assert store.purge_session("s1") is True
        assert store.purge_session("s1") is False
        assert store.get("s1") is None

    def test_purge_user_drops_all_sessions(self):
        store = DraftStore()
        store.start("s1", "u1")
        store.start("s2", "u1")
        store.start("s3", "u2")
        assert store.purge_user("u1") == 2
        assert store.get("s1") is None and store.get("s2") is None
        assert store.get("s3") is not None

    def test_ttl_expiry_purges_draft(self):
        store = DraftStore(ttl_seconds=60)
        store.start("s1", "u1")
        store.start("s2", "u2")
        # Age s1 past the TTL; s2 stays fresh.
        draft = store.get("s1")
        draft.last_activity -= 61
        assert store.purge_expired() == 1
        assert store.get("s1") is None
        assert store.get("s2") is not None

    def test_get_lazy_purges_expired(self):
        store = DraftStore(ttl_seconds=-1)  # everything is already expired
        store.start("s1", "u1")
        assert store.get("s1") is None

    def test_attempt_limit_constant(self):
        assert MAX_SAMPLE_ATTEMPTS >= len(ENROL_PROMPTS) + 1

    def test_draft_lifecycle_flags(self):
        d = Draft(session_id="s", user_id="u", created_at=0.0, last_activity=0.0)
        assert not d.is_complete() and d.accepted_count() == 0
        for i in range(3):
            d.clips[i] = np.zeros(16)
        assert d.accepted_count() == 3 and d.is_complete()


# --- WAV decoding ----------------------------------------------------------


def _wav_bytes(pcm: np.ndarray, sr: int, n_channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(n_channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.astype("<i2").tobytes())
    return buf.getvalue()


class TestPcmFromWav:
    def test_mono_16k_passthrough(self):
        pcm = _tone(440.0, seconds=1.0)
        out = pcm_from_wav(_wav_bytes(pcm * 32767, 16000))
        assert out.shape == pcm.shape
        assert np.allclose(out, pcm, atol=1e-3)

    def test_stereo_downmix(self):
        left = _tone(440.0, seconds=1.0)
        right = _tone(880.0, seconds=1.0)
        stereo = np.stack([left, right], axis=1)
        out = pcm_from_wav(_wav_bytes(stereo * 32767, 16000, n_channels=2))
        assert out.shape == left.shape
        assert np.allclose(out, (left + right) / 2, atol=1e-3)

    def test_resample_from_8k(self):
        # 8000 samples at 8 kHz = 1 s of audio; decoding resamples to 16 kHz.
        pcm = _tone(440.0, seconds=0.5)
        assert pcm.size == 8000
        out = pcm_from_wav(_wav_bytes(pcm * 32767, 8000))
        assert abs(out.size - 16000) <= 1

    def test_rejects_garbage(self):
        with pytest.raises(ValueError):
            pcm_from_wav(b"this is not a wav file")

    def test_rejects_8bit(self):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(1)
            w.setframerate(16000)
            w.writeframes(bytes(1600))
        with pytest.raises(ValueError):
            pcm_from_wav(buf.getvalue())

    def test_rejects_empty(self):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
        with pytest.raises(ValueError):
            pcm_from_wav(buf.getvalue())


# --- Reference persistence -------------------------------------------------


class TestReferencePersistence:
    def test_round_trip_with_permissions(self, tmp_path):
        ref = VoiceReference(
            user_id="u1", embedding=_unit(np.array([1.0, 2.0])),
            model_name="speechbrain", created_at="2026-01-01T00:00:00+00:00",
            model_revision=MODEL_REVISIONS["speechbrain"],
            preprocess_version=PREPROCESS_VERSION,
            quality={"trial_similarity": 0.9},
        )
        path = tmp_path / "voice.json"
        save_reference(ref, path)
        assert (path.stat().st_mode & 0o077) == 0  # owner-only
        loaded = load_reference(path)
        assert loaded.user_id == "u1"
        assert np.allclose(loaded.embedding, ref.embedding)
        assert loaded.model_revision == ref.model_revision
        assert loaded.quality == {"trial_similarity": 0.9}

    def test_legacy_file_without_metadata_loads(self, tmp_path):
        # A pre-Phase-4 reference: no model_revision/preprocess_version/quality.
        path = tmp_path / "voice.json"
        path.write_text(json.dumps({
            "user_id": "u1",
            "embedding": [1.0, 0.0],
            "model_name": "speechbrain",
            "created_at": "2025-01-01T00:00:00+00:00",
        }))
        ref = load_reference(path)
        assert ref is not None
        assert ref.model_revision == ""
        assert ref.preprocess_version == PREPROCESS_VERSION
        assert ref.quality == {}
        # Legacy references stay valid unless the pin actually moved.
        assert ref.is_stale() is False

    def test_stale_detection(self):
        base = {
            "user_id": "u1", "embedding": np.array([1.0, 0.0]),
            "model_name": "speechbrain", "created_at": "2026-01-01T00:00:00+00:00",
        }
        fresh = VoiceReference(**base, model_revision=MODEL_REVISIONS["speechbrain"])
        assert fresh.is_stale() is False
        moved = VoiceReference(**base, model_revision="0" * 40)
        assert moved.is_stale() is True
        old_pre = VoiceReference(**base, model_revision=MODEL_REVISIONS["speechbrain"], preprocess_version=0)
        assert old_pre.is_stale() is True

    def test_corrupt_file_returns_none(self, tmp_path):
        path = tmp_path / "voice.json"
        path.write_text("{not json")
        assert load_reference(path) is None

    def test_missing_file_returns_none(self, tmp_path):
        assert load_reference(tmp_path / "nope.json") is None
