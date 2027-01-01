"""Voice ID wizard route tests (/me/voice-id): session gate, draft limits,
quality gates, trial, PIN-confirmed commit, delete and leak-freedom.

The heavy speaker-embedding model is replaced by a deterministic fake so the
suite never downloads weights; the routes under test are the real ones. The
fake maps spectral band energy to a unit vector: sine tones in different
bands land in (near-)orthogonal vectors and tones in the same band land in
(near-)identical ones, which drives the quality, consistency, trial and
close-match logic deterministically.
"""

import io
import json
import logging
import time
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import server.profile_store as profile_store
import server.routes_voice as routes_voice
from server.profile_store import create_profile, get_profile, update_profile
from server.routes_voice import register_voice_routes
from server.voice_id_wizard import DraftStore

BANDS = ((200, 400), (400, 600), (600, 800), (800, 1000), (1000, 1200))


class FakeExtractor:
    """Deterministic band-energy embedding; see module docstring."""

    model_name = "fake"

    def __init__(self, model_name: str = "fake"):
        self.model_name = model_name

    def extract(self, pcm: np.ndarray) -> np.ndarray:
        if pcm.size == 0:
            return np.ones(len(BANDS) + 1)
        spec = np.abs(np.fft.rfft(pcm))
        freqs = np.fft.rfftfreq(pcm.size, d=1.0 / 16000)
        feats = np.array([spec[(freqs >= a) & (freqs < b)].sum() for a, b in BANDS])
        vec = np.append(feats, np.log1p(feats.sum()))
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec


def _wav(freq=500.0, seconds=3.0, amp=0.3, sr=16000, square=False) -> bytes:
    """A sine (or square) tone WAV the fake extractor can classify."""
    t = np.arange(int(sr * seconds)) / sr
    data = np.sign(np.sin(2 * np.pi * freq * t)) if square else np.sin(2 * np.pi * freq * t)
    pcm = (data * amp * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Wire the wizard routes onto a temp profiles store, people dir and flag."""
    profiles_path = tmp_path / "profiles.json"
    people = tmp_path / "people"
    state = {"household": True}

    real_list_profiles = profile_store.list_profiles

    def fake_get_profile(user_id, path=None):
        return get_profile(user_id, path=str(profiles_path))

    def fake_update_profile(user_id, **kwargs):
        kwargs.setdefault("path", str(profiles_path))
        return update_profile(user_id, **kwargs)

    def fake_list_profiles(path=None):
        return real_list_profiles(str(profiles_path))

    monkeypatch.setattr(routes_voice, "household_enabled", lambda *a, **k: state["household"])
    monkeypatch.setattr(routes_voice, "people_dir", lambda: people)
    monkeypatch.setattr(routes_voice, "get_profile", fake_get_profile)
    monkeypatch.setattr(routes_voice, "update_profile", fake_update_profile)
    monkeypatch.setattr(profile_store, "list_profiles", fake_list_profiles)
    monkeypatch.setattr(routes_voice, "VoiceExtractor", FakeExtractor)
    monkeypatch.setattr(routes_voice, "verify_pin", lambda uid, pin, path=None: pin == "123456")
    monkeypatch.setattr(routes_voice, "DRAFTS", DraftStore())
    # The fake model stands in for whatever FULLOCH_VOICE_MODEL selects.
    monkeypatch.setattr(routes_voice, "_model_name", lambda: "fake")
    monkeypatch.setattr(routes_voice, "MODEL_REVISIONS", {"fake": "rev-fake"})

    context = SimpleNamespace(dashboard_password_hash="hash", sessions={})
    app = FastAPI()
    register_voice_routes(app, context)
    return SimpleNamespace(
        client=TestClient(app),
        state=state,
        people=people,
        profiles_path=profiles_path,
        context=context,
        drafts=routes_voice.DRAFTS,
        profiles={},  # alias -> Profile (create_profile mints random user ids)
    )


def _profile(env, alias="alice", pin="123456"):
    prof = env.profiles.get(alias)
    if prof is None:
        name = {"alice": "Alice", "bob": "Bob"}[alias]
        prof = create_profile(name, pin, path=str(env.profiles_path))
        env.profiles[alias] = prof
    return prof


def _uid(env, alias):
    prof = env.profiles.get(alias)
    if prof is None:
        prof = _profile(env, alias)
    return prof.user_id


def _ref_path(env, alias):
    return env.people / _uid(env, alias) / "voice.json"


def _session(env, monkeypatch, alias, sid):
    """Pretend the cookie ``sid`` belongs to ``alias``'s PIN session."""
    from server.profile_sessions import ProfileSession

    session = ProfileSession(
        session_id=sid, user_id=_uid(env, alias),
        created_at=time.time(), last_used_at=time.time(),
    )
    monkeypatch.setattr(routes_voice, "verify_session", lambda s, path=None: session if s == sid else None)
    return {"fulloch_profile": sid}


def _start(env, cookies, language="en"):
    return env.client.post(
        "/me/voice-id/start",
        json={"language": language},
        cookies=cookies,
    )


def _sample(env, cookies, index, wav):
    return env.client.post(
        "/me/voice-id/sample",
        data={"index": str(index)},
        files={"file": (f"clip_{index}.wav", wav, "audio/wav")},
        cookies=cookies,
    )


def _test(env, cookies, wav):
    return env.client.post(
        "/me/voice-id/test",
        files={"file": ("trial.wav", wav, "audio/wav")},
        cookies=cookies,
    )


def _commit(env, cookies, pin="123456"):
    return env.client.post("/me/voice-id/commit", json={"pin": pin}, cookies=cookies)


def _run_wizard(env, monkeypatch, alias, sid="psid", freq=500.0, trial_freq=None, commit=True):
    """Start → 3 samples → trial → (commit); returns (cookies, trial JSON)."""
    _profile(env, alias)
    cookies = _session(env, monkeypatch, alias, sid)
    r = _start(env, cookies)
    assert r.status_code == 200, r.text
    for i in range(3):
        r = _sample(env, cookies, i, _wav(freq=freq + i * 10))
        assert r.status_code == 200 and r.json()["accepted"], r.text
    r = _test(env, cookies, _wav(freq=trial_freq or freq))
    assert r.status_code == 200, r.text
    trial = r.json()
    if commit:
        r = _commit(env, cookies)
        assert r.status_code == 200, r.text
    return cookies, trial


class TestSessionGate:
    def test_start_anonymous_401(self, env):
        _profile(env)
        assert _start(env, {}).status_code == 401

    def test_start_unknown_session_401(self, env, monkeypatch):
        _profile(env)
        monkeypatch.setattr(routes_voice, "verify_session", lambda s, path=None: None)
        assert _start(env, {"fulloch_profile": "nope"}).status_code == 401

    def test_household_gate(self, env):
        env.state["household"] = False
        _profile(env)
        assert _start(env, {}).status_code == 409
        assert env.client.post("/me/voice-id/cancel", cookies={}).status_code == 409
        assert env.client.delete("/me/voice-id", cookies={}).status_code == 409

    def test_sample_without_draft_409(self, env, monkeypatch):
        _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        r = _sample(env, cookies, 0, _wav())
        assert r.status_code == 409


class TestStart:
    def test_prompts_localised(self, env, monkeypatch):
        _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        body = _start(env, cookies, language="es-ES").json()
        assert body["language"] == "es"
        assert "ventana" in body["prompts"][0]
        assert body["trial"]
        assert body["limits"]["attempts"] >= 1

    def test_unknown_language_falls_back(self, env, monkeypatch):
        _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        body = _start(env, cookies, language="qq").json()
        assert body["language"] == "en"
        assert "breakfast" in body["prompts"][0]

    def test_start_reports_enrolled_then_stale(self, env, monkeypatch):
        _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        # Enrol through the wizard, then start again: enrolled, not stale.
        _run_wizard(env, monkeypatch, "alice")
        body = _start(env, cookies).json()
        assert body["enrolled"] is True and body["stale"] is False
        # A reference from a different model is stale, not "enrolled".
        path = _ref_path(env, "alice")
        data = json.loads(path.read_text())
        data["model_name"] = "pyannote"
        path.write_text(json.dumps(data))
        body = _start(env, cookies).json()
        assert body["stale"] is True and body["enrolled"] is False


class TestSample:
    def test_bad_index_400(self, env, monkeypatch):
        _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        _start(env, cookies)
        assert _sample(env, cookies, 3, _wav()).status_code == 400

    def test_not_a_wav_400(self, env, monkeypatch):
        _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        _start(env, cookies)
        assert _sample(env, cookies, 0, b"not audio at all").status_code == 400

    def test_too_large_413(self, env, monkeypatch):
        _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        _start(env, cookies)
        r = _sample(env, cookies, 0, b"\x00" * (5 * 1024 * 1024))
        assert r.status_code == 413

    def test_quality_gates(self, env, monkeypatch):
        _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        _start(env, cookies)
        # Quiet clip.
        r = _sample(env, cookies, 0, _wav(amp=0.0005)).json()
        assert r["accepted"] is False and "too_quiet" in r["reasons"]
        # Too short.
        r = _sample(env, cookies, 0, _wav(seconds=1.0)).json()
        assert r["accepted"] is False and "too_short" in r["reasons"]
        # Clipped.
        r = _sample(env, cookies, 0, _wav(amp=1.0, square=True)).json()
        assert r["accepted"] is False and "clipped" in r["reasons"]
        # Good clip is accepted and counted.
        r = _sample(env, cookies, 0, _wav()).json()
        assert r["accepted"] is True and r["accepted_count"] == 1

    def test_inconsistent_clip_dropped_and_reasked(self, env, monkeypatch):
        _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        _start(env, cookies)
        assert _sample(env, cookies, 0, _wav(freq=500.0)).json()["accepted"]
        assert _sample(env, cookies, 1, _wav(freq=520.0)).json()["accepted"]
        # A 900 Hz clip is a different "speaker" for the fake extractor.
        r = _sample(env, cookies, 2, _wav(freq=900.0)).json()
        assert r["accepted"] is False
        assert r["reasons"] == ["inconsistent"]
        assert r["accepted_count"] == 2  # the weak clip was not kept

    def test_attempt_limit_429(self, env, monkeypatch):
        _profile(env)
        env.drafts.max_attempts = 2
        cookies = _session(env, monkeypatch, "alice", "psid")
        _start(env, cookies)
        # Rejected clips still consume attempts.
        assert _sample(env, cookies, 0, _wav(amp=0.0005)).status_code == 200
        assert _sample(env, cookies, 0, _wav(amp=0.0005)).status_code == 200
        assert _sample(env, cookies, 0, _wav(amp=0.0005)).status_code == 429

    def test_model_unavailable_503(self, env, monkeypatch):
        class BrokenExtractor(FakeExtractor):
            def extract(self, pcm):
                raise RuntimeError("SpeechBrain not installed")

        monkeypatch.setattr(routes_voice, "VoiceExtractor", BrokenExtractor)
        _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        _start(env, cookies)
        r = _sample(env, cookies, 0, _wav())
        assert r.status_code == 503
        assert "Voice model unavailable" in r.json()["detail"]


class TestTrial:
    def test_requires_all_clips(self, env, monkeypatch):
        _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        _start(env, cookies)
        _sample(env, cookies, 0, _wav())
        assert _test(env, cookies, _wav()).status_code == 409

    def test_pass_and_fail(self, env, monkeypatch):
        _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        _start(env, cookies)
        for i in range(3):
            assert _sample(env, cookies, i, _wav(freq=500.0 + i)).json()["accepted"]
        # Same band → strong match.
        body = _test(env, cookies, _wav(freq=510.0)).json()
        assert body["passed"] is True and body["similarity"] > 0.9
        # Different band → no match.
        body = _test(env, cookies, _wav(freq=900.0)).json()
        assert body["passed"] is False

    def test_close_match_flagged_without_naming(self, env, monkeypatch):
        # Bob enrols first with a very similar voice (same fake band).
        _, bob_trial = _run_wizard(env, monkeypatch, "bob", sid="psid-bob", freq=505.0)
        assert bob_trial["passed"] is True
        # Alice enrols with the same band; her trial now sounds like Bob too.
        _, trial = _run_wizard(env, monkeypatch, "alice", freq=500.0)
        assert trial["passed"] is True
        assert trial["close_match"] is True
        # The response never names or identifies the other profile.
        assert "bob" not in str(trial).lower()
        assert "Bob" not in str(trial)


class TestCommit:
    def test_commit_saves_reference_atomically(self, env, monkeypatch):
        prof = _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        _start(env, cookies)
        for i in range(3):
            assert _sample(env, cookies, i, _wav(freq=500.0 + i)).json()["accepted"]
        assert _test(env, cookies, _wav(freq=505.0)).json()["passed"] is True

        before_rev = get_profile(prof.user_id, path=str(env.profiles_path)).session_revision
        r = _commit(env, cookies)
        assert r.status_code == 200, r.text

        stored = get_profile(prof.user_id, path=str(env.profiles_path))
        assert stored.voice_ref == "voice.json"
        assert stored.session_revision == before_rev  # enrolment never signs out
        ref_file = _ref_path(env, "alice")
        assert ref_file.exists()
        assert (ref_file.stat().st_mode & 0o077) == 0, "voice reference must be owner-only"

        data = json.loads(ref_file.read_text())
        assert data["model_revision"] == "rev-fake"  # pinned revision recorded
        assert data["preprocess_version"] == 1
        assert data["quality"]["trial_similarity"] is not None
        assert "clips" in data["quality"]
        # The draft is gone after a successful commit.
        assert env.drafts.get("psid") is None

    def test_commit_requires_trial(self, env, monkeypatch):
        _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        _start(env, cookies)
        for i in range(3):
            _sample(env, cookies, i, _wav())
        r = _commit(env, cookies)
        assert r.status_code == 409

    def test_commit_wrong_pin_403_and_no_save(self, env, monkeypatch):
        _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        _start(env, cookies)
        for i in range(3):
            _sample(env, cookies, i, _wav())
        _test(env, cookies, _wav())
        r = _commit(env, cookies, pin="000000")
        assert r.status_code == 403
        assert get_profile(_uid(env, "alice"), path=str(env.profiles_path)).voice_ref is None
        assert not _ref_path(env, "alice").exists()

    def test_replacement_keeps_old_reference_until_commit(self, env, monkeypatch):
        _profile(env)
        cookies, _ = _run_wizard(env, monkeypatch, "alice")
        old = _ref_path(env, "alice").read_bytes()
        # A second wizard run that never commits leaves the old reference.
        _start(env, cookies)
        for i in range(3):
            assert _sample(env, cookies, i, _wav(freq=700.0 + i)).json()["accepted"]
        assert _test(env, cookies, _wav(freq=700.0)).json()["passed"] is True
        assert _ref_path(env, "alice").read_bytes() == old


class TestDeleteAndCancel:
    def test_delete_removes_reference_and_cache(self, env, monkeypatch):
        _profile(env)
        cookies, _ = _run_wizard(env, monkeypatch, "alice")
        assert _ref_path(env, "alice").exists()
        r = env.client.delete("/me/voice-id", cookies=cookies)
        assert r.status_code == 200
        assert not _ref_path(env, "alice").exists()
        assert get_profile(_uid(env, "alice"), path=str(env.profiles_path)).voice_ref is None
        # The in-memory cache is purged too: a fresh start reports not enrolled.
        body = _start(env, cookies).json()
        assert body["enrolled"] is False

    def test_cancel_purges_draft(self, env, monkeypatch):
        _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        _start(env, cookies)
        _sample(env, cookies, 0, _wav())
        assert env.drafts.get("psid") is not None
        assert env.client.post("/me/voice-id/cancel", cookies=cookies).status_code == 200
        assert env.drafts.get("psid") is None
        # A later sample without start fails again.
        assert _sample(env, cookies, 1, _wav()).status_code == 409


class TestBackupExclusion:
    def test_setup_backup_never_includes_voice_references(self, tmp_path):
        from server.backups import _create_backup

        data_dir = tmp_path / "data"
        people = data_dir / "people" / "alice"
        people.mkdir(parents=True)
        (people / "voice.json").write_text('{"user_id": "alice", "embedding": [1.0]}')
        backup = _create_backup(data_dir)
        assert not (backup / "people").exists()
        assert list(backup.rglob("voice.json")) == []
        # The only dirs/files copied are the documented setup state.
        copied = {p.name for p in backup.iterdir()}
        assert "people" not in copied


class TestLeakFreedom:
    def test_logs_contain_no_audio_or_vectors(self, env, monkeypatch, caplog):
        _profile(env)
        cookies = _session(env, monkeypatch, "alice", "psid")
        with caplog.at_level(logging.DEBUG):
            _run_wizard(env, monkeypatch, "alice", commit=False)
            r = _commit(env, cookies)
            assert r.status_code == 200, r.text
        text = caplog.text
        assert "RIFF" not in text    # no WAV fragments
        assert "UklGR" not in text   # no base64-encoded audio
        assert "[[" not in text      # no numpy array reprs
