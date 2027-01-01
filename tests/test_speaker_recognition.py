"""Phase 5: household shared-microphone speaker recognition.

Recognition runs against a counting fake extractor — no model, no audio
files, no network. The suite covers:

* the dispatch loop's skip decisions (switch off, provisional, too-short
  audio, deterministic fast-path commands, personal browser mic carrying an
  unlocked PIN session),
* the turn worker binding identity before anything can touch a personal
  store, matching at most once per turn, and resetting afterwards,
* session-token precedence over matching,
* consent revocation and profile disable mid-match, plus timeouts and
  extractor errors degrading to a guest turn — never a failed or stalled one,
* per-satellite isolation across interleaved turns and queued
  conversation-mode replacements,
* the dashboard routes for the per-satellite switch and per-profile consent.
"""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

import server.household as household_mod
import server.profile_sessions as profile_sessions
import server.profile_store as profile_store
import server.routes_profile as routes_profile
import server.speaker_registry as speaker_registry
from core.audio import SAMPLE_RATE
from core.satellite import SatelliteSession
from core.satellite_context import current_user_identity
from core.tts_session import TtsSession
from core.voice_id import MODEL_REVISIONS, VoiceReference, save_reference
from server.dashboard import create_app
from server.lifecycle import READY, AppContext, Lifecycle
from server.profile_sessions import PROFILE_COOKIE

MIN_SECONDS = 1.5   # core.assistant.SPEAKER_PCM_MIN_SECONDS
MAX_SECONDS = 12.0  # core.assistant.SPEAKER_PCM_MAX_SECONDS


# -- fixtures and helpers -----------------------------------------------------


def _pcm(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def _unit(seed: int = 0, n: int = 16) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n).astype(np.float32)
    return v / np.linalg.norm(v)


def _orthogonal(n: int = 16) -> np.ndarray:
    """Unit vector orthogonal to the fake extractor's all-positive default."""
    v = np.zeros(n, dtype=np.float32)
    v[0], v[1] = 1.0, -1.0
    return v / np.linalg.norm(v)


def _neither(n: int = 16) -> np.ndarray:
    """Unit vector matching neither the fake embedding nor _orthogonal()."""
    v = np.zeros(n, dtype=np.float32)
    v[1], v[2] = 1.0, -1.0
    return v / np.linalg.norm(v)


class CountingExtractor:
    """Fake speaker model: counts extract() calls and records the PCM sizes."""

    def __init__(self):
        self.model_name = "speechbrain"
        self.calls = 0
        self.seen_sizes: list[int] = []
        self.embedding = np.ones(16, dtype=np.float32) / 4.0  # unit norm
        self.responses: list[np.ndarray] = []  # popped per call, when set
        self.delay = 0.0
        self.error: Exception | None = None
        self.on_extract = None  # runs inside extract(), for mid-match store edits

    def extract(self, pcm):
        self.calls += 1
        self.seen_sizes.append(int(pcm.size))
        if self.delay:
            time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        if self.on_extract is not None:
            self.on_extract()
        if self.responses:
            return self.responses.pop(0)
        return self.embedding.copy()


def _enroll(env, user_id, embedding=None, model_revision=None):
    """Write the reference file and mark it on the profile, like the wizard."""
    save_reference(
        VoiceReference(
            user_id=user_id,
            embedding=embedding if embedding is not None else _unit(),
            model_name="speechbrain",
            created_at="2026-01-01T00:00:00Z",
            model_revision=(
                MODEL_REVISIONS["speechbrain"] if model_revision is None else model_revision
            ),
        ),
        env.people / user_id / "voice.json",
    )
    profile_store.update_profile(user_id, voice_ref="voice.json",
                                 path=str(env.profiles_path))


def _consent(env, user_id, enabled=True):
    profile_store.update_profile(user_id, allow_shared_mic=enabled,
                                 path=str(env.profiles_path))


@pytest.fixture
def household(tmp_path, monkeypatch):
    """Household mode on; Alice and Bob profiles; temp stores; registry reset."""
    config = tmp_path / "config.yml"
    config.write_text("general: {}\nhousehold:\n  enabled: true\n")
    monkeypatch.setenv("FULLOCH_CONFIG_PATH", str(config))
    monkeypatch.setenv(
        "FULLOCH_CONVERSATION_DB", str(tmp_path / "conversations.sqlite3")
    )

    people = tmp_path / "people"
    profiles_path = tmp_path / "profiles.json"
    sessions_path = tmp_path / "profile_sessions.json"

    real_get_profile = profile_store.get_profile
    real_list_profiles = profile_store.list_profiles
    real_update_profile = profile_store.update_profile
    real_verify_session = profile_sessions.verify_session
    real_create_session = profile_sessions.create_session

    monkeypatch.setattr(household_mod, "PEOPLE_DIR", people)
    monkeypatch.setattr(
        profile_store, "get_profile",
        lambda user_id, path=None: real_get_profile(user_id, path=str(profiles_path)),
    )
    monkeypatch.setattr(
        profile_store, "list_profiles",
        lambda path=None: real_list_profiles(str(profiles_path)),
    )
    monkeypatch.setattr(
        profile_store, "update_profile",
        lambda user_id, path=None, **kw: real_update_profile(
            user_id, path=str(profiles_path), **kw
        ),
    )
    monkeypatch.setattr(
        profile_sessions, "verify_session",
        lambda sid, path=None: real_verify_session(sid, path=str(sessions_path)),
    )
    # routes_profile bound these names at import time.
    monkeypatch.setattr(
        routes_profile, "verify_session",
        lambda sid, path=None: real_verify_session(sid, path=str(sessions_path)),
    )
    monkeypatch.setattr(
        routes_profile, "update_profile",
        lambda user_id, path=None, **kw: real_update_profile(
            user_id, path=str(profiles_path), **kw
        ),
    )
    monkeypatch.setattr(
        routes_profile, "get_profile",
        lambda user_id, path=None: real_get_profile(user_id, path=str(profiles_path)),
    )
    monkeypatch.setattr(
        routes_profile, "list_profiles",
        lambda path=None: real_list_profiles(str(profiles_path)),
    )

    alice = profile_store.create_profile("Alice", "111111", path=str(profiles_path))
    bob = profile_store.create_profile("Bob", "222222", path=str(profiles_path))
    alice_sid = real_create_session(alice.user_id, path=str(sessions_path))
    bob_sid = real_create_session(bob.user_id, path=str(sessions_path))

    speaker_registry.reset_registry()
    try:
        yield SimpleNamespace(
            people=people, profiles_path=profiles_path, sessions_path=sessions_path,
            config=config, alice=alice, bob=bob,
            alice_sid=alice_sid, bob_sid=bob_sid,
        )
    finally:
        speaker_registry.reset_registry()


@pytest.fixture
def fake_model(monkeypatch, household):
    """Install the counting extractor into the registry's lazy loader."""
    extractor = CountingExtractor()
    loads: list[str] = []

    def _factory(model_name):
        loads.append(model_name)
        return extractor

    monkeypatch.setattr(speaker_registry, "VoiceExtractor", _factory)
    return SimpleNamespace(extractor=extractor, loads=loads, household=household)


def _make_assistant():
    with patch("core.assistant.AudioCapture") as mock_ac:
        mock_ac.return_value = MagicMock()
        from core.assistant import Assistant

        instance = Assistant(wakeword="atticus", barge_in="wakeword")
    # Model resolution never runs under the AudioCapture patch; _run_turn
    # still reads the backend name, so give it the neutral default.
    instance._tts_backend = ""
    return instance


@pytest.fixture
def assistant():
    a = _make_assistant()
    a.satellites["sat-a"] = SatelliteSession(id="sat-a")
    return a


def _bind(assistant, sat, pcm):
    """Call _bind_voice_identity and always reset the contextvar afterwards."""
    token = assistant._bind_voice_identity(sat, pcm)
    try:
        return current_user_identity.get()
    finally:
        if token is not None:
            current_user_identity.reset(token)


@pytest.fixture
def turn_stubs(assistant):
    """Stub the turn worker's heavy seams; record the identity it observes.

    ``seen["identities"]`` collects the bound identity inside the simulated
    tool loop/retries, ``seen["events"]`` the turn events, and
    ``seen["chat_bound"]`` proves the identity existed before chat pinning.
    """
    seen: dict = {"identities": [], "events": [], "chat_bound": [], "prompts": []}

    def _who():
        identity = current_user_identity.get()
        return None if identity is None else identity.user_id

    def fake_handler(prompt, *, session=None, source=None, on_slm_start=None,
                     stats=None, satellite_id=None, user_event_ts=None):
        # Simulate a tool loop / retry: the binding must stay stable.
        for _ in range(3):
            seen["identities"].append(_who())
        seen["prompts"].append(prompt)
        return ""  # empty answer skips TTS entirely

    assistant._handle_wakeword = fake_handler
    assistant._queue_idle_history_summary = lambda *_a, **kw: None
    assistant._prepare_delivery_request = lambda prompt, sat_: prompt
    assistant._maybe_reset_session = lambda satellite_id=None: False
    assistant._bind_chat_turn = lambda: (seen["chat_bound"].append(_who()), None)[1]

    def fake_emit(kind, text, source, **kw):
        seen["events"].append((kind, _who()))
        return 1.0

    assistant._emit_turn_event = fake_emit
    return seen


def _run_turn_direct(assistant, prompt, satellite_id, pcm):
    session = TtsSession()
    assistant._run_turn(prompt, session, satellite_id, None, None, None,
                        speaker_pcm=pcm)
    return session


# -- identity binding ----------------------------------------------------------


def test_session_token_binds_identity_without_matching(fake_model, assistant):
    """A personal browser mic with an unlocked PIN session never matches."""
    env = fake_model.household
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True
    sat.profile_session_token = env.alice_sid

    identity = _bind(assistant, sat, _pcm(3.0))

    assert identity is not None
    assert identity.user_id == env.alice.user_id
    assert identity.source == "pin"
    assert fake_model.extractor.calls == 0
    assert fake_model.loads == []  # the model is never even constructed


def test_unknown_session_falls_through_to_matching(fake_model, assistant):
    env = fake_model.household
    _consent(env, env.alice.user_id)
    _enroll(env, env.alice.user_id, embedding=fake_model.extractor.embedding)
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True
    sat.profile_session_token = "not-a-valid-session"

    identity = _bind(assistant, sat, _pcm(3.0))

    assert identity is not None
    assert identity.user_id == env.alice.user_id
    assert identity.source == "voice"
    assert fake_model.extractor.calls == 1


def test_unmatched_speaker_stays_guest(fake_model, assistant):
    env = fake_model.household
    _consent(env, env.alice.user_id)
    _enroll(env, env.alice.user_id, embedding=_orthogonal())  # scores ~0
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True

    identity = _bind(assistant, sat, _pcm(3.0))

    assert identity is None
    assert current_user_identity.get() is None
    assert fake_model.extractor.calls == 1


def test_no_enrolments_never_loads_model(fake_model, assistant):
    """Nobody consented+enrolled: the registry answers from the store alone."""
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True

    identity = _bind(assistant, sat, _pcm(3.0))

    assert identity is None
    assert fake_model.loads == []
    assert fake_model.extractor.calls == 0


def test_consent_revoked_mid_match_excludes(fake_model, assistant):
    """Consent pulled while the match runs excludes the person from this turn."""
    env = fake_model.household
    _consent(env, env.alice.user_id)
    _enroll(env, env.alice.user_id, embedding=fake_model.extractor.embedding)

    def revoke():
        _consent(env, env.alice.user_id, enabled=False)

    fake_model.extractor.on_extract = revoke
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True

    identity = _bind(assistant, sat, _pcm(3.0))

    assert identity is None
    assert fake_model.extractor.calls == 1  # matched, then re-checked and dropped


def test_profile_disabled_mid_match_stays_guest(fake_model, assistant):
    env = fake_model.household
    _consent(env, env.alice.user_id)
    _enroll(env, env.alice.user_id, embedding=fake_model.extractor.embedding)

    def disable():
        profile_store.update_profile(env.alice.user_id, enabled=False,
                                     path=str(env.profiles_path))

    fake_model.extractor.on_extract = disable
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True

    identity = _bind(assistant, sat, _pcm(3.0))

    assert identity is None
    assert fake_model.extractor.calls == 1


def test_slow_match_times_out_and_drops_late_result(fake_model, assistant, monkeypatch):
    """A cold model or stuck scoring degrades to guest — never a stalled turn."""
    import core.assistant as assistant_mod

    monkeypatch.setattr(assistant_mod, "SPEAKER_IDENTIFY_TIMEOUT_S", 0.05)
    env = fake_model.household
    _consent(env, env.alice.user_id)
    _enroll(env, env.alice.user_id, embedding=fake_model.extractor.embedding)
    fake_model.extractor.delay = 1.0  # would finish long after the bound

    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True
    started = time.monotonic()
    identity = _bind(assistant, sat, _pcm(3.0))
    elapsed = time.monotonic() - started

    assert identity is None
    assert elapsed < 0.5  # joined under the bound; the late result is dropped
    assert fake_model.extractor.calls == 1


def test_match_error_degrades_to_guest(fake_model, assistant):
    env = fake_model.household
    _consent(env, env.alice.user_id)
    _enroll(env, env.alice.user_id, embedding=fake_model.extractor.embedding)
    fake_model.extractor.error = RuntimeError("model blew up")
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True

    assert _bind(assistant, sat, _pcm(3.0)) is None


def test_household_off_never_matches(tmp_path, monkeypatch, assistant):
    config = tmp_path / "config.yml"
    config.write_text("general: {}\n")
    monkeypatch.setenv("FULLOCH_CONFIG_PATH", str(config))

    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True
    sat.profile_session_token = "anything"

    assert assistant._bind_voice_identity(sat, _pcm(3.0)) is None
    assert current_user_identity.get() is None


# -- dispatch-time PCM snapshot -------------------------------------------------


def test_snapshot_requires_the_switch(assistant, monkeypatch):
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = False
    calls = []
    monkeypatch.setattr(assistant, "_fastpath_catch", lambda s, t: calls.append(t))

    assert assistant._speaker_snapshot_for_dispatch(
        sat, _pcm(3.0), "hello there", provisional=False
    ) is None
    assert calls == []  # no matcher work at all when the switch is off


def test_snapshot_skips_provisional_and_short_audio(assistant, monkeypatch):
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True
    calls = []
    monkeypatch.setattr(assistant, "_fastpath_catch", lambda s, t: calls.append(t))

    assert assistant._speaker_snapshot_for_dispatch(
        sat, _pcm(3.0), "hello", provisional=True
    ) is None
    assert assistant._speaker_snapshot_for_dispatch(
        sat, _pcm(MIN_SECONDS - 0.5), "hello", provisional=False
    ) is None
    assert calls == []  # both skipped before any matching


def test_snapshot_truncates_long_clips(assistant, monkeypatch):
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True
    monkeypatch.setattr(assistant, "_fastpath_catch", lambda s, t: t)

    snap = assistant._speaker_snapshot_for_dispatch(
        sat, _pcm(30.0), "hello", provisional=False
    )

    assert snap is not None
    assert snap.size == int(MAX_SECONDS * SAMPLE_RATE)


def test_snapshot_skips_deterministic_commands(assistant, monkeypatch):
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True
    monkeypatch.setattr(
        assistant, "_fastpath_catch",
        lambda s, t: {"actions": [{"intent": "turn_on"}]},
    )

    assert assistant._speaker_snapshot_for_dispatch(
        sat, _pcm(3.0), "turn on the lights", provisional=False,
        caught={"actions": [{"intent": "turn_on"}]},
    ) is None


def test_snapshot_is_an_independent_copy(assistant, monkeypatch):
    """The shared ASR buffer is overwritten by the next result; the snapshot
    must survive that — it is a copy, not a view."""
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True
    monkeypatch.setattr(assistant, "_fastpath_catch", lambda s, t: t)
    source = _pcm(3.0)

    snap = assistant._speaker_snapshot_for_dispatch(
        sat, source, "hello", provisional=False
    )

    assert snap is not None
    assert snap is not source
    source[:] = 1.0  # simulate the next ASR result overwriting the buffer
    assert not np.any(snap)


def test_snapshot_reads_live_result_pcm(assistant, monkeypatch):
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True
    monkeypatch.setattr(assistant, "_fastpath_catch", lambda s, t: t)
    live = SimpleNamespace(pcm=_pcm(2.5))

    snap = assistant._speaker_snapshot_for_dispatch(
        sat, live, "hello", provisional=False
    )

    assert snap is not None
    assert snap.size == int(2.5 * SAMPLE_RATE)


def test_snapshot_missing_or_empty_audio(assistant):
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True

    assert assistant._speaker_snapshot_for_dispatch(
        sat, None, "hello", provisional=False
    ) is None
    assert assistant._speaker_snapshot_for_dispatch(
        sat, np.zeros(0, dtype=np.float32), "hello", provisional=False
    ) is None


# -- turn worker binding ---------------------------------------------------------


def test_turn_binds_once_before_anything_personal(fake_model, assistant, turn_stubs):
    """One match per turn, visible to every personal-store seam, reset after."""
    env = fake_model.household
    _consent(env, env.alice.user_id)
    _enroll(env, env.alice.user_id, embedding=fake_model.extractor.embedding)
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True

    _run_turn_direct(assistant, "what is on my calendar", "sat-a", _pcm(3.0))

    assert fake_model.extractor.calls == 1  # tool loops reuse the binding
    assert turn_stubs["identities"] == [env.alice.user_id] * 3
    assert ("user", env.alice.user_id) in turn_stubs["events"]
    # The identity was bound before chat pinning ran.
    assert turn_stubs["chat_bound"] == [env.alice.user_id]
    # Reset on the worker thread; the caller's context is clean.
    assert current_user_identity.get() is None


def test_guest_turn_binds_nothing(fake_model, assistant, turn_stubs):
    env = fake_model.household
    _consent(env, env.alice.user_id)
    _enroll(env, env.alice.user_id, embedding=_orthogonal())
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True

    _run_turn_direct(assistant, "who am i", "sat-a", _pcm(3.0))

    assert fake_model.extractor.calls == 1
    assert turn_stubs["identities"] == [None] * 3
    assert current_user_identity.get() is None


def test_feature_off_costs_nothing(fake_model, assistant, turn_stubs):
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = False

    _run_turn_direct(assistant, "hello", "sat-a", _pcm(3.0))

    assert fake_model.loads == []
    assert fake_model.extractor.calls == 0
    assert turn_stubs["identities"] == [None] * 3


def test_cancelled_turn_never_matches(fake_model, assistant, turn_stubs):
    """A barge-in-cancelled stale turn is dropped before recognition."""
    env = fake_model.household
    _consent(env, env.alice.user_id)
    _enroll(env, env.alice.user_id, embedding=fake_model.extractor.embedding)
    sat = assistant.satellites["sat-a"]
    sat.recognise_speakers = True

    session = TtsSession()
    session.stop()
    assistant._run_turn("stale transcript", session, "sat-a", None, None, None,
                        speaker_pcm=_pcm(3.0))

    assert fake_model.extractor.calls == 0
    assert fake_model.loads == []


def test_interleaved_satellites_resolve_independently(
    fake_model, assistant, turn_stubs
):
    """Two satellites, alternating turns: each resolves on its own audio."""
    env = fake_model.household
    _consent(env, env.alice.user_id)
    _consent(env, env.bob.user_id)
    _enroll(env, env.alice.user_id, embedding=fake_model.extractor.embedding)
    _enroll(env, env.bob.user_id, embedding=_orthogonal())  # scores ~0

    sat_a = SatelliteSession(id="sat-a", recognise_speakers=True)
    sat_b = SatelliteSession(id="sat-b", recognise_speakers=True)
    assistant.satellites["sat-a"] = sat_a
    assistant.satellites["sat-b"] = sat_b

    # Per-turn query embeddings: alice's voice, a stranger's voice (matches
    # neither enrolled reference), alice's voice again — each satellite
    # resolves on its own audio, not the other's.
    fake_model.extractor.responses = [
        fake_model.extractor.embedding, _neither(), fake_model.extractor.embedding,
    ]
    _run_turn_direct(assistant, "question one", "sat-a", _pcm(3.0))
    _run_turn_direct(assistant, "question two", "sat-b", _pcm(3.2))
    _run_turn_direct(assistant, "question three", "sat-a", _pcm(2.8))

    assert fake_model.extractor.calls == 3
    assert fake_model.extractor.seen_sizes == [
        int(3.0 * SAMPLE_RATE), int(3.2 * SAMPLE_RATE), int(2.8 * SAMPLE_RATE),
    ]
    # Each turn's simulated tool loop sees its own stable binding.
    assert turn_stubs["identities"] == (
        [env.alice.user_id] * 3 + [None] * 3 + [env.alice.user_id] * 3
    )


# -- registry store view ---------------------------------------------------------


def test_registry_excludes_revoked_consent_immediately(fake_model):
    env = fake_model.household
    _consent(env, env.alice.user_id)
    _enroll(env, env.alice.user_id, embedding=fake_model.extractor.embedding)

    registry = speaker_registry.get_registry()
    assert registry.identifiable()
    assert registry.identify(_pcm(3.0))[0] == env.alice.user_id

    _consent(env, env.alice.user_id, enabled=False)
    assert not registry.identifiable()
    assert registry.identify(_pcm(3.0)) is None


def test_registry_excludes_disabled_and_stale_references(fake_model):
    env = fake_model.household
    _consent(env, env.alice.user_id)
    _consent(env, env.bob.user_id)
    _enroll(env, env.alice.user_id, embedding=fake_model.extractor.embedding)
    _enroll(env, env.bob.user_id, embedding=fake_model.extractor.embedding,
            model_revision="deadbeef")  # stale: must never match

    registry = speaker_registry.get_registry()
    assert registry.identifiable()
    # Bob's stale reference is filtered before any extraction: no model call.
    assert registry.identify(_pcm(3.0)) == (env.alice.user_id,
                                            pytest.approx(1.0, abs=1e-5))
    assert fake_model.extractor.calls == 1

    profile_store.update_profile(env.alice.user_id, enabled=False,
                                 path=str(env.profiles_path))
    # The store-only pre-check still sees Bob's (unusable) flags — staleness
    # is filtered at match time, before any extraction.
    assert registry.identifiable()
    assert registry.identify(_pcm(3.0)) is None
    assert fake_model.extractor.calls == 1  # no second extraction


# -- dispatch-loop integration ----------------------------------------------------


@pytest.fixture
def dispatch_assistant(fake_model, turn_stubs, assistant):
    """The stubbed assistant wired to a real audio queue + ASR generator.

    Depends on ``turn_stubs`` (same instance) so the turn-worker seams stay
    stubbed; only the audio plumbing is swapped for the real thing.
    """
    from core.asr import stream_generator
    from core.audio import AudioCapture

    a = assistant
    a.audio_capture = AudioCapture(use_vad=False)
    a.asr_stream_generator = stream_generator
    # Conversation mode: free-form transcripts dispatch without a wakeword,
    # which is the shared-microphone scenario this suite exercises.
    a.satellites["sat-a"] = SatelliteSession(
        id="sat-a", recognise_speakers=True, conversation_mode=True
    )
    a.llm_enabled = False
    a.laya_enabled = False
    a._asr_verification_context = None
    # Free-form transcripts: nothing resolves on the deterministic fast path.
    a._fastpath_catch = lambda sat, prompt: prompt
    return a


def _drive(assistant, pcm, text, *, satellite_id="sat-a", capture_id=1):
    item = (pcm, 10.0, -20.0, False, satellite_id, None, False, False,
            None, None, False, None, capture_id)
    assistant.audio_capture._put_utterance(
        item, satellite_id=satellite_id, kind="final"
    )
    assistant.audio_capture.audio_queue.close()
    assistant.asr_pipe = lambda stream, **kw: ({"text": text} for _ in stream)
    assistant._run_transcriber_loop()


def _wait_for_turn(assistant, satellite_id="sat-a", timeout=5.0):
    sat = assistant.satellites[satellite_id]
    deadline = time.monotonic() + timeout
    while sat.turn_thread is None and time.monotonic() < deadline:
        time.sleep(0.01)
    if sat.turn_thread is not None:
        sat.turn_thread.join(timeout=timeout)
    return sat.turn_thread


def test_freeform_turn_recognises_through_the_loop(dispatch_assistant, fake_model, turn_stubs):
    env = fake_model.household
    _consent(env, env.alice.user_id)
    _enroll(env, env.alice.user_id, embedding=fake_model.extractor.embedding)

    _drive(dispatch_assistant, _pcm(3.0), "what can you do for me")
    turn = _wait_for_turn(dispatch_assistant)

    assert turn is not None and not turn.is_alive()
    assert fake_model.extractor.calls == 1
    assert turn_stubs["identities"] == [env.alice.user_id] * 3
    assert turn_stubs["prompts"] == ["what can you do for me"]


def test_personal_browser_mic_with_pin_skips_matching(dispatch_assistant, fake_model, turn_stubs):
    env = fake_model.household
    sat = dispatch_assistant.satellites["sat-a"]
    sat.profile_session_token = env.alice_sid

    _drive(dispatch_assistant, _pcm(3.0), "what can you do for me")
    turn = _wait_for_turn(dispatch_assistant)

    assert turn is not None and not turn.is_alive()
    assert fake_model.extractor.calls == 0
    assert fake_model.loads == []
    assert turn_stubs["identities"] == [env.alice.user_id] * 3


def test_feature_off_dispatch_is_free(dispatch_assistant, fake_model, turn_stubs):
    dispatch_assistant.satellites["sat-a"].recognise_speakers = False

    _drive(dispatch_assistant, _pcm(3.0), "what can you do for me")
    turn = _wait_for_turn(dispatch_assistant)

    assert turn is not None and not turn.is_alive()
    assert fake_model.loads == []
    assert fake_model.extractor.calls == 0
    assert turn_stubs["identities"] == [None] * 3


def test_deterministic_command_skips_recognition(dispatch_assistant, fake_model, turn_stubs, monkeypatch):
    """A resolved fast-path command executes without any speaker inference."""
    import core.assistant as assistant_mod

    env = fake_model.household
    _consent(env, env.alice.user_id)
    _enroll(env, env.alice.user_id, embedding=fake_model.extractor.embedding)
    monkeypatch.setattr(
        assistant_mod, "CONVERSATION_TURN_SETTLE_S", 0.05
    )
    dispatch_assistant._fastpath_catch = lambda sat, prompt: {
        "actions": [{"intent": "turn_on"}]
    }

    _drive(dispatch_assistant, _pcm(3.0), "turn on the kitchen lights")
    turn = _wait_for_turn(dispatch_assistant)

    assert turn is not None and not turn.is_alive()
    assert fake_model.extractor.calls == 0
    assert fake_model.loads == []
    assert turn_stubs["identities"] == [None] * 3


def test_queued_conversation_replacement_uses_latest_snapshot(
    dispatch_assistant, fake_model, turn_stubs, monkeypatch
):
    """Two utterances queue before the settle; only the latest dispatches,
    with its own dispatch-time PCM (the shared buffer moved on)."""
    import core.assistant as assistant_mod

    monkeypatch.setattr(assistant_mod, "CONVERSATION_TURN_SETTLE_S", 0.2)
    env = fake_model.household
    _consent(env, env.alice.user_id)
    _enroll(env, env.alice.user_id, embedding=fake_model.extractor.embedding)

    texts = iter(["first question", "second question"])
    pcm_a, pcm_b = _pcm(3.0), _pcm(2.0)
    item_a = (pcm_a, 10.0, -20.0, False, "sat-a", None, False, False,
              None, None, False, None, 1)
    item_b = (pcm_b, 10.0, -20.0, False, "sat-a", None, False, False,
              None, None, False, None, 2)
    assistant = dispatch_assistant
    assistant.audio_capture._put_utterance(item_a, satellite_id="sat-a", kind="final")
    assistant.audio_capture._put_utterance(item_b, satellite_id="sat-a", kind="final")
    assistant.audio_capture.audio_queue.close()
    assistant.asr_pipe = lambda stream, **kw: (
        {"text": next(texts)} for _ in stream
    )
    assistant._run_transcriber_loop()

    turn = _wait_for_turn(assistant)

    assert turn is not None and not turn.is_alive()
    assert fake_model.extractor.calls == 1  # only the surviving utterance
    assert fake_model.extractor.seen_sizes == [int(2.0 * SAMPLE_RATE)]
    assert turn_stubs["prompts"] == ["second question"]
    assert turn_stubs["identities"] == [env.alice.user_id] * 3


# -- dashboard routes --------------------------------------------------------------


class _AssistantStub:
    """Minimal assistant surface for the satellite-setting routes."""

    def __init__(self):
        self.satellites = {"sat-a": SimpleNamespace(recognise_speakers=False)}
        self.conversation_owner_id = None
        self.calls: list = []
        self._turn_listeners: list = []

    # create_app attaches the dashboard's turn listener to any assistant.
    def register_turn_listener(self, callback):
        self._turn_listeners.append(callback)

    def set_satellite_recognise_speakers(self, satellite_id, enabled):
        self.calls.append((satellite_id, enabled))
        self.satellites[satellite_id].recognise_speakers = bool(enabled)
        return True, "ok"


def _route_app(tmp_path, monkeypatch, household_on=True):
    config = tmp_path / "config.yml"
    config.write_text(
        "general: {}\n" + ("household:\n  enabled: true\n" if household_on else "")
    )
    monkeypatch.setenv("FULLOCH_CONFIG_PATH", str(config))
    monkeypatch.setenv(
        "FULLOCH_CONVERSATION_DB", str(tmp_path / "conversations.sqlite3")
    )
    stub = _AssistantStub()
    context = AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=stub, config_path=str(config)
    )
    return TestClient(create_app(context=context)), stub


def test_recognise_route_requires_household(tmp_path, monkeypatch):
    client, stub = _route_app(tmp_path, monkeypatch, household_on=False)

    r = client.post("/satellites/sat-a/recognise-speakers", json={"enabled": True})

    assert r.status_code == 409
    assert stub.calls == []


def test_recognise_route_toggles_the_satellite(tmp_path, monkeypatch):
    client, stub = _route_app(tmp_path, monkeypatch)

    r = client.post("/satellites/sat-a/recognise-speakers", json={"enabled": True})

    assert r.status_code == 200
    body = r.json()
    assert body["ok"] and body["recognise_speakers"] is True
    assert stub.calls == [("sat-a", True)]
    assert stub.satellites["sat-a"].recognise_speakers is True


def test_consent_route_round_trip(household):
    stub = _AssistantStub()
    context = AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=stub,
        config_path=str(household.config),
    )
    client = TestClient(create_app(context=context))
    alice_cookie = {PROFILE_COOKIE: household.alice_sid}

    # Not signed in as Alice -> refused.
    assert client.put(
        f"/profiles/{household.alice.user_id}/shared-mic-consent",
        json={"enabled": True},
    ).status_code == 401

    r = client.put(
        f"/profiles/{household.alice.user_id}/shared-mic-consent",
        json={"enabled": True},
        cookies=alice_cookie,
    )
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "allow_shared_mic": True}

    # /me and the management list both reflect the consent.
    me = client.get("/me", cookies=alice_cookie).json()
    assert me["profile"]["allow_shared_mic"] is True

    # Revoking does not sign anybody out — the session survives.
    r = client.put(
        f"/profiles/{household.alice.user_id}/shared-mic-consent",
        json={"enabled": False},
        cookies=alice_cookie,
    )
    assert r.status_code == 200
    me = client.get("/me", cookies=alice_cookie).json()
    assert me["profile"]["allow_shared_mic"] is False
    assert me["profile"]["user_id"] == household.alice.user_id


def test_consent_route_refuses_other_profiles(household):
    stub = _AssistantStub()
    context = AppContext(
        lifecycle=Lifecycle(phase=READY), assistant=stub,
        config_path=str(household.config),
    )
    client = TestClient(create_app(context=context))
    bob_cookie = {PROFILE_COOKIE: household.bob_sid}

    r = client.put(
        f"/profiles/{household.alice.user_id}/shared-mic-consent",
        json={"enabled": True},
        cookies=bob_cookie,
    )

    assert r.status_code == 401
