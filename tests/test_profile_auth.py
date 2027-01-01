"""Household authentication remediation checks.

Covers the live-trial blockers found by the pre-trial audit:

* the profile login cookie must actually survive the browser (``Secure`` on a
  plain-HTTP dashboard made every PIN login fail silently — the old tests
  injected cookies directly and never saw it),
* PIN guessing is throttled per (user, host) with escalating cooldowns,
* a PIN-only browser cannot reach installation configuration (``/config``,
  ``/mic``) — it may only touch its own personal surface,
* locking or switching a profile ends that person's Learn reservation and
  session, so a locked profile can no longer write practice turns.
"""

import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import server.profile_sessions as profile_sessions
import server.profile_store as profile_store
import server.routes_profile as routes_profile
from server.dashboard import create_app
from server.lifecycle import READY, AppContext, Lifecycle
from server.profile_sessions import PROFILE_COOKIE
from tools import notes, notes_root

TAB = {"X-Fulloch-Tab": "a" * 32}
OTHER_TAB = {"X-Fulloch-Tab": "b" * 32}
SETTINGS = {"primary": "en", "target": "de", "level": "beginner", "correction": "requested"}


class _StubIndex:
    """Fake semantic index: no model, no hits."""

    def search(self, query, k=3, *, file_filter=None):
        return []

    def search_documents(self, query, allowed_files=None, k=50, min_score=0.0):
        return []


class _LearnAssistant:
    """Stub assistant with just enough surface for /learn/start, /status and hooks."""

    def __init__(self):
        self.greeting_text = ""
        self._history = []
        self._turn_lock = threading.Lock()
        self._turn_arbiter = SimpleNamespace(owner=None)
        self._laya_context = None
        self._listeners = []
        self.conversation_owner_id = None
        self.satellites = {}
        self.llm_enabled = True
        self.slm_model = SimpleNamespace(_fulloch_remote=True, generate=lambda **kw: "{}")
        # /learn/start refuses without a live model; /status reads these.
        self.active_model = SimpleNamespace()
        self.audio_capture = SimpleNamespace(
            mic_globally_enabled=True, wakeword_metrics={}, asr_queue_metrics={},
        )
        self._last_turn_stats = None
        self.acquired = []
        self.released = []

    def register_turn_listener(self, fn):
        self._listeners.append(fn)

    def get_state(self):
        return "idle"

    def active_thinking_task(self, chat_id):
        return None

    def acquire_learning(self, session_id, tab):
        self.acquired.append((session_id, tab))
        return True

    def release_learning(self, session_id):
        self.released.append(session_id)

    def set_learning_phrases(self, session_id, phrases):
        pass


@pytest.fixture
def auth_env(tmp_path, monkeypatch):
    """Household mode on, Learn enabled, two profiles, temp stores."""
    config = tmp_path / "config.yml"
    config.write_text(
        "general: {}\n"
        "household:\n  enabled: true\n"
        "language_learning:\n  enabled: true\n"
    )
    monkeypatch.setenv("FULLOCH_CONFIG_PATH", str(config))

    import server.household as household_mod

    people = tmp_path / "people"
    profiles_path = tmp_path / "profiles.json"
    sessions_path = tmp_path / "profile_sessions.json"
    notes_global = tmp_path / "notes-global"
    notes_global.mkdir()

    real_get_profile = profile_store.get_profile
    real_verify_session = profile_sessions.verify_session
    real_list_profiles = profile_store.list_profiles
    real_verify_pin = profile_store.verify_pin
    real_update_profile = profile_store.update_profile
    real_create_session = profile_sessions.create_session
    real_revoke_session = profile_sessions.revoke_session
    real_revoke_all = profile_sessions.revoke_all_user_sessions

    monkeypatch.setattr(household_mod, "PEOPLE_DIR", people)
    monkeypatch.setattr(
        profile_store, "get_profile",
        lambda user_id, path=None: real_get_profile(user_id, path=str(profiles_path)),
    )
    monkeypatch.setattr(
        profile_sessions, "verify_session",
        lambda sid, path=None: real_verify_session(sid, path=str(sessions_path)),
    )
    monkeypatch.setattr(routes_profile, "list_profiles", lambda path=None: real_list_profiles(str(profiles_path)))
    monkeypatch.setattr(
        routes_profile, "get_profile",
        lambda user_id, path=None: real_get_profile(user_id, path=str(profiles_path)),
    )
    monkeypatch.setattr(
        routes_profile, "verify_pin",
        lambda user_id, pin, path=None: real_verify_pin(user_id, pin, path=str(profiles_path)),
    )
    monkeypatch.setattr(
        routes_profile, "update_profile",
        lambda user_id, **kw: real_update_profile(user_id, path=str(profiles_path), **kw),
    )
    monkeypatch.setattr(
        routes_profile, "create_session",
        lambda user_id, path=None, profile_revision=0: real_create_session(
            user_id, path=str(sessions_path), profile_revision=profile_revision,
        ),
    )
    monkeypatch.setattr(
        routes_profile, "verify_session",
        lambda sid, path=None: real_verify_session(sid, path=str(sessions_path)),
    )
    monkeypatch.setattr(
        routes_profile, "revoke_session",
        lambda sid, path=None: real_revoke_session(sid, path=str(sessions_path)),
    )
    monkeypatch.setattr(
        routes_profile, "revoke_all_user_sessions",
        lambda user_id, path=None: real_revoke_all(user_id, path=str(sessions_path)),
    )
    # Fresh throttle state per test.
    monkeypatch.setattr(routes_profile, "_pin_failures", {})

    monkeypatch.setattr(notes_root, "_override", None)
    notes_root.set_notes_root(notes_global, persist=False)
    monkeypatch.setattr(notes, "_after_write", lambda _path: None)
    monkeypatch.setattr(notes, "_get_index", lambda: _StubIndex())
    from server.conversations import reset_stores

    reset_stores()

    alice = profile_store.create_profile("Alice", "111111", path=str(profiles_path))
    bob = profile_store.create_profile("Bob", "222222", path=str(profiles_path))

    assistant = _LearnAssistant()
    context = AppContext(lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(config))
    client = TestClient(create_app(context=context))
    return SimpleNamespace(
        client=client, context=context, assistant=assistant,
        alice=alice, bob=bob,
        people=people, profiles_path=profiles_path, sessions_path=sessions_path,
        config=config, tmp_path=tmp_path, notes_global=notes_global,
    )


def _login(env, user, pin=None, **kwargs):
    return env.client.post(
        "/auth/profile",
        json={"user_id": user.user_id, "pin": pin or {"alice": "111111", "bob": "222222"}[user.name.lower()]},
        **kwargs,
    )


class TestPinLoginCookie:
    def test_login_sets_a_cookie_the_browser_keeps_over_http(self, auth_env):
        """Regression: Secure-on-HTTP made every plain-localhost login fail.

        The old tests injected profile cookies directly, so the Set-Cookie
        header was never exercised. Here the cookie must arrive *and* stick
        in the client jar — that is exactly what a browser does.
        """
        env = auth_env
        r = _login(env, env.alice)
        assert r.status_code == 200, r.text
        raw = r.headers.get_list("set-cookie")
        profile_cookies = [c for c in raw if c.startswith(f"{PROFILE_COOKIE}=")]
        assert profile_cookies, "login did not set a profile cookie"
        assert "secure" not in profile_cookies[0].lower(), (
            "cookie must not be Secure on a plain-HTTP dashboard — browsers drop it"
        )
        assert "httponly" in profile_cookies[0].lower()

        # The jar (like a browser) now carries the session: /me sees Alice
        # without any explicit cookie.
        me = env.client.get("/me").json()
        assert me["profile"] and me["profile"]["user_id"] == env.alice.user_id

    def test_login_marks_the_cookie_secure_behind_an_https_proxy(self, auth_env):
        env = auth_env
        r = _login(env, env.alice, headers={"X-Forwarded-Proto": "https"})
        assert r.status_code == 200, r.text
        raw = [c for c in r.headers.get_list("set-cookie") if c.startswith(f"{PROFILE_COOKIE}=")]
        assert raw and "secure" in raw[0].lower()

    def test_wrong_pin_is_rejected_without_a_cookie(self, auth_env):
        env = auth_env
        r = _login(env, env.alice, pin="999999")
        assert r.status_code == 401
        assert not [c for c in r.headers.get_list("set-cookie") if c.startswith(f"{PROFILE_COOKIE}=")]
        assert env.client.get("/me").json()["profile"] is None


class TestPinThrottle:
    def test_repeated_failures_lock_the_pair_out(self, auth_env, monkeypatch):
        env = auth_env
        consulted = []

        def spy(user_id, pin, path=None):
            consulted.append((user_id, pin))
            return pin == "111111"

        monkeypatch.setattr(routes_profile, "verify_pin", spy)
        for _ in range(routes_profile.PIN_MAX_ATTEMPTS):
            assert _login(env, env.alice, pin="999999").status_code == 401

        # Lockout is active: even the correct PIN is refused, and the store
        # is not consulted at all.
        r = _login(env, env.alice, pin="111111")
        assert r.status_code == 429
        assert r.headers.get("Retry-After")
        assert consulted and all(pin == "999999" for _, pin in consulted)

    def test_success_clears_the_counter(self, auth_env):
        env = auth_env
        # TestClient reports the peer host; the key format is user_id|host.
        key = f"{env.alice.user_id}|testclient"
        for _ in range(routes_profile.PIN_MAX_ATTEMPTS - 1):
            assert _login(env, env.alice, pin="999999").status_code == 401
        assert routes_profile._pin_failures.get(key, [0])[0] == routes_profile.PIN_MAX_ATTEMPTS - 1

        assert _login(env, env.alice, pin="111111").status_code == 200
        assert key not in routes_profile._pin_failures

    def test_lockout_escalates_and_expires(self, auth_env, monkeypatch):
        env = auth_env
        monkeypatch.setattr(routes_profile, "PIN_BASE_LOCKOUT_S", 0.05)
        for _ in range(routes_profile.PIN_MAX_ATTEMPTS + 1):
            _login(env, env.alice, pin="999999")
        assert _login(env, env.alice, pin="111111").status_code == 429
        time.sleep(0.08)
        # Cooldown passed: the correct PIN works again.
        assert _login(env, env.alice, pin="111111").status_code == 200


class TestProfilePathGate:
    def test_music_controls_and_choices_respect_session(self, auth_env, monkeypatch):
        from core.satellite_context import current_user_identity
        from tools import ha_client as ha
        from tools import music_choices

        env = auth_env
        env.context.dashboard_password_hash = "hash"
        player = "media_player.kitchen"
        monkeypatch.setattr(ha, "MUSIC_PLAYERS", {player: ("entry", None)})
        monkeypatch.setattr(ha, "HA_TOKEN", None)
        monkeypatch.setattr(music_choices, "_records", {})
        identity = current_user_identity.set(env.alice)
        try:
            card = music_choices.card([{"name": "Song", "image": "https://i.scdn.co/image/test"}], player=player)
        finally:
            current_user_identity.reset(identity)
        selection = {"token": card["token"], "index": 0, "player": player, "action": "play"}
        assert env.client.get("/ha/music/now").status_code == 401
        assert env.client.post("/ha/music/control", json={}).status_code == 401
        assert env.client.post("/ha/music/select", json=selection).status_code == 401
        assert _login(env, env.bob).status_code == 200
        assert env.client.get("/ha/music/now").json() == {"players": []}
        assert env.client.post("/ha/music/select", json=selection).status_code == 409
        assert env.client.get(f"/ha/music/artwork/{card['token']}/0").status_code == 404
        assert env.client.get("/setup/music").status_code == 401
        for path in ("discover", "refresh", "test"):
            assert env.client.post(f"/setup/music/{path}", json={}).status_code == 401

    def test_pin_profile_cannot_reach_installation_config(self, auth_env):
        env = auth_env
        env.context.dashboard_password_hash = "hash"  # password-protected install
        assert _login(env, env.alice).status_code == 200

        # Read the wake-word config and — the critical one — write config
        # updates: both are installation-level and operator-only.
        assert env.client.get("/config").status_code == 401
        assert env.client.put("/config", json={"updates": {"general.timezone": "Europe/Berlin"}}).status_code == 401
        # The global microphone switch is device-level too.
        assert env.client.post("/mic", json={"enabled": False}).status_code == 401

    def test_operator_still_reaches_config(self, auth_env):
        env = auth_env
        env.context.dashboard_password_hash = "hash"
        env.context.sessions["ops-session"] = time.time()
        r = env.client.get("/config", cookies={"fulloch_session": "ops-session"})
        assert r.status_code == 200

    def test_pin_profile_keeps_its_personal_surface(self, auth_env):
        env = auth_env
        env.context.dashboard_password_hash = "hash"
        assert _login(env, env.alice).status_code == 200

        assert env.client.get("/status").status_code == 200
        assert env.client.get("/history").status_code == 200
        assert env.client.post("/facts", json={"text": "ALICE-likes-tea"}).status_code == 200
        facts = env.client.get("/facts").json()["facts"]
        assert [f["text"] for f in facts] == ["ALICE-likes-tea"]
        # Land in Alice's vault, never the shared root.
        assert (env.people / env.alice.user_id / "vault" / "fulloch_facts.md").exists()
        assert not (env.notes_global / "fulloch_facts.md").exists()


class TestLearnLifecycle:
    def _start_lesson(self, env):
        r = env.client.post("/learn/start", json=SETTINGS, headers=TAB)
        assert r.status_code == 200, r.text
        return r.json()["session"]

    def test_lock_ends_the_learning_reservation(self, auth_env):
        env = auth_env
        assert _login(env, env.alice).status_code == 200
        session = self._start_lesson(env)
        assert env.assistant.acquired and env.assistant.acquired[0][0] == session

        r = env.client.post("/auth/lock")
        assert r.status_code == 200, r.text

        # The reservation was released server-side...
        assert session in env.assistant.released
        # ...the cookie is gone...
        assert env.client.get("/me").json()["profile"] is None
        # ...and the locked person can no longer drive the lesson.
        r = env.client.post("/learn/turn", headers=TAB, json={"session": session, "text": "Hallo"})
        assert r.status_code == 409
        # A stale tab from another browser cannot resume it either.
        r = env.client.post("/learn/turn", headers=OTHER_TAB, json={"session": session, "text": "Hallo"})
        assert r.status_code == 409

    def test_switch_ends_the_previous_persons_lesson(self, auth_env):
        env = auth_env
        assert _login(env, env.alice).status_code == 200
        session = self._start_lesson(env)
        alice_sid = env.client.cookies.get(PROFILE_COOKIE)

        # Bob signs in on the same browser: rotation must end Alice's lesson
        # and revoke her old session.
        assert _login(env, env.bob).status_code == 200
        assert session in env.assistant.released

        # Bob cannot drive Alice's reservation, and her old cookie is dead.
        r = env.client.post("/learn/turn", headers=TAB, json={"session": session, "text": "Hallo"})
        assert r.status_code == 409
        import server.household as household_mod

        assert household_mod.identity_for_session(alice_sid) is None
        me = env.client.get("/me").json()
        assert me["profile"]["user_id"] == env.bob.user_id

    def test_learning_survives_when_nobody_locks(self, auth_env):
        """Negative control: an unlocked profile keeps its lesson."""
        env = auth_env
        assert _login(env, env.alice).status_code == 200
        self._start_lesson(env)
        assert env.assistant.released == []
        status = env.client.get("/status").json()
        assert status["exclusive"]["mode"] == "learn"
