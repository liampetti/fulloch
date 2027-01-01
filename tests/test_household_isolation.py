"""Phase 2 release check: household isolation.

Two people, identical filenames, different unique markers. Neither person's
marker may reach the other's prompts, search snippets, events, status
responses, conversation lists, document viewer or on-disk writes — across a
restart, a vault rebind, a profile switch during a job, and guessed
document/chat IDs. Identity is resolved server-side only: client headers and
request bodies can never impersonate another person.
"""

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import server.integration_api as integration_api
import server.profile_sessions as profile_sessions
import server.profile_store as profile_store
import server.routes_profile as routes_profile
from core.satellite_context import UserIdentity, current_user_identity
from server.conversations import reset_stores
from server.dashboard import create_app
from server.lifecycle import READY, AppContext, Lifecycle
from server.profile_sessions import PROFILE_COOKIE, create_session
from tools import notes, notes_index, notes_root


class _StubIndex:
    """Fake semantic index: no model, no hits, but document-search capable."""

    def search(self, query, k=3, *, file_filter=None):
        return []

    def search_documents(self, query, allowed_files=None, k=50, min_score=0.0):
        return []


def _identity(user_id: str, vault: Path) -> UserIdentity:
    return UserIdentity(user_id=user_id, source="pin", profile_revision=0, vault_path=Path(vault))


def _assistant_stub(listeners):
    return SimpleNamespace(
        greeting_text="", register_turn_listener=listeners.append, _history=[],
        _turn_lock=threading.Lock(), _turn_arbiter=SimpleNamespace(owner=None),
        _laya_context=None,
    )


@pytest.fixture
def household_env(tmp_path, monkeypatch):
    """Two profiles, household mode on, temp stores for everything."""
    config = tmp_path / "config.yml"
    config.write_text("general: {}\nhousehold:\n  enabled: true\n")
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
    # identity_for_session resolves get_profile/verify_session at call time.
    monkeypatch.setattr(
        profile_store, "get_profile",
        lambda user_id, path=None: real_get_profile(user_id, path=str(profiles_path)),
    )
    monkeypatch.setattr(
        profile_sessions, "verify_session",
        lambda sid, path=None: real_verify_session(sid, path=str(sessions_path)),
    )
    # routes_profile bound these at import time; re-point each one.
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
    # Lock and profile-switch rotation resolve the outgoing session too.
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

    # Guest fallback root + no real indexing.
    monkeypatch.setattr(notes_root, "_override", None)
    monkeypatch.setattr(notes_root, "_migrated", False)
    notes_root.set_notes_root(notes_global, persist=False)
    monkeypatch.setattr(notes, "_after_write", lambda _path: None)
    real_get_index = notes._get_index
    monkeypatch.setattr(notes, "_get_index", lambda: _StubIndex())
    reset_stores()

    alice = profile_store.create_profile("Alice", "111111", path=str(profiles_path))
    bob = profile_store.create_profile("Bob", "222222", path=str(profiles_path))
    alice_sid = create_session(alice.user_id, path=str(sessions_path))
    bob_sid = create_session(bob.user_id, path=str(sessions_path))

    listeners = []
    assistant = _assistant_stub(listeners)
    context = AppContext(lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(config))
    client = TestClient(create_app(context=context))
    return SimpleNamespace(
        client=client, listeners=listeners, context=context,
        alice=alice, bob=bob,
        alice_cookie={PROFILE_COOKIE: alice_sid},
        bob_cookie={PROFILE_COOKIE: bob_sid},
        people=people, notes_global=notes_global, profiles_path=profiles_path,
        sessions_path=sessions_path, config=config, tmp_path=tmp_path,
        alice_vault=people / alice.user_id / "vault",
        bob_vault=people / bob.user_id / "vault",
        real_get_index=real_get_index,
    )


def _seed_turn(env, user, content, ts=1):
    """Dispatch a turn event under `user`'s identity, like the turn worker does."""
    token = current_user_identity.set(_identity(user.user_id, env.people / user.user_id / "vault"))
    try:
        env.listeners[0]({"role": "user", "source": "text", "satellite_id": "dashboard-text", "content": content, "ts": ts})
    finally:
        current_user_identity.reset(token)


def test_investigation_status_counts_only_own_active_checks(household_env):
    env = household_env
    client = env.client
    path = "/notifications/proactive"
    for question in ("Alice secret", "Paused"):
        row = client.post("/notifications/following", json={"question": question}, cookies=env.alice_cookie).json()
    assert client.post(f"/notifications/following/{row['id']}/pause", cookies=env.alice_cookie).is_success
    alice = client.get(path, cookies=env.alice_cookie)
    assert alice.json()["active_saved"] == 1 and "Alice secret" not in alice.text
    assert client.get(path, cookies=env.bob_cookie).json()["active_saved"] == 0
    assert client.get(path).json()["active_saved"] == 0
    assert client.post(path + "/run", cookies=env.alice_cookie).status_code == 403
    headers = {"X-Insights-Scope": alice.headers["X-Insights-Scope"]}
    assert client.post(path + "/run", headers=headers).status_code == 409
    env.context.dashboard_password_hash = "required"
    assert client.get(path, cookies=env.alice_cookie).is_success
    assert client.post(path + "/run", cookies=env.alice_cookie).status_code == 401


def test_insights_form_cannot_follow_a_profile_switch(household_env):
    env = household_env
    response = env.client.get("/notifications", cookies=env.alice_cookie)
    assert response.json()["scope"] == "Personal"
    assert response.headers["Cache-Control"] == "no-store"
    headers = {"X-Insights-Scope": response.headers["X-Insights-Scope"]}
    for cookies in (env.bob_cookie, {}):
        res = env.client.post("/notifications/following", json={"question": "Private check"},
                              cookies=cookies, headers=headers)
        assert res.status_code == 409
        assert not env.client.get("/notifications/following", cookies=cookies).json()["items"]
    assert env.client.post("/notifications/following", json={"question": "Private check"},
                           cookies=env.alice_cookie, headers=headers).status_code == 200


class TestFactsIsolation:
    def test_facts_write_and_read_per_profile(self, household_env):
        env = household_env
        r = env.client.post("/facts", json={"text": "ALICE-likes-tea"}, cookies=env.alice_cookie)
        assert r.status_code == 200, r.text

        alice_facts = env.client.get("/facts", cookies=env.alice_cookie).json()["facts"]
        assert [f["text"] for f in alice_facts] == ["ALICE-likes-tea"]

        bob_facts = env.client.get("/facts", cookies=env.bob_cookie).json()["facts"]
        assert bob_facts == []

        # Physical separation: the fact lives in Alice's vault only.
        alice_file = env.alice_vault / "fulloch_facts.md"
        assert alice_file.exists()
        assert "ALICE-likes-tea" in alice_file.read_text()
        assert not (env.bob_vault / "fulloch_facts.md").exists()

    def test_prompt_recall_is_scoped_to_bound_identity(self, household_env):
        env = household_env
        env.client.post("/facts", json={"text": "ALICE-likes-tea"}, cookies=env.alice_cookie)
        env.client.post("/facts", json={"text": "BOB-likes-coffee"}, cookies=env.bob_cookie)

        token = current_user_identity.set(_identity(env.alice.user_id, env.alice_vault))
        try:
            block = notes.recall_facts()
        finally:
            current_user_identity.reset(token)
        assert "ALICE-likes-tea" in block
        assert "BOB-likes-coffee" not in block

        token = current_user_identity.set(_identity(env.bob.user_id, env.bob_vault))
        try:
            block = notes.recall_facts()
        finally:
            current_user_identity.reset(token)
        assert "BOB-likes-coffee" in block
        assert "ALICE-likes-tea" not in block

    def test_guest_without_identity_uses_the_general_household_vault(self, household_env):
        env = household_env
        r = env.client.post("/facts", json={"text": "GUEST-fact"})
        assert r.status_code == 200
        # Unidentified context falls back to the general household root — the
        # same shared store a single-user install uses. Enabling profiles only
        # adds private stores on top; it never partitions the household's own
        # data away, so guests keep the shared notes.
        assert (env.notes_global / "fulloch_facts.md").exists()
        assert "GUEST-fact" in (env.notes_global / "fulloch_facts.md").read_text()
        # No isolated guest store is created, and no personal vault either.
        assert not (env.people / "guest").exists()
        assert not env.alice_vault.exists()
        assert not env.bob_vault.exists()

    def test_client_headers_and_bodies_cannot_impersonate(self, household_env):
        env = household_env
        env.client.post("/facts", json={"text": "ALICE-likes-tea"}, cookies=env.alice_cookie)
        r = env.client.get(
            "/facts", cookies=env.alice_cookie,
            headers={"X-User-Id": env.bob.user_id, "X-Fulloch-User": env.bob.user_id},
        )
        assert [f["text"] for f in r.json()["facts"]] == ["ALICE-likes-tea"]
        # A user_id in the JSON body is ignored too (FactRequest has no such field).
        r = env.client.post(
            "/facts", json={"text": "ALICE-still", "user_id": env.bob.user_id},
            cookies=env.alice_cookie,
        )
        assert r.status_code == 200
        bob_facts = env.client.get("/facts", cookies=env.bob_cookie).json()["facts"]
        assert bob_facts == []


class TestDocumentIsolation:
    def _write(self, vault: Path, name: str, marker: str):
        vault.mkdir(parents=True, exist_ok=True)
        title = Path(name).stem.replace("-", " ").title()
        (vault / name).write_text(f"# {title}\n\n{marker}\n")

    def test_identical_filenames_stay_private(self, household_env):
        env = household_env
        self._write(env.alice_vault, "diary.md", "ALICE-DOC-MARKER")
        self._write(env.bob_vault, "diary.md", "BOB-DOC-MARKER")

        docs = env.client.get("/api/documents", cookies=env.alice_cookie).json()["documents"]
        assert [d["path"] for d in docs] == ["diary.md"]

        html = env.client.get("/documents/diary.md", cookies=env.alice_cookie).text
        assert "ALICE-DOC-MARKER" in html
        assert "BOB-DOC-MARKER" not in html

        html = env.client.get("/documents/diary.md", cookies=env.bob_cookie).text
        assert "BOB-DOC-MARKER" in html
        assert "ALICE-DOC-MARKER" not in html

    def test_guessed_document_id_404s(self, household_env):
        env = household_env
        self._write(env.alice_vault, "secret.md", "ALICE-SECRET")
        r = env.client.get("/documents/secret.md", cookies=env.bob_cookie)
        assert r.status_code == 404
        # Traversal is refused, not escaped.
        r = env.client.get("/documents/%2e%2e/%2e%2e/etc/passwd", cookies=env.bob_cookie)
        assert r.status_code == 404

    def test_search_results_are_scoped(self, household_env):
        env = household_env
        self._write(env.alice_vault, "diary.md", "ALICE-DOC-MARKER")
        self._write(env.bob_vault, "diary.md", "BOB-DOC-MARKER")
        # Both users see only their own file in the allowed-set the search is
        # given (the stub index returns no hits, but the route must not leak
        # the other vault's documents into the allowed set).
        docs = env.client.get("/api/documents", cookies=env.bob_cookie).json()["documents"]
        assert [d["path"] for d in docs] == ["diary.md"]
        root = env.client.get("/api/documents", cookies=env.alice_cookie)
        assert root.status_code == 200


class TestConversationIsolation:
    def test_saved_conversations_are_private(self, household_env):
        env = household_env
        _seed_turn(env, env.alice, "ALICE-CHAT-MARKER")

        saved = env.client.post("/conversations", cookies=env.alice_cookie).json()
        chat_id = saved["id"]

        history = env.client.get("/history", cookies=env.alice_cookie).json()
        assert any(e.get("content") == "ALICE-CHAT-MARKER" for e in history)

        # Bob's world is empty and his guessed Alice id 404s.
        assert env.client.get("/history", cookies=env.bob_cookie).json() == []
        assert env.client.get("/conversations", cookies=env.bob_cookie).json()["conversations"] == []
        r = env.client.post(f"/conversations/{chat_id}/load", json={"current": "clear"}, cookies=env.bob_cookie)
        assert r.status_code == 404
        assert env.client.delete(f"/conversations/{chat_id}", cookies=env.bob_cookie).status_code == 404

        # Physical separation: per-user databases.
        assert (env.people / env.alice.user_id / "conversations.sqlite3").exists()
        assert (env.people / env.bob.user_id / "conversations.sqlite3").exists()

    def test_unidentified_turns_land_in_the_shared_session(self, household_env):
        env = household_env
        # No identity bound (voice satellite before a confident match): the
        # event must not reach either person's private history.
        env.listeners[0]({"role": "user", "source": "voice", "satellite_id": "sat-1", "content": "SHARED-TURN", "ts": 1})
        alice_history = env.client.get("/history", cookies=env.alice_cookie).json()
        bob_history = env.client.get("/history", cookies=env.bob_cookie).json()
        assert all(e.get("content") != "SHARED-TURN" for e in alice_history)
        assert all(e.get("content") != "SHARED-TURN" for e in bob_history)

    def test_guests_use_the_general_household_database(self, household_env):
        env = household_env
        from server.conversations import ConversationStore

        # Simulate a pre-household install: the shared database beside
        # config.yml already holds the household's history.
        legacy_path = env.tmp_path / "conversations.sqlite3"
        legacy = ConversationStore(str(legacy_path))
        legacy.append({"role": "user", "content": "HOUSEHOLD-history", "ts": 1, "source": "text"})

        # Fresh app so the guest session re-reads the seeded database
        # (the fixture's app opened the shared store before the rows existed).
        reset_stores()
        client2 = TestClient(create_app(context=env.context))

        # An unidentified browser falls back to that shared history — enabling
        # profiles only adds per-profile databases on top, it never partitions
        # the household's own chat away, so no migration step is needed.
        history = client2.get("/history", params={"state": "true"}).json()
        assert any(e.get("content") == "HOUSEHOLD-history" for e in history["events"])

        # And no isolated guest database is created beside it.
        assert not (env.people / "guest").exists()

    def test_data_survives_restart(self, household_env):
        env = household_env
        _seed_turn(env, env.alice, "ALICE-CHAT-MARKER")
        env.client.post("/facts", json={"text": "ALICE-likes-tea"}, cookies=env.alice_cookie)
        saved = env.client.post("/conversations", cookies=env.alice_cookie).json()

        # Simulate a process restart: fresh stores, fresh app, same files.
        reset_stores()
        listeners = []
        context2 = AppContext(
            lifecycle=Lifecycle(phase=READY), assistant=_assistant_stub(listeners),
            config_path=str(env.config),
        )
        client2 = TestClient(create_app(context=context2))

        history = client2.get("/history", cookies=env.alice_cookie).json()
        assert any(e.get("content") == "ALICE-CHAT-MARKER" for e in history)
        facts = client2.get("/facts", cookies=env.alice_cookie).json()["facts"]
        assert [f["text"] for f in facts] == ["ALICE-likes-tea"]
        assert client2.get("/conversations", cookies=env.alice_cookie).json()["conversations"]
        # Bob still sees nothing of Alice's.
        assert client2.get("/history", cookies=env.bob_cookie).json() == []
        r = client2.post(f"/conversations/{saved['id']}/load", json={"current": "clear"}, cookies=env.bob_cookie)
        assert r.status_code == 404


class TestVaultRebind:
    def test_rebind_signs_out_and_moves_private_data(self, household_env):
        env = household_env
        # Operator session for the management route.
        env.context.dashboard_password_hash = "hash"
        env.context.sessions["ops-session"] = time.time()
        operator = {"fulloch_session": "ops-session"}

        env.client.post("/facts", json={"text": "OLD-VAULT-fact"}, cookies=env.alice_cookie)
        old_vault = env.alice_vault
        assert (old_vault / "fulloch_facts.md").exists()

        new_vault = env.tmp_path / "rebound-vault"
        new_vault.mkdir()
        r = env.client.put(
            f"/profiles/{env.alice.user_id}/vault",
            json={"path": str(new_vault)},
            cookies=operator,
        )
        assert r.status_code == 200, r.text

        # The rebind bumped the revision: Alice's old session is dead.
        r = env.client.get("/facts", cookies=env.alice_cookie)
        assert r.status_code == 401

        # She signs in again and lands in the new, empty vault. The login
        # cookie now really rides the response (previously it was set on a
        # discarded response object — and marked Secure, so even a working
        # header would have been dropped over plain HTTP), and the test jar
        # carries it like a browser would.
        login = env.client.post(
            "/auth/profile",
            json={"user_id": env.alice.user_id, "pin": "111111"},
        )
        assert login.status_code == 200, login.text
        new_sid = env.client.cookies.get(PROFILE_COOKIE)
        assert new_sid
        # The pre-rebind session is still in the store but pinned to the old
        # revision; only the fresh one matches the bumped profile revision.
        sessions = profile_sessions.load_sessions(str(env.sessions_path))
        profile = profile_store.get_profile(env.alice.user_id, path=str(env.profiles_path))
        new_sids = [
            sid for sid, sess in sessions.items()
            if sess["user_id"] == env.alice.user_id
            and sess["profile_revision"] == profile.session_revision
        ]
        assert new_sids == [new_sid]
        assert new_sid != env.alice_cookie[PROFILE_COOKIE]
        facts = env.client.get("/facts").json()["facts"]
        assert facts == []  # fresh vault; old facts stay in the old directory
        assert "OLD-VAULT-fact" in (old_vault / "fulloch_facts.md").read_text()

        # Bob is unaffected throughout.
        assert env.client.get("/facts", cookies=env.bob_cookie).json()["facts"] == []


class TestEventTagging:
    def test_dispatch_event_tags_bound_identity(self, household_env):
        from core.assistant import Assistant

        captured = []
        stub = SimpleNamespace(_turn_listeners_lock=threading.Lock(), _turn_listeners=[captured.append])
        env = household_env

        token = current_user_identity.set(_identity(env.alice.user_id, env.alice_vault))
        try:
            Assistant._dispatch_event(stub, {"role": "user", "content": "hi", "ts": 1})
        finally:
            current_user_identity.reset(token)
        assert captured[0]["user_id"] == env.alice.user_id

        # No identity → no tag (household/guest turns stay unscoped).
        Assistant._dispatch_event(stub, {"role": "user", "content": "hi", "ts": 2})
        assert "user_id" not in captured[1]

    def test_ha_integration_excludes_private_turns(self, household_env, monkeypatch):
        env = household_env
        monkeypatch.setattr(integration_api, "get_credential", lambda name: ["tok"] if name == "integration_tokens" else None)

        integration_listeners = []
        assistant = SimpleNamespace(
            register_turn_listener=integration_listeners.append,
            get_state=lambda: "idle",
            audio_capture=SimpleNamespace(mic_globally_enabled=True),
            active_thinking_task=lambda skip_private=False: None,
            conversation_owner_id=None,
            satellites={},
        )
        context = AppContext(lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(env.config))
        from server.integration_api import create_integration_app

        iapp = create_integration_app(context)
        with TestClient(iapp, headers={"Authorization": "Bearer tok"}) as ic:
            # A turn tagged under Alice's identity never reaches the HA surface.
            integration_listeners[0]({
                "role": "user", "content": "ALICE-PRIVATE", "ts": 1, "user_id": env.alice.user_id,
            })
            status = ic.get("/status").json()
            assert status["last_utterance"] == ""

            # An untagged (household/guest) turn does.
            integration_listeners[0]({"role": "user", "content": "HOUSEHOLD-TURN", "ts": 2})
            assert ic.get("/status").json()["last_utterance"] == "HOUSEHOLD-TURN"

    def test_ha_integration_shows_tagged_turns_when_household_off(self, household_env, monkeypatch):
        env = household_env
        monkeypatch.setattr(integration_api, "get_credential", lambda name: ["tok"] if name == "integration_tokens" else None)
        # Single-user behaviour must be byte-for-byte unchanged: with the flag
        # off even tagged turns are delivered.
        disabled = env.tmp_path / "config-off.yml"
        disabled.write_text("general: {}\n")
        monkeypatch.setenv("FULLOCH_CONFIG_PATH", str(disabled))

        integration_listeners = []
        assistant = SimpleNamespace(
            register_turn_listener=integration_listeners.append,
            get_state=lambda: "idle",
            audio_capture=SimpleNamespace(mic_globally_enabled=True),
            active_thinking_task=lambda skip_private=False: None,
            conversation_owner_id=None,
            satellites={},
        )
        context = AppContext(lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(env.config))
        from server.integration_api import create_integration_app

        iapp = create_integration_app(context)
        with TestClient(iapp, headers={"Authorization": "Bearer tok"}) as ic:
            integration_listeners[0]({
                "role": "user", "content": "PRIVATE-BUT-FLAG-OFF", "ts": 1, "user_id": env.alice.user_id,
            })
            assert ic.get("/status").json()["last_utterance"] == "PRIVATE-BUT-FLAG-OFF"


class TestPerRootIndex:
    def test_each_vault_gets_its_own_index(self, household_env, monkeypatch):
        env = household_env
        built = []

        class FakeNotesIndex:
            def __init__(self, notes_root, index_path, spoken_filter, *, listen_for_root_changes=True):
                self.notes_root = notes_root
                self.listen_for_root_changes = listen_for_root_changes
                built.append(self)

            def search(self, query, k=3, *, file_filter=None):
                return []

        monkeypatch.setattr(notes_index, "NotesIndex", FakeNotesIndex)
        monkeypatch.setattr(notes, "_indexes", {})
        # The fixture stubbed _get_index; restore the real per-root resolver.
        monkeypatch.setattr(notes, "_get_index", env.real_get_index)

        token = current_user_identity.set(_identity(env.alice.user_id, env.alice_vault))
        try:
            alice_index = notes._get_index()
        finally:
            current_user_identity.reset(token)
        token = current_user_identity.set(_identity(env.bob.user_id, env.bob_vault))
        try:
            bob_index = notes._get_index()
        finally:
            current_user_identity.reset(token)
        # Unidentified context indexes the general household root.
        guest_index = notes._get_index()

        assert alice_index is not bob_index
        assert alice_index.notes_root == env.alice_vault.resolve()
        assert bob_index.notes_root == env.bob_vault.resolve()
        assert guest_index.notes_root == env.notes_global.resolve()
        # Household vault indexes are pinned for the process lifetime; the
        # general household root follows vault overrides, exactly as in
        # single-user mode.
        assert alice_index.listen_for_root_changes is False
        assert bob_index.listen_for_root_changes is False
        assert guest_index.listen_for_root_changes is True
        # Cached per root: a second lookup under the same identity reuses it.
        token = current_user_identity.set(_identity(env.alice.user_id, env.alice_vault))
        try:
            assert notes._get_index() is alice_index
        finally:
            current_user_identity.reset(token)


class TestBackgroundJobOwnership:
    def test_private_jobs_are_hidden_and_owned(self, household_env):
        from core.background_jobs import BackgroundJobManager

        env = household_env
        # admission_check=False keeps both jobs QUEUED (worker never starts),
        # so the active() assertions below are deterministic.
        manager = BackgroundJobManager(
            lambda _job, _cancelled: ("report", ""), admission_check=lambda: False,
        )
        private_id = manager.submit("private research", owner_user_id=env.alice.user_id)
        public_id = manager.submit("household research")

        assert manager.owner_of(private_id) == env.alice.user_id
        assert manager.owner_of(public_id) == ""
        # The shared surface (HA integration status) never sees private jobs.
        assert manager.active(skip_private=True)["id"] == public_id
        # Without the filter the owner's view sees the private job first.
        assert manager.active()["id"] == private_id

    def test_owner_is_captured_at_submit_not_at_completion(self, household_env):
        from core.background_jobs import BackgroundJobManager

        env = household_env
        # A job submitted under Alice keeps Alice's ownership even after the
        # caller's bound identity switches to Bob (profile switch mid-job).
        manager = BackgroundJobManager(lambda _job, _cancelled: ("report", ""))
        token = current_user_identity.set(_identity(env.alice.user_id, env.alice_vault))
        try:
            job_id = manager.submit("alice job", owner_user_id=env.alice.user_id)
        finally:
            current_user_identity.reset(token)
        token = current_user_identity.set(_identity(env.bob.user_id, env.bob_vault))
        try:
            assert manager.owner_of(job_id) == env.alice.user_id
            assert manager.active(skip_private=True) is None
        finally:
            current_user_identity.reset(token)

    def test_worker_and_report_save_run_under_owner_identity(self, household_env):
        from core.background_jobs import BackgroundJobManager

        env = household_env
        seen = []

        def worker(job, cancelled):
            ident = current_user_identity.get()
            seen.append((job.owner_user_id, "worker", ident.user_id if ident else None))
            return ("report", "")

        def save(job):
            ident = current_user_identity.get()
            seen.append((job.owner_user_id, "save", ident.user_id if ident else None))
            return "note-id"

        # The owner's identity must be bound across the whole run — worker
        # and report save alike — so a private report lands in the owner's
        # vault; household jobs stay unbound (guest root).
        manager = BackgroundJobManager(worker, save_result=save)
        manager.submit("private research", owner_user_id=env.alice.user_id)
        manager.submit("household research")

        deadline = time.time() + 10
        while len(seen) < 4 and time.time() < deadline:
            time.sleep(0.02)

        by_owner = {}
        for owner, stage, user in seen:
            by_owner.setdefault(owner, {})[stage] = user
        assert by_owner[env.alice.user_id] == {"worker": env.alice.user_id, "save": env.alice.user_id}
        assert by_owner[""] == {"worker": None, "save": None}


class TestEntityOverrides:
    """Per-person calendar/todo entity overrides: resolution and management."""

    def test_resolve_identity_drops_malformed_overrides(self):
        import server.household as household_mod

        ident = household_mod.resolve_identity(
            "alice", calendar_entity="todo.alice", todo_entity="not an entity"
        )
        # Wrong domain or malformed ids never reach the tools.
        assert ident.calendar_entity is None
        assert ident.todo_entity is None

    def test_identity_resolvers_carry_overrides(self, household_env):
        env = household_env
        import server.household as household_mod

        profile_store.update_profile(
            env.alice.user_id,
            calendar_entity="calendar.alice",
            todo_entity="todo.alice",
            path=str(env.profiles_path),
        )

        # Voice matches and PIN sessions resolve the same overrides.
        voice = household_mod.identity_for_user(env.alice.user_id, source="voice")
        assert voice.calendar_entity == "calendar.alice"
        assert voice.todo_entity == "todo.alice"

        # A profile without overrides stays on the shared entities.
        bob = household_mod.identity_for_user(env.bob.user_id)
        assert bob.calendar_entity is None
        assert bob.todo_entity is None

    def test_session_identity_picks_up_overrides_without_signout(self, household_env):
        env = household_env
        import server.household as household_mod

        sid = create_session(env.alice.user_id, path=str(env.sessions_path))
        profile_store.update_profile(
            env.alice.user_id, calendar_entity="calendar.alice", path=str(env.profiles_path)
        )

        ident = household_mod.identity_for_session(sid)
        assert ident is not None
        assert ident.calendar_entity == "calendar.alice"

    def test_operator_sets_and_clears_entity_overrides(self, household_env):
        env = household_env
        env.context.dashboard_password_hash = "hash"
        env.context.sessions["ops-session"] = time.time()
        operator = {"fulloch_session": "ops-session"}

        r = env.client.put(
            f"/profiles/{env.alice.user_id}/entity-overrides",
            json={"calendar_entity": "calendar.alice", "todo_entity": "todo.alice"},
            cookies=operator,
        )
        assert r.status_code == 200, r.text
        assert r.json() == {
            "ok": True,
            "calendar_entity": "calendar.alice",
            "todo_entity": "todo.alice",
        }

        # The manage view exposes the overrides for the dashboard.
        manage = env.client.get("/profiles/manage", cookies=operator).json()
        alice_row = next(
            p for p in manage["profiles"] if p["user_id"] == env.alice.user_id
        )
        assert alice_row["calendar_entity"] == "calendar.alice"
        assert alice_row["todo_entity"] == "todo.alice"

        # Changing overrides never signs the person out.
        assert env.client.get("/facts", cookies=env.alice_cookie).status_code == 200

        # Empty strings clear both overrides.
        r = env.client.put(
            f"/profiles/{env.alice.user_id}/entity-overrides",
            json={"calendar_entity": "", "todo_entity": ""},
            cookies=operator,
        )
        assert r.status_code == 200, r.text
        assert r.json() == {"ok": True, "calendar_entity": None, "todo_entity": None}

    def test_entity_overrides_reject_wrong_domain(self, household_env):
        env = household_env
        env.context.dashboard_password_hash = "hash"
        env.context.sessions["ops-session"] = time.time()
        operator = {"fulloch_session": "ops-session"}

        r = env.client.put(
            f"/profiles/{env.alice.user_id}/entity-overrides",
            json={"calendar_entity": "todo.shopping_list"},
            cookies=operator,
        )
        assert r.status_code == 400
        # Nothing was written.
        alice = profile_store.get_profile(env.alice.user_id, path=str(env.profiles_path))
        assert alice.calendar_entity is None

    def test_entity_overrides_refuse_pin_profile(self, household_env):
        env = household_env
        env.context.dashboard_password_hash = "hash"
        # Routing overrides are installation config: a PIN profile session
        # cannot change them, operator sign-in notwithstanding.
        r = env.client.put(
            f"/profiles/{env.alice.user_id}/entity-overrides",
            json={"calendar_entity": "calendar.alice"},
            cookies=env.alice_cookie,
        )
        assert r.status_code == 401
