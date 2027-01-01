"""Vault binding validation tests (household Phase 2).

A bound vault is where a person's private facts and notes live, so binding is
strict: absolute paths only, no symlinks, no overlap with reserved application
directories or another profile's vault, and a missing directory must have an
existing parent (an unattached Docker mount fails loudly, never silently
redirects writes).
"""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import server.routes_profile as routes_profile
from server.dashboard import create_app
from server.lifecycle import READY, AppContext, Lifecycle
from server.vault_binding import validate_vault_path, vault_status


@pytest.fixture
def vault_root(tmp_path):
    root = tmp_path / "vaults"
    root.mkdir()
    return root


class TestValidateVaultPath:
    def test_relative_path_refused(self, vault_root):
        with pytest.raises(ValueError, match="absolute"):
            validate_vault_path("some/relative/vault")

    def test_empty_refused(self, vault_root):
        with pytest.raises(ValueError, match="required"):
            validate_vault_path("   ")

    def test_nul_byte_refused(self, vault_root):
        with pytest.raises(ValueError, match="invalid characters"):
            validate_vault_path(str(vault_root) + "/\x00vault")

    def test_valid_directory_accepted(self, vault_root):
        d = vault_root / "alice"
        d.mkdir()
        assert validate_vault_path(str(d)) == d.resolve()

    def test_missing_directory_with_existing_parent_accepted(self, vault_root):
        d = vault_root / "new-vault"
        resolved = validate_vault_path(str(d))
        assert resolved == d.resolve()
        assert not d.exists()  # validation never creates anything

    def test_missing_directory_without_parent_refused(self, vault_root):
        with pytest.raises(ValueError, match="parent"):
            validate_vault_path(str(vault_root / "nope" / "deep" / "vault"))

    def test_file_instead_of_directory_refused(self, vault_root):
        f = vault_root / "note.md"
        f.write_text("x")
        with pytest.raises(ValueError, match="not a directory"):
            validate_vault_path(str(f))

    def test_symlink_refused(self, vault_root, tmp_path):
        real = tmp_path / "real-vault"
        real.mkdir()
        link = vault_root / "link-vault"
        link.symlink_to(real)
        with pytest.raises(ValueError, match="symbolic link"):
            validate_vault_path(str(link))

    def test_reserved_app_data_directory_refused(self, vault_root):
        from server.vault_binding import _app_root

        with pytest.raises(ValueError, match="reserved"):
            validate_vault_path(str(_app_root() / "data"))

    def test_reserved_app_data_ancestor_refused(self, vault_root):
        from server.vault_binding import _app_root

        # An ancestor of data/ would swallow application state.
        with pytest.raises(ValueError, match="reserved"):
            validate_vault_path(str(_app_root()))

    def test_reserved_directory_names_refused(self, vault_root):
        d = vault_root / ".git"
        d.mkdir()
        with pytest.raises(ValueError, match="reserved"):
            validate_vault_path(str(d))

    def test_overlap_with_other_vault_refused(self, vault_root):
        other = vault_root / "bob"
        other.mkdir()
        with pytest.raises(ValueError, match="overlap"):
            validate_vault_path(str(other), other_vaults=[other])

    def test_ancestor_of_other_vault_refused(self, vault_root):
        other = vault_root / "bob"
        other.mkdir(parents=True)
        with pytest.raises(ValueError, match="overlap"):
            validate_vault_path(str(vault_root), other_vaults=[other])

    def test_descendant_of_other_vault_refused(self, vault_root):
        other = vault_root / "bob"
        sub = other / "nested"
        sub.mkdir(parents=True)
        with pytest.raises(ValueError, match="overlap"):
            validate_vault_path(str(sub), other_vaults=[other])

    def test_shared_notes_root_overlap_refused(self, vault_root):
        shared = vault_root / "shared"
        shared.mkdir()
        with pytest.raises(ValueError, match="overlap"):
            validate_vault_path(str(shared), shared_root=shared)

    def test_unrelated_directory_allowed(self, vault_root):
        other = vault_root / "bob"
        other.mkdir()
        mine = vault_root / "alice"
        mine.mkdir()
        assert validate_vault_path(str(mine), other_vaults=[other], shared_root=vault_root / "elsewhere") == mine.resolve()


class TestVaultStatus:
    def test_existing_writable_directory(self, vault_root):
        d = vault_root / "alice"
        d.mkdir()
        status = vault_status(str(d))
        assert status["ok"] and status["exists"] and status["writable"]
        assert status["error"] is None

    def test_invalid_path_reports_error_without_raising(self, vault_root):
        status = vault_status("relative/path")
        assert status["ok"] is False
        assert "absolute" in status["error"]

    def test_missing_directory_status(self, vault_root):
        d = vault_root / "fresh"
        status = vault_status(str(d))
        assert status["ok"] is True
        assert status["exists"] is False
        assert status["writable"] is True  # parent exists and is writable


@pytest.fixture
def profile_env(tmp_path, monkeypatch):
    """Route-level fixture: temp profile store + household-on config + operator session."""
    import server.profile_store as profile_store

    profiles_path = tmp_path / "profiles.json"
    real_list = profile_store.list_profiles

    def fake_list(path=None):
        return real_list(str(profiles_path))

    monkeypatch.setattr(routes_profile, "list_profiles", fake_list)
    monkeypatch.setattr(
        routes_profile, "create_profile",
        lambda name, pin, path=None, **kw: profile_store.create_profile(name, pin, path=str(profiles_path), **kw),
    )
    monkeypatch.setattr(
        routes_profile, "get_profile",
        lambda user_id, path=None: profile_store.get_profile(user_id, path=str(profiles_path)),
    )
    monkeypatch.setattr(
        routes_profile, "update_profile",
        lambda user_id, **kw: profile_store.update_profile(user_id, path=str(profiles_path), **kw),
    )

    config = tmp_path / "config.yml"
    config.write_text("general: {}\nhousehold:\n  enabled: true\n")
    assistant = SimpleNamespace(
        greeting_text="", register_turn_listener=lambda _fn: None, _history=[],
        _turn_lock=None, _turn_arbiter=SimpleNamespace(owner=None), _laya_context=None,
    )
    context = AppContext(lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(config))
    context.dashboard_password_hash = "hash"
    context.sessions["ops-session"] = 12345.0
    client = TestClient(create_app(context=context))
    cookies = {"fulloch_session": "ops-session"}
    return SimpleNamespace(client=client, cookies=cookies, profiles_path=profiles_path, tmp_path=tmp_path)


class TestVaultRoutes:
    def test_create_profile_with_valid_vault(self, profile_env, vault_root):
        d = vault_root / "alice"
        d.mkdir()
        r = profile_env.client.post(
            "/profiles",
            json={"name": "Alice", "pin": "123456", "vault_path": str(d)},
            cookies=profile_env.cookies,
        )
        assert r.status_code == 200, r.text
        from server.profile_store import get_profile

        stored = get_profile(r.json()["user_id"], path=str(profile_env.profiles_path))
        assert stored.vault_path == str(d.resolve())

    def test_create_profile_with_duplicate_vault_400(self, profile_env, vault_root):
        d = vault_root / "alice"
        d.mkdir()
        first = profile_env.client.post(
            "/profiles", json={"name": "Alice", "pin": "111111", "vault_path": str(d)},
            cookies=profile_env.cookies,
        )
        assert first.status_code == 200
        second = profile_env.client.post(
            "/profiles", json={"name": "Bob", "pin": "222222", "vault_path": str(d)},
            cookies=profile_env.cookies,
        )
        assert second.status_code == 400
        assert "overlap" in second.json()["detail"]

    def test_vault_check_route(self, profile_env, vault_root):
        d = vault_root / "ok"
        d.mkdir()
        r = profile_env.client.post("/profiles/vault/check", json={"path": str(d)}, cookies=profile_env.cookies)
        assert r.status_code == 200
        assert r.json()["ok"] is True and r.json()["writable"] is True

    def test_vault_check_rejects_traversal(self, profile_env):
        r = profile_env.client.post("/profiles/vault/check", json={"path": "relative/path"}, cookies=profile_env.cookies)
        assert r.status_code == 200  # status endpoint reports, does not raise
        assert r.json()["ok"] is False

    def test_bind_and_unbind(self, profile_env, vault_root):
        created = profile_env.client.post(
            "/profiles", json={"name": "Alice", "pin": "123456"}, cookies=profile_env.cookies,
        )
        user_id = created.json()["user_id"]
        d = vault_root / "bound"
        d.mkdir()
        r = profile_env.client.put(
            f"/profiles/{user_id}/vault", json={"path": str(d)}, cookies=profile_env.cookies,
        )
        assert r.status_code == 200, r.text
        assert r.json()["vault"] == str(d.resolve())

        from server.profile_store import get_profile

        stored = get_profile(user_id, path=str(profile_env.profiles_path))
        assert stored.vault_path == str(d.resolve())

        # Unbind with an empty path.
        r = profile_env.client.put(
            f"/profiles/{user_id}/vault", json={"path": ""}, cookies=profile_env.cookies,
        )
        assert r.status_code == 200
        assert r.json()["vault"] is None
        assert get_profile(user_id, path=str(profile_env.profiles_path)).vault_path is None

    def test_bind_invalid_path_400(self, profile_env):
        created = profile_env.client.post(
            "/profiles", json={"name": "Alice", "pin": "123456"}, cookies=profile_env.cookies,
        )
        user_id = created.json()["user_id"]
        r = profile_env.client.put(
            f"/profiles/{user_id}/vault", json={"path": "relative/path"}, cookies=profile_env.cookies,
        )
        assert r.status_code == 400

    def test_manage_requires_operator(self, profile_env, vault_root):
        r = profile_env.client.get("/profiles/manage")
        assert r.status_code == 401

    def test_manage_lists_vaults(self, profile_env, vault_root):
        d = vault_root / "alice"
        d.mkdir()
        profile_env.client.post(
            "/profiles", json={"name": "Alice", "pin": "123456", "vault_path": str(d)},
            cookies=profile_env.cookies,
        )
        r = profile_env.client.get("/profiles/manage", cookies=profile_env.cookies)
        assert r.status_code == 200
        profiles = r.json()["profiles"]
        assert len(profiles) == 1
        assert profiles[0]["vault_path"] == str(d.resolve())
        assert profiles[0]["voice_enrolled"] is False
