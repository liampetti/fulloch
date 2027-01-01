"""Household data claim: optional notes claim, pre-validated plan, safe cutover.

Enabling household mode requires no migration — the general household store
(the global notes root and the shared conversation database) keeps serving
unidentified context exactly as in single-user mode.
``scripts/migrate_household_data.py`` is the OPTIONAL operator convenience
that seeds one profile's vault with the household's existing notes and
enables household mode last. These tests cover the claim, the clean start,
the in-place external vault, the refusals (already enabled, merge attempts,
stale move-plans), the rollback-and-resume path and the CLI exit codes. The
shared database is never moved: it stays the general household store.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import migrate_household_data as mig  # noqa: E402

from server import household, profile_store  # noqa: E402
from server.conversations import ConversationStore  # noqa: E402


def _seed_install(tmp_path: Path) -> SimpleNamespace:
    """A single-user install: global notes root + legacy conversation DB."""
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "fulloch_facts.md").write_text("- [2026-01-01] LEGACY-FACT\n")
    (notes / "note.md").write_text("# Legacy note\n")
    cfg = tmp_path / "config.yml"
    cfg.write_text(f"general: {{}}\nnotes:\n  path: {notes}\n")
    legacy = tmp_path / "conversations.sqlite3"
    store = ConversationStore(str(legacy))
    store.append({"role": "user", "content": "LEGACY-CHAT", "ts": 1, "source": "text"})
    return SimpleNamespace(cfg=cfg, notes=notes, legacy=legacy, tmp=tmp_path)


@pytest.fixture
def mig_env(tmp_path, monkeypatch):
    env = _seed_install(tmp_path)
    # The app resolves these relative to the project root; point them at tmp.
    monkeypatch.setattr(profile_store, "DEFAULT_PATH", str(tmp_path / "profiles.json"))
    monkeypatch.setattr(household, "PEOPLE_DIR", tmp_path / "people")
    return env


def _config(mig_env):
    return yaml.safe_load(mig_env.cfg.read_text()) or {}


def _profiles(mig_env):
    return profile_store.load(str(mig_env.tmp / "profiles.json"))


def _get_profile(mig_env, user_id):
    # get_profile's default path is captured at import time; always be explicit.
    return profile_store.get_profile(user_id, path=str(mig_env.tmp / "profiles.json"))


def _db_events(path):
    events, _ = ConversationStore(str(path)).active()
    return events


class TestClaimMigration:
    def test_copy_mode_claims_data_and_enables_household_last(self, mig_env):
        rec = mig.migrate(mig_env.cfg, name="Alice", pin="123456")
        assert rec["status"] == "committed"

        profile = _get_profile(mig_env, rec["profile"]["user_id"])
        assert profile.name == "Alice"

        # Notes copied into the profile vault; the source stays untouched.
        vault = household.default_vault(profile.user_id)
        assert (vault / "fulloch_facts.md").read_text().startswith("- [2026-01-01] LEGACY-FACT")
        assert (mig_env.notes / "fulloch_facts.md").exists()

        # The shared database stays the general household store — untouched,
        # and no private database was created for the profile.
        assert mig_env.legacy.exists()
        assert any(e["content"] == "LEGACY-CHAT" for e in _db_events(mig_env.legacy))
        assert not household.user_db_path(profile.user_id).exists()

        # Household mode is on — and only after everything above succeeded.
        assert _config(mig_env)["household"]["enabled"] is True
        # The record never holds the PIN.
        assert "pin" not in json.dumps(rec).lower()

    def test_clean_start_leaves_legacy_data_unassigned(self, mig_env):
        rec = mig.migrate(mig_env.cfg, name="Bob", pin="654321", clean=True)
        assert rec["status"] == "committed"
        assert rec["notes"]["action"] == "clean"
        assert rec["database"]["action"] == "leave"
        # Legacy data is still where it was — untouched, unassigned.
        assert (mig_env.notes / "fulloch_facts.md").exists()
        assert mig_env.legacy.exists()
        assert _config(mig_env)["household"]["enabled"] is True

    def test_bind_vault_reuses_an_external_vault_in_place(self, mig_env):
        ext = mig_env.tmp / "external-vault"
        ext.mkdir()
        (ext / "mine.md").write_text("external content")
        rec = mig.migrate(mig_env.cfg, name="Carol", pin="111222", vault=str(ext))
        profile = _get_profile(mig_env, rec["profile"]["user_id"])
        assert Path(profile.vault_path) == ext.resolve()
        assert (ext / "mine.md").read_text() == "external content"
        # Nothing was copied into a separate default vault.
        assert not household.default_vault(profile.user_id).exists()
        # The shared database still stays put.
        assert mig_env.legacy.exists()
        assert not household.user_db_path(profile.user_id).exists()

    def test_existing_profile_claims_without_creating(self, mig_env):
        existing = profile_store.create_profile("Dave", "333444", path=str(mig_env.tmp / "profiles.json"))
        rec = mig.migrate(mig_env.cfg, user_id=existing.user_id)
        assert rec["profile"]["user_id"] == existing.user_id
        assert rec["profile"]["created_here"] is False
        assert len(_profiles(mig_env)) == 1
        assert not household.user_db_path(existing.user_id).exists()
        assert _config(mig_env)["household"]["enabled"] is True


class TestRefusals:
    def test_refuses_when_household_already_enabled(self, mig_env):
        mig_env.cfg.write_text(mig_env.cfg.read_text() + "\nhousehold:\n  enabled: true\n")
        with pytest.raises(mig.MigrationError, match="already enabled"):
            mig.migrate(mig_env.cfg, name="Alice", pin="123456")
        assert _profiles(mig_env) == {}  # nothing was created

    def test_refuses_to_merge_into_a_nonempty_vault(self, mig_env):
        existing = profile_store.create_profile("Erin", "555666", path=str(mig_env.tmp / "profiles.json"))
        vault = household.default_vault(existing.user_id)
        vault.mkdir(parents=True)
        (vault / "someone-elses.md").write_text("do not merge")
        with pytest.raises(mig.MigrationError, match="never merges"):
            mig.migrate(mig_env.cfg, user_id=existing.user_id)
        # Nothing moved; the vault content is untouched.
        assert (vault / "someone-elses.md").exists()
        assert mig_env.legacy.exists()

    def test_refuses_ambiguous_profile_options(self, mig_env):
        with pytest.raises(mig.MigrationError):
            mig.migrate(mig_env.cfg)  # neither --name/--pin nor --user-id
        with pytest.raises(mig.MigrationError):
            mig.migrate(mig_env.cfg, name="A", pin="123456", clean=True, vault="/x")

    def test_committed_migration_is_a_noop(self, mig_env):
        first = mig.migrate(mig_env.cfg, name="Alice", pin="123456")
        second = mig.migrate(mig_env.cfg)  # resume/committed path: no options
        assert second["status"] == "committed"
        assert second["profile"]["user_id"] == first["profile"]["user_id"]
        assert len(_profiles(mig_env)) == 1


class TestRollbackAndResume:
    def test_failure_rolls_back_everything_and_rerun_resumes(self, mig_env, monkeypatch):
        def boom(plan):
            raise OSError("disk on fire")

        with monkeypatch.context() as m:
            m.setattr(mig, "_copy_notes", boom)
            with pytest.raises(mig.MigrationError, match="rolled back"):
                mig.migrate(mig_env.cfg, name="Alice", pin="123456")

            # Household mode was NOT enabled (it goes last)...
            assert not (_config(mig_env).get("household") or {}).get("enabled")
            # ...the shared database never left (it is never moved)...
            assert mig_env.legacy.exists()
            # ...and the failed notes copy left no vault content behind.
            rec = json.loads(mig.record_path(mig_env.cfg).read_text())
            assert rec["status"] == "failed"
            vault = household.default_vault(rec["profile"]["user_id"])
            assert not (vault / "fulloch_facts.md").exists()
            # The profile itself remains (an empty profile is harmless and
            # makes the resume deterministic).
            assert _get_profile(mig_env, rec["profile"]["user_id"]) is not None

        # Re-running resumes the recorded plan with the same profile.
        rec2 = mig.migrate(mig_env.cfg)
        assert rec2["status"] == "committed"
        assert rec2["profile"]["user_id"] == rec["profile"]["user_id"]
        assert mig_env.legacy.exists()
        assert (vault / "fulloch_facts.md").exists()
        assert _config(mig_env)["household"]["enabled"] is True

    def test_stale_move_record_is_refused(self, mig_env):
        """Plans recorded under the old model (DB move) must not run: the
        shared database is now the general household store."""
        record = {
            "version": mig.RECORD_VERSION,
            "status": "planned",
            "created_at": 0.0,
            "config": str(mig_env.cfg),
            "profile": {"user_id": "ghost", "name": "Alice", "created_here": False,
                        "original_vault_path": None},
            "notes": {"action": "clean", "source": None, "target": None,
                      "bind_path": None, "file_count": 0, "note": ""},
            "database": {"action": "move", "source": str(mig_env.legacy),
                         "target": str(mig_env.tmp / "elsewhere.sqlite3"),
                         "size_bytes": 1, "note": ""},
            "steps_done": [],
        }
        mig.record_path(mig_env.cfg).write_text(json.dumps(record))

        with pytest.raises(mig.MigrationError, match="older model"):
            mig.migrate(mig_env.cfg)

        # Nothing was touched.
        assert mig_env.legacy.exists()
        assert _profiles(mig_env) == {}
        assert not (_config(mig_env).get("household") or {}).get("enabled")


class TestCli:
    def test_exit_codes_and_committed_message(self, mig_env, capsys):
        rc = mig.main(["--config", str(mig_env.cfg), "--name", "Alice", "--pin", "123456", "--yes"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "committed" in out.lower()

        rc2 = mig.main(["--config", str(mig_env.cfg)])
        assert rc2 == 0
        assert "already committed" in capsys.readouterr().out

    def test_missing_config_is_an_error(self, mig_env, capsys):
        rc = mig.main(["--config", str(mig_env.tmp / "nope.yml"), "--name", "A", "--pin", "123456", "--yes"])
        assert rc == 1
        assert "config not found" in capsys.readouterr().err
