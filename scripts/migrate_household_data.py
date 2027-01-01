#!/usr/bin/env python3
"""Optionally claim a single-user installation's notes onto one profile.

Enabling household mode (``household.enabled`` in config.yml) does NOT
require migration: the general household store — the configured notes root
and the conversation database beside config.yml — keeps serving every
context that is not signed in or matched by voice, exactly as in
single-user mode. Profiles only add private stores on top; nothing is
stranded and no data is partitioned away.

This script is an OPTIONAL convenience for an operator who wants one
person's private vault seeded with the household's existing notes (and
household mode switched on in the same pass):

* the operator names the one profile that claims the notes (or starts
  clean) — ownership is never inferred from a name fact;
* the proposed binding is recorded and pre-validated before anything
  moves, then household mode is enabled **last**;
* a clean failure rolls the installation back to its original state;
  re-running resumes a recorded plan or reports a committed one.

The shared conversation database is never touched: it stays the general
household store for unidentified context, and each profile's private chat
history starts fresh. Never merges stores, never deletes an external
vault, never writes a PIN into the record. Stop the dashboard before
running — this script does not coordinate with a live server. Run it from
the project root:

    python scripts/migrate_household_data.py --name "Alice" --pin 123456
    python scripts/migrate_household_data.py --user-id <id> --vault /mnt/obsidian
    python scripts/migrate_household_data.py --name "Alice" --pin 123456 --clean

Notes handling (default: copy the global root into the profile's vault):
``--clean`` leaves it unassigned, ``--vault PATH`` binds an existing
external vault in place (the default ``data/notes`` overlaps reserved app
state and can only be copied).
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

# Run from anywhere: the app packages live at the repository root.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import yaml  # noqa: E402

from server import config_store, household, profile_store, vault_binding  # noqa: E402
from server.profile_sessions import revoke_all_user_sessions  # noqa: E402

RECORD_NAME = "household_migration.json"
RECORD_VERSION = 1


class MigrationError(RuntimeError):
    """A migration precondition failed or a step failed and was rolled back."""


# --------------------------------------------------------------------------
# Paths and the migration record
# --------------------------------------------------------------------------


def resolve_config_path(cli_value: Optional[str] = None) -> Path:
    return Path(
        cli_value
        or os.environ.get("FULLOCH_CONFIG_PATH")
        or str(_ROOT / "data" / "config.yml")
    ).expanduser()


def _load_config(cfg_path: Path) -> dict:
    try:
        with open(cfg_path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}


def notes_root_of(cfg: dict) -> Path:
    """The configured global notes root, resolved exactly like the app does."""
    notes_cfg = cfg.get("notes") or {}
    raw = notes_cfg.get("path", "./data/notes")
    return Path(raw).expanduser().resolve()


def legacy_db_path(cfg_path: Path) -> Path:
    env = os.environ.get("FULLOCH_CONVERSATION_DB")
    if env:
        return Path(env).expanduser().resolve()
    return (Path(cfg_path).parent / "conversations.sqlite3").resolve()


def record_path(cfg_path: Path) -> Path:
    return Path(cfg_path).parent / RECORD_NAME


def _write_record(cfg_path: Path, record: dict) -> None:
    p = record_path(cfg_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".household_migration-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
            f.write("\n")
        os.replace(tmp, str(p))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_record(cfg_path: Path) -> Optional[dict]:
    p = record_path(cfg_path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MigrationError(f"migration record {p} is unreadable: {exc}") from exc


# --------------------------------------------------------------------------
# Planning — validation only, except for creating the claimed profile
# --------------------------------------------------------------------------


def _profiles_path() -> str:
    return profile_store.DEFAULT_PATH


def _other_vaults(claimed: str) -> list:
    out = []
    for user_id, data in profile_store.load(_profiles_path()).items():
        if user_id == claimed:
            continue
        bound = data.get("vault_path")
        out.append(Path(bound) if bound else household.default_vault(user_id))
    return out


def prepare(cfg_path: Path, *, user_id: Optional[str], name: Optional[str],
            pin: Optional[str], vault: Optional[str], clean: bool) -> dict:
    """Validate everything and record the proposed bindings (no data moves).

    Creates the claimed profile when ``--name``/``--pin`` are given, so the
    record always references a real profile. The PIN itself is never
    written to the record. The shared conversation database is left in
    place: it remains the general household store.
    """
    cfg = _load_config(cfg_path)
    if (cfg.get("household") or {}).get("enabled") is True:
        raise MigrationError(
            "household mode is already enabled; this migration only runs on a "
            "single-user installation (and re-running a committed migration is a no-op)"
        )
    if user_id and (name or pin):
        raise MigrationError("--user-id claims data for an existing profile; --name/--pin create a new one — pick one")
    if user_id and (vault or clean):
        raise MigrationError("--user-id cannot be combined with --vault or --clean")
    if not user_id and not (name and pin):
        raise MigrationError("claim data with --name and --pin (creates a profile) or --user-id (existing profile)")
    if clean and vault:
        raise MigrationError("--clean and --vault are mutually exclusive")

    # Resolve or create the claiming profile.
    if user_id:
        profile = profile_store.get_profile(user_id, path=_profiles_path())
        if profile is None:
            raise MigrationError(f"no profile with user id {user_id}")
        if not profile.enabled:
            raise MigrationError(f"profile {profile.name} is disabled")
        created_here = False
    else:
        profile = profile_store.create_profile(name, pin, path=_profiles_path())
        created_here = True

    notes_root = notes_root_of(cfg)
    db = legacy_db_path(cfg_path)
    bound_vault = Path(profile.vault_path) if profile.vault_path else None
    target_vault = bound_vault if bound_vault else household.default_vault(profile.user_id)

    # Notes action: pre-flight every refusal *before* any mutation.
    notes_action = "clean" if clean else ("bind" if vault else "copy")
    notes_note = ""
    if notes_action == "copy" and not notes_root.is_dir():
        notes_action, notes_note = "clean", "global notes root does not exist; nothing to claim"
    if notes_action == "copy":
        if target_vault.exists() and any(target_vault.iterdir()):
            raise MigrationError(
                f"the destination vault {target_vault} already holds files; "
                "migration never merges two stores (clean it or bind an external vault instead)"
            )
    if notes_action == "bind":
        # In-place reuse is the documented migration path, so the shared
        # root is *not* passed as an overlap blocker here; reserved app
        # state (data/, models/) and other profiles' vaults still are.
        resolved = vault_binding.validate_vault_path(vault, other_vaults=_other_vaults(profile.user_id))
        vault = str(resolved)

    # The shared database is never claimed: it stays the general household
    # store for unidentified context. Recorded for transparency only.
    db_note = (
        "no shared conversation database exists yet"
        if not db.exists()
        else "the shared database stays the general household store"
    )

    plan = {
        "version": RECORD_VERSION,
        "status": "planned",
        "created_at": time.time(),
        "config": str(cfg_path),
        "profile": {
            "user_id": profile.user_id,
            "name": profile.name,
            "created_here": created_here,
            "original_vault_path": profile.vault_path,
        },
        "notes": {
            "action": notes_action,
            "source": str(notes_root),
            "target": str(target_vault) if notes_action != "clean" else None,
            "bind_path": vault if notes_action == "bind" else None,
            "file_count": sum(1 for p in notes_root.rglob("*") if p.is_file())
            if notes_root.is_dir() else 0,
            "note": notes_note,
        },
        "database": {
            "action": "leave",
            "source": str(db),
            "target": None,
            "size_bytes": db.stat().st_size if db.exists() else 0,
            "note": db_note,
        },
        "steps_done": [],
    }
    _write_record(cfg_path, plan)
    return plan


# --------------------------------------------------------------------------
# Execution — each step idempotent-enough to resume, rollback on failure
# --------------------------------------------------------------------------


def _mark(cfg_path: Path, plan: dict, step: str) -> None:
    if step not in plan["steps_done"]:
        plan["steps_done"].append(step)
        _write_record(cfg_path, plan)


def _copy_notes(plan: dict) -> None:
    source = Path(plan["notes"]["source"])
    target = Path(plan["notes"]["target"])
    staging = target.parent / (target.name + ".migrate-staging")
    if staging.exists():
        shutil.rmtree(staging)  # a crashed earlier attempt; redo from scratch
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not any(target.iterdir()):
        target.rmdir()  # empty placeholder: replace it with the copy
    shutil.copytree(source, staging)
    os.replace(staging, target)


def _bind_vault(plan: dict) -> None:
    profile_store.update_profile(
        plan["profile"]["user_id"],
        vault_path=plan["notes"]["bind_path"],
        path=_profiles_path(),
    )


def _enable_household(cfg_path: Path) -> None:
    def mutate(doc):
        section = doc.get("household")
        if not isinstance(section, dict):
            section = {}
            doc["household"] = section
        section["enabled"] = True

    config_store.mutate_config(mutate, path=str(cfg_path))


def _rollback(cfg_path: Path, plan: dict) -> None:
    """Undo completed steps, newest first. Best effort; never raises.

    Each undone step is also removed from ``steps_done`` so a resumed run
    actually re-performs it — otherwise the record would claim completed
    work that the rollback just reversed.
    """
    done = set(plan.get("steps_done", []))
    user_id = plan["profile"]["user_id"]
    try:
        if "vault-binding" in done:
            profile_store.update_profile(
                user_id, vault_path=plan["profile"]["original_vault_path"], path=_profiles_path(),
            )
            plan["steps_done"].remove("vault-binding")
        if "notes-copy" in done and plan["notes"]["target"]:
            target = Path(plan["notes"]["target"])
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True, exist_ok=True)
            plan["steps_done"].remove("notes-copy")
    except Exception:
        import logging

        logging.getLogger(__name__).exception("rollback of the household migration hit an error")


def execute(cfg_path: Path, plan: dict) -> dict:
    """Run the recorded plan; household mode is enabled last."""
    try:
        if "notes-copy" not in plan["steps_done"] and plan["notes"]["action"] == "copy":
            _copy_notes(plan)
            _mark(cfg_path, plan, "notes-copy")
        if "vault-binding" not in plan["steps_done"] and plan["notes"]["action"] == "bind":
            _bind_vault(plan)
            _mark(cfg_path, plan, "vault-binding")
        if "sessions-revoked" not in plan["steps_done"]:
            revoke_all_user_sessions(user_id=plan["profile"]["user_id"])
            _mark(cfg_path, plan, "sessions-revoked")
        if "household" not in plan["steps_done"]:
            _enable_household(cfg_path)
            _mark(cfg_path, plan, "household")
    except Exception as exc:
        _rollback(cfg_path, plan)
        plan["status"] = "failed"
        _write_record(cfg_path, plan)
        raise MigrationError(
            f"migration failed ({exc}); rolled back to the original single-user state. "
            "Fix the cause and re-run to resume the recorded plan."
        ) from exc
    plan["status"] = "committed"
    plan["committed_at"] = time.time()
    _write_record(cfg_path, plan)
    return plan


def migrate(cfg_path: Path, *, user_id: Optional[str] = None, name: Optional[str] = None,
            pin: Optional[str] = None, vault: Optional[str] = None, clean: bool = False) -> dict:
    """Plan (or resume), execute and commit; returns the final record."""
    record = _read_record(cfg_path)
    if record is not None:
        if record.get("status") == "committed":
            return record
        if (record.get("database") or {}).get("action") == "move":
            raise MigrationError(
                "the recorded plan was made under an older model that moved the "
                "legacy conversation database; that database is now the general "
                "household store and is never moved. Delete "
                f"{RECORD_NAME} beside config.yml and re-plan to continue."
            )
        plan = record  # resume: the recorded plan was pre-validated already
    else:
        plan = prepare(cfg_path, user_id=user_id, name=name, pin=pin,
                       vault=vault, clean=clean)
    return execute(cfg_path, plan)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _summarize(plan: dict) -> str:
    p = plan["profile"]
    n = plan["notes"]
    d = plan["database"]
    lines = [
        f"Profile:  {p['name']} ({p['user_id']})"
        + (" — created for this migration" if p["created_here"] else " — existing profile"),
        f"Notes:    {n['action']}",
    ]
    if n["action"] == "copy":
        lines.append(f"          {n['source']} -> {n['target']} ({n['file_count']} files)")
    elif n["action"] == "bind":
        lines.append(f"          bind {n['bind_path']} in place")
    else:
        lines.append(f"          left unassigned ({n['note'] or 'operator choice'})"
                     if n["note"] else "          left unassigned")
    lines.append(f"Database: shared ({d['note']})")
    lines.append("Household mode is enabled last, after everything above succeeded.")
    return "\n".join(lines)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", help="display name of the profile that claims the existing data")
    ap.add_argument("--pin", help="six-digit PIN for the new profile (never stored in the record)")
    ap.add_argument("--user-id", help="claim the data for an existing profile instead of creating one")
    ap.add_argument("--vault", help="bind an existing external vault in place instead of copying notes")
    ap.add_argument("--clean", action="store_true", help="start the profile clean; leave the global notes root unassigned")
    ap.add_argument("--config", help="path to config.yml (default: $FULLOCH_CONFIG_PATH or ./data/config.yml)")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    args = ap.parse_args(argv)

    cfg_path = resolve_config_path(args.config)
    if not cfg_path.exists():
        print(f"error: config not found: {cfg_path}", file=sys.stderr)
        return 1

    existing = _read_record(cfg_path)
    if existing is not None and existing.get("status") == "committed":
        print(
            f"Household migration already committed on {time.strftime('%Y-%m-%d %H:%M', time.localtime(existing.get('committed_at', 0)))} "
            f"for profile {existing['profile']['name']} — nothing to do."
        )
        return 0

    try:
        if existing is not None:
            plan = existing
            print("Resuming the recorded migration plan:")
        else:
            plan = prepare(
                cfg_path, user_id=args.user_id, name=args.name, pin=args.pin,
                vault=args.vault, clean=args.clean,
            )
        print(_summarize(plan))
    except (MigrationError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if not args.yes:
        try:
            answer = input("Proceed? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            print("Aborted; nothing was moved.")
            return 0

    try:
        plan = migrate(cfg_path)
    except MigrationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Migration committed for {plan['profile']['name']}. Household mode is now enabled.")
    print("Old sessions for the profile were revoked; sign in with the PIN.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
