"""Small, owner-scoped collections for user-managed Insights settings."""

import json
import os
import threading
import uuid
from pathlib import Path

from core.satellite_context import current_user_identity

lock = threading.RLock()


def scope_id(identity):
    """Opaque to the dashboard. Only a mismatch guard, never authentication."""
    return f"profile:{identity.user_id.encode().hex()}:{identity.profile_revision}" if identity else "shared"


def directory():
    from server.household import config_path, household_enabled, people_dir

    identity = current_user_identity.get()
    if identity:
        return people_dir() / identity.user_id
    root = Path(os.environ.get("FULLOCH_NOTIFICATIONS", config_path().with_name("notifications.json"))).parent
    return root / "household-insights" if household_enabled() else root


def records(collection):
    with lock:
        try:
            rows = json.loads((directory() / f"{collection}.json").read_text(encoding="utf8"))
        except FileNotFoundError:
            return []
        except ValueError as exc:
            raise ValueError(f"Cannot read saved {collection}. Check the data file.") from exc
        if (not isinstance(rows, list)
                or any(not isinstance(row, dict) or not isinstance(row.get("id"), str) for row in rows)
                or len({row["id"] for row in rows}) != len(rows)):
            raise ValueError(f"Invalid saved {collection}. Check the data file.")
        return rows


def put(collection, value, identifier="", *, limit=50):
    """Create or replace one record. Only the server assigns new IDs."""
    with lock:
        rows = records(collection)
        if identifier:
            if not any(row["id"] == identifier for row in rows):
                raise ValueError("This item no longer exists.")
            rows = [row for row in rows if row["id"] != identifier]
        if value is not None:
            if len(rows) >= limit:
                raise ValueError(f"Remove an item first (limit {limit}).")
            value = {**value, "id": identifier or uuid.uuid4().hex}
            rows.append(value)
        path = directory() / f"{collection}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False), encoding="utf8")
        os.replace(temp, path)
        return value
