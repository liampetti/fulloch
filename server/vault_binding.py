"""Operator-approved vault binding for household profiles.

The dashboard "use existing vault" flow binds a profile to a server directory
the operator has verified. Validation is deliberately strict, because a bound
vault is where a person's private facts and notes live:

* absolute paths only — relative paths and ``..`` traversal are refused;
* symbolic links in the bound path are refused (bind the real directory), so
  a link can never redirect writes elsewhere;
* overlap with the application's own state (``data/``, ``models/``), the
  shared notes root, or another profile's vault is refused — including
  binding an ancestor directory that would swallow them;
* a missing directory is allowed only when its parent exists (a Docker mount
  that is not yet attached must fail loudly here, never silently redirect
  writes to a fresh local path).

``vault_status`` powers the dashboard's read/write check before binding.
"""

import logging
import os
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

# Directory names that are never a vault, at any depth of the bound path.
RESERVED_NAMES = frozenset({".git", "node_modules", "__pycache__", ".venv", "venv"})


def _app_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _reserved_roots() -> list[Path]:
    """Application state directories a vault must never overlap."""
    root = _app_root()
    return [root / "data", root / "models"]


def _overlaps(candidate: Path, other: Path) -> bool:
    return candidate == other or candidate.is_relative_to(other) or other.is_relative_to(candidate)


def validate_vault_path(
    raw: str,
    *,
    other_vaults: Iterable[Path] = (),
    shared_root: Optional[Path] = None,
) -> Path:
    """Return the resolved, validated vault directory, or raise ``ValueError``.

    ``other_vaults`` are the vaults already bound to other profiles; binding
    the same directory (or an ancestor/descendant of it) twice would merge two
    people's private data and is refused.
    """
    text = (raw or "").strip()
    if not text:
        raise ValueError("Vault path is required")
    if len(text) > 4096:
        raise ValueError("Vault path is too long")
    if "\x00" in text:
        raise ValueError("Vault path contains invalid characters")

    path = Path(text).expanduser()
    if not path.is_absolute():
        raise ValueError("Vault path must be absolute")
    if any(part in RESERVED_NAMES for part in path.parts):
        raise ValueError("Vault path contains a reserved directory name")

    # abspath normalises ".." without following symlinks; resolve() does.
    # A difference means a link is involved somewhere in the path.
    plain = Path(os.path.abspath(path))
    resolved = path.resolve()
    if plain != resolved:
        raise ValueError("Vault path passes through a symbolic link; bind the real directory")

    if resolved.exists():
        if not resolved.is_dir():
            raise ValueError("Vault path is not a directory")
    elif not resolved.parent.exists():
        # Refuse to invent a tree: an unavailable mount must never silently
        # redirect writes to a freshly created local path.
        raise ValueError("Vault parent directory does not exist")

    blocked = list(_reserved_roots())
    if shared_root is not None:
        blocked.append(Path(shared_root))
    blocked.extend(Path(v) for v in other_vaults)
    for other in blocked:
        try:
            other_resolved = Path(other).resolve()
        except OSError:
            continue
        if _overlaps(resolved, other_resolved):
            raise ValueError("Vault overlaps a reserved or already-bound directory")

    return resolved


def vault_status(
    raw: str,
    *,
    other_vaults: Iterable[Path] = (),
    shared_root: Optional[Path] = None,
) -> dict:
    """Read/write status for the dashboard check step. Never raises."""
    try:
        resolved = validate_vault_path(raw, other_vaults=other_vaults, shared_root=shared_root)
    except ValueError as e:
        return {"ok": False, "error": str(e), "path": (raw or "").strip()}
    exists = resolved.is_dir()
    if exists:
        writable = os.access(resolved, os.W_OK) and os.access(resolved, os.X_OK)
    else:
        writable = resolved.parent.exists() and os.access(resolved.parent, os.W_OK)
    return {
        "ok": True,
        "path": str(resolved),
        "exists": exists,
        "writable": bool(writable),
        "error": None if writable else "Directory is not writable",
    }
