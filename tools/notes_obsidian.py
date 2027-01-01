"""Obsidian bridge transport, independent of voice policy and tool registration."""

import queue
from pathlib import Path

_command_queue: queue.Queue | None = None


def set_command_queue(commands: queue.Queue | None) -> None:
    global _command_queue
    _command_queue = commands


def send_command(command: dict) -> bool:
    """Send an active-editor operation without blocking the caller."""
    from server.household import household_enabled

    if household_enabled():
        # The Obsidian bridge is one shared editor with no notion of who is
        # connected; household mode keeps unscoped editor commands (opening a
        # private note, inserting at someone's cursor) out of it until the
        # bridge can carry ownership.
        return False
    commands = _command_queue
    if commands is None:
        return False
    try:
        commands.put_nowait(command)
    except queue.Full:
        return False
    return True


def open_file(path: Path) -> None:
    """Best-effort navigation after a write; bridge failure must not fail a save."""
    try:
        send_command({"type": "open_file", "path": str(path)})
    except Exception:
        pass
