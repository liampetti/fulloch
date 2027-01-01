"""Markdown persistence and filename resolution for the shared notes root.

Raw Markdown, including YAML frontmatter, is preserved on read/append/save.
This module has no tool registrations or index/bridge imports: callers supply
the post-write hook so notifications happen only after successful persistence.
"""

import logging
import os
import re
import tempfile
import threading
from collections.abc import Callable, Iterable
from pathlib import Path

from core.satellite_context import current_conversation_id, get_current_assistant

from . import notes_root

logger = logging.getLogger(__name__)
FACTS_NOTE = "fulloch_facts"
REPORT_DIR = "fulloch-reports"
_SAFE_TITLE_RE = re.compile(r"[^a-z0-9]+")
_FACT_LINE_RE = re.compile(r"^-\s*\[(\d{4}-\d{2}-\d{2})\]\s*(.*)$")
_FACTS_LOCK = threading.Lock()


def slugify(title: str) -> str:
    return _SAFE_TITLE_RE.sub("-", title.strip().lower()).strip("-") or "note"


def chat_note_filter() -> Callable[[str], bool] | None:
    """Allow shared notes and generated reports owned by the current conversation."""
    chat_id = current_conversation_id.get()
    if chat_id is None:
        return None
    manager = getattr(get_current_assistant(), "thinking_jobs", None)
    jobs = manager.jobs_for_thread(conversation_id=chat_id) if manager else ()
    reports = {f"{job.note_id}.md" for job in jobs if job.note_id}
    return lambda path: not path.startswith(f"{REPORT_DIR}/") or path in reports


def iter_notes() -> Iterable[Path]:
    root = notes_root.get_notes_root()
    visible = chat_note_filter()
    return sorted(path for path in root.rglob("*.md")
                  if visible is None or visible(path.relative_to(root).as_posix()))


def find_note(query: str) -> Path | None:
    """Fuzzy-find a title: exact slug, slug substring, then raw substring."""
    if not query:
        return None
    slug = slugify(query)
    candidates = [path for path in iter_notes() if path.name != f"{FACTS_NOTE}.md"]
    for path in candidates:
        if path.stem.lower() == slug:
            return path
    for path in candidates:
        if slug and slug in path.stem.lower():
            return path
    for path in candidates:
        if query.lower() in path.stem.lower():
            return path
    return None


def read_markdown(path: Path, *, errors: str = "strict") -> str:
    return path.read_text(encoding="utf-8", errors=errors)


def write_markdown(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def append_markdown(path: Path, content: str) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(content)


def write_atomic(path: Path, content: str, *, prefix: str) -> None:
    """Replace a complete document without exposing partial content to readers."""
    body = content if content.endswith("\n") else content + "\n"
    fd, tmp = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(body)
        os.replace(tmp, path)
    except Exception:
        Path(tmp).unlink(missing_ok=True)
        raise


def facts_path() -> Path:
    return notes_root.get_notes_root() / f"{FACTS_NOTE}.md"


def append_fact(text: str, stamp: str, *, check=None) -> Path:
    """Serialize with dashboard edits, including any final duplicate check."""
    path = facts_path()
    with _FACTS_LOCK:
        content = read_markdown(path) if path.exists() else "# Long-term facts\n\n"
        if check is not None:
            check([match[2] for line in content.splitlines() if (match := _FACT_LINE_RE.match(line.strip()))])
        if not content.endswith("\n"):
            content += "\n"
        write_atomic(path, content + f"- [{stamp}] {text}\n", prefix=".facts-")
    return path


def list_facts() -> list[dict]:
    path = facts_path()
    if not path.exists():
        return []
    try:
        content = read_markdown(path)
    except OSError as error:
        logger.error("Failed to read facts: %s", error)
        return []
    out: list[dict] = []
    for line in content.splitlines():
        match = _FACT_LINE_RE.match(line.strip())
        if match:
            out.append({"index": len(out), "date": match[1], "text": match[2].strip()})
    return out


def edit_fact(index: int, text: str | None, *, after_write: Callable[[Path], None]) -> bool:
    """Update one fact, or delete it when text is None, retaining other lines."""
    path = facts_path()
    with _FACTS_LOCK:
        if not path.exists():
            return False
        try:
            content = read_markdown(path)
        except OSError as error:
            logger.error("Failed to read facts: %s", error)
            return False
        lines = content.splitlines()
        fact_index = -1
        for position, line in enumerate(lines):
            match = _FACT_LINE_RE.match(line.strip())
            if match:
                fact_index += 1
                if fact_index == index:
                    if text is None:
                        del lines[position]
                    else:
                        lines[position] = f"- [{match[1]}] {text}"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    write_atomic(path, "\n".join(lines), prefix=".facts-")
                    after_write(path)
                    return True
    return False


# ---------------------------------------------------------------------------
# Fact import — one-time copy of previously collected facts (household Phase 2).
#
# Accepts bounded UTF-8 Markdown, parses `- [YYYY-MM-DD] text` lines (dates and
# trailing `[until …]` markers are preserved verbatim), and merges only the
# confirmed entries atomically. The existing facts file is appended to, never
# overwritten, so an import can't destroy facts collected by voice or chat.
# ---------------------------------------------------------------------------

IMPORT_MAX_BYTES = 64 * 1024
IMPORT_MAX_FACTS = 500
_IMPORT_LIST_RE = re.compile(r"^[-*]\s+(.+)$")
_IMPORT_DATED_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2})\]\s*(.+)$")
_IMPORT_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _fact_key(text: str) -> str:
    """Normalization used for duplicate detection: case- and spacing-insensitive."""
    return " ".join((text or "").split()).casefold()


def parse_facts_markdown(markdown: str, today: str) -> dict:
    """Parse pasted Markdown into import candidates (pure; no storage access).

    Returns ``{"facts": [{"date", "text"}], "invalid": [str], "truncated": bool}``.

    Blank lines and ``#`` headings are structural and ignored. ``- ``/``* ``
    list items are fact candidates; a leading ``[YYYY-MM-DD]`` supplies the
    date and is preserved (including any ``[until …]`` in the text). Undated
    items get ``today``. Anything else — paragraphs, numbered lists, code —
    is reported as invalid so the preview can show what will be skipped.
    Duplicates within the import collapse to the first occurrence.
    """
    facts: list[dict] = []
    invalid: list[str] = []
    seen: set[str] = set()
    truncated = False
    lines = (markdown or "").splitlines()
    # Bound the scan well before the fact cap so pathological input can't
    # spin the parser; the byte cap is enforced by the route.
    if len(lines) > IMPORT_MAX_FACTS * 4:
        truncated = True
        lines = lines[: IMPORT_MAX_FACTS * 4]
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _IMPORT_LIST_RE.match(stripped)
        if not match:
            invalid.append(stripped)
            continue
        body = match.group(1).strip()
        dated = _IMPORT_DATED_RE.match(body)
        if dated:
            date, text = dated.group(1), dated.group(2).strip()
        else:
            date, text = today, body
        if not text:
            invalid.append(stripped)
            continue
        key = _fact_key(text)
        if key in seen:
            continue
        if len(facts) >= IMPORT_MAX_FACTS:
            truncated = True
            break
        seen.add(key)
        facts.append({"date": date, "text": text})
    return {"facts": facts, "invalid": invalid, "truncated": truncated}


def merge_facts(new_facts: list[dict], *, after_write: Callable[[Path], None] | None = None) -> dict:
    """Append confirmed facts atomically; never overwrite existing content.

    Entries already present (normalized comparison) are skipped, and the date
    must be a valid ``YYYY-MM-DD``. Returns ``{"added", "skipped", "path"}``.
    """
    path = facts_path()
    with _FACTS_LOCK:
        content = read_markdown(path) if path.exists() else "# Long-term facts\n\n"
        existing_norm: set[str] = set()
        for line in content.splitlines():
            match = _FACT_LINE_RE.match(line.strip())
            if match:
                existing_norm.add(_fact_key(match.group(2)))
        added_lines: list[str] = []
        skipped = 0
        for fact in new_facts or []:
            text = (fact.get("text") or "").strip()
            date = (fact.get("date") or "").strip()
            if not text or not _IMPORT_DATE_RE.match(date):
                continue
            key = _fact_key(text)
            if key in existing_norm:
                skipped += 1
                continue
            existing_norm.add(key)
            added_lines.append(f"- [{date}] {text}")
        if added_lines:
            if not content.endswith("\n"):
                content += "\n"
            write_atomic(path, content + "\n".join(added_lines) + "\n", prefix=".facts-")
        if after_write is not None and added_lines:
            after_write(path)
    return {"added": len(added_lines), "skipped": skipped, "path": str(path)}


def resolve_note_file(name: str) -> Path | None:
    """Resolve a dashboard name, rejecting traversal and the dedicated facts file."""
    name = (name or "").strip()
    if not name:
        return None
    candidate = (notes_root.get_notes_root() / name).with_suffix(".md").resolve()
    try:
        candidate.relative_to(notes_root.get_notes_root())
    except ValueError:
        return None
    if candidate.name == f"{FACTS_NOTE}.md":
        return None
    return candidate


def list_note_files() -> list[dict]:
    return [
        {
            "name": path.relative_to(notes_root.get_notes_root()).with_suffix("").as_posix(),
            "title": path.stem.replace("-", " "),
        }
        for path in iter_notes()
        if path.name != f"{FACTS_NOTE}.md"
    ]


def read_note_file(name: str) -> str | None:
    path = resolve_note_file(name)
    if path is None or not path.exists():
        return None
    try:
        return read_markdown(path)
    except OSError as error:
        logger.error("Failed to read note %s: %s", name, error)
        return None


def save_note_file(name: str, content: str, *, after_write: Callable[[Path], None]) -> bool:
    path = resolve_note_file(name)
    if path is None or not path.exists():
        return False
    try:
        write_atomic(path, content, prefix=".note-")
    except OSError as error:
        logger.error("Failed to save note %s: %s", name, error)
        return False
    after_write(path)
    return True
