"""
actions/filesystem.py — Filesystem actions for the Action Engine.

Actions registered:
  - list_directory : List files and folders in a given path.
  - open_file      : Open a file with the system default application.
  - read_file      : Read and return the text content of a file.

Safety:
  All path arguments are resolved relative to the user's home directory.
  Absolute paths outside the home directory are rejected to prevent
  accidental access to system-critical locations.
"""

from __future__ import annotations

import os
from pathlib import Path

from actions.base import ActionResult, BaseAction


# ── Safety helper ─────────────────────────────────────────────────────────────

_HOME = Path.home()

def _safe_path(raw: str) -> tuple[Path, str | None]:
    """
    Resolve raw path and validate it is within the user's home directory.

    Returns:
        (resolved_path, error_string_or_None)
    """
    if not raw or raw in ("~", ""):
        return _HOME, None

    expanded = Path(raw).expanduser().resolve()

    # Reject paths that escape home
    try:
        expanded.relative_to(_HOME)
    except ValueError:
        return expanded, f"Access denied: path is outside home directory ({_HOME})."

    return expanded, None


# ── list_directory ────────────────────────────────────────────────────────────

class ListDirectoryAction(BaseAction):
    """
    List files and folders in a directory.

    Arguments:
        path (str): Directory path (default: home directory).
    """

    name = "list_directory"
    description = "List files and folders in a directory."

    def execute(self, arguments: dict) -> ActionResult:
        raw = arguments.get("path", "~")
        path, err = _safe_path(raw)
        if err:
            return ActionResult.fail(err)

        if not path.exists():
            return ActionResult.fail(f"Path does not exist: {path}")
        if not path.is_dir():
            return ActionResult.fail(f"Not a directory: {path}")

        try:
            entries = sorted(path.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
            dirs  = [f"📁 {e.name}" for e in entries if e.is_dir()]
            files = [f"📄 {e.name}" for e in entries if e.is_file()]
            all_entries = dirs + files
            if not all_entries:
                return ActionResult.ok(f"{path} is empty.")
            summary = "\n".join(all_entries[:20])  # Cap to 20 for TTS sanity
            if len(all_entries) > 20:
                summary += f"\n… and {len(all_entries) - 20} more."
            return ActionResult.ok(summary)
        except PermissionError:
            return ActionResult.fail(f"Permission denied: {path}")


# ── open_file ─────────────────────────────────────────────────────────────────

class OpenFileAction(BaseAction):
    """
    Open a file with the system default application.

    Arguments:
        path (str): File path to open.
    """

    name = "open_file"
    description = "Open a file with the default app."

    def execute(self, arguments: dict) -> ActionResult:
        import subprocess

        raw = arguments.get("path", "")
        if not raw:
            return ActionResult.fail("No file path provided.")

        path, err = _safe_path(raw)
        if err:
            return ActionResult.fail(err)
        if not path.exists():
            return ActionResult.fail(f"File not found: {path}")

        try:
            subprocess.run(["open", str(path)], check=True, capture_output=True)
            return ActionResult.ok(f"Opened {path.name}.")
        except subprocess.CalledProcessError as e:
            return ActionResult.fail(f"Couldn't open file: {e}")


# ── read_file ─────────────────────────────────────────────────────────────────

class ReadFileAction(BaseAction):
    """
    Read and return the text content of a file (first 500 chars).

    Arguments:
        path (str): File path to read.
    """

    name = "read_file"
    description = "Read text content from a file."
    _MAX_CHARS = 500

    def execute(self, arguments: dict) -> ActionResult:
        raw = arguments.get("path", "")
        if not raw:
            return ActionResult.fail("No file path provided.")

        path, err = _safe_path(raw)
        if err:
            return ActionResult.fail(err)
        if not path.exists():
            return ActionResult.fail(f"File not found: {path}")
        if not path.is_file():
            return ActionResult.fail(f"Not a file: {path}")

        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except PermissionError:
            return ActionResult.fail(f"Permission denied: {path}")
        except Exception as e:  # noqa: BLE001
            return ActionResult.fail(f"Could not read file: {e}")

        if len(content) > self._MAX_CHARS:
            content = content[: self._MAX_CHARS] + "…"

        return ActionResult.ok(content)


# ── Exports ───────────────────────────────────────────────────────────────────

ALL = [ListDirectoryAction(), OpenFileAction(), ReadFileAction()]
