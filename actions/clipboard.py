"""
actions/clipboard.py — Clipboard actions for the Action Engine.

Actions registered:
  - copy_to_clipboard : Write text to the system clipboard.
  - get_clipboard     : Read the current clipboard contents.

Uses `pyperclip` for cross-platform clipboard access on macOS.
If pyperclip is not installed, actions return a graceful error result
instead of raising an ImportError.
"""

from __future__ import annotations

from actions.base import ActionResult, BaseAction


def _get_pyperclip():
    """Lazy import so a missing pyperclip doesn't crash the whole package."""
    try:
        import pyperclip
        return pyperclip
    except ImportError:
        return None


# ── copy_to_clipboard ─────────────────────────────────────────────────────────

class CopyToClipboardAction(BaseAction):
    """
    Write text to the system clipboard.

    Arguments:
        text (str): The text to copy.
    """

    name = "copy_to_clipboard"
    description = "Copy text to the system clipboard."

    def execute(self, arguments: dict) -> ActionResult:
        text: str = arguments.get("text", "").strip()
        if not text:
            # Try chained input
            text = str(arguments.get("__prev_output__", "")).strip()
        if not text:
            return ActionResult.fail("No text provided to copy.")

        pyperclip = _get_pyperclip()
        if pyperclip is None:
            # Fallback: use pbcopy on macOS
            try:
                import subprocess
                proc = subprocess.run(
                    ["pbcopy"],
                    input=text.encode("utf-8"),
                    check=True,
                )
                return ActionResult.ok(f"'{text}' copied to clipboard.")
            except Exception as e:  # noqa: BLE001
                return ActionResult.fail(
                    f"Clipboard unavailable (install pyperclip or check pbcopy): {e}"
                )

        try:
            pyperclip.copy(text)
            return ActionResult.ok(f"'{text}' copied to clipboard.")
        except Exception as e:  # noqa: BLE001
            return ActionResult.fail(f"Clipboard write failed: {e}")


# ── get_clipboard ─────────────────────────────────────────────────────────────

class GetClipboardAction(BaseAction):
    """
    Read the current clipboard contents.

    Arguments:
        (none)
    """

    name = "get_clipboard"
    description = "Read the current system clipboard contents."

    def execute(self, arguments: dict) -> ActionResult:
        pyperclip = _get_pyperclip()
        if pyperclip is None:
            # Fallback: pbpaste on macOS
            try:
                import subprocess
                result = subprocess.run(
                    ["pbpaste"],
                    capture_output=True,
                    text=True,
                )
                text = result.stdout.strip()
                return ActionResult.ok(text or "(clipboard is empty)")
            except Exception as e:  # noqa: BLE001
                return ActionResult.fail(
                    f"Clipboard unavailable (install pyperclip or check pbpaste): {e}"
                )

        try:
            text = pyperclip.paste()
            return ActionResult.ok(text or "(clipboard is empty)")
        except Exception as e:  # noqa: BLE001
            return ActionResult.fail(f"Clipboard read failed: {e}")


# ── Exports ───────────────────────────────────────────────────────────────────

ALL = [CopyToClipboardAction(), GetClipboardAction()]
