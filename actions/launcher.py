"""
actions/launcher.py — Application-launch actions for the Action Engine.

Actions registered:
  - launch_app: Launch a named macOS application using `open -a`.

The app_map provides friendly aliases for common apps. Any unmapped name
is passed through title-cased so "slack" becomes "Slack", etc.
"""

from __future__ import annotations

import subprocess

from actions.base import ActionResult, BaseAction


# ── App alias map ──────────────────────────────────────────────────────────────

_APP_MAP: dict[str, str] = {
    "cursor":          "Cursor",
    "vscode":          "Visual Studio Code",
    "vs code":         "Visual Studio Code",
    "visual studio":   "Visual Studio Code",
    "chrome":          "Google Chrome",
    "google chrome":   "Google Chrome",
    "firefox":         "Firefox",
    "safari":          "Safari",
    "spotify":         "Spotify",
    "whatsapp":        "WhatsApp",
    "terminal":        "Terminal",
    "iterm":           "iTerm",
    "iterm2":          "iTerm",
    "finder":          "Finder",
    "notes":           "Notes",
    "calendar":        "Calendar",
    "slack":           "Slack",
    "discord":         "Discord",
    "figma":           "Figma",
    "postman":         "Postman",
    "notion":          "Notion",
    "xcode":           "Xcode",
}


def _resolve_app(name: str) -> str:
    """Map a friendly app name to its macOS application name."""
    key = name.lower().strip()
    return _APP_MAP.get(key, name.title())


# ── launch_app ────────────────────────────────────────────────────────────────

class LaunchAppAction(BaseAction):
    """
    Launch a macOS application by name.

    Arguments:
        app (str): The application name or alias (e.g. "chrome", "Cursor").
    """

    name = "launch_app"
    description = "Launch a named macOS application."

    def execute(self, arguments: dict) -> ActionResult:
        app_alias: str = arguments.get("app", "").strip()
        if not app_alias:
            return ActionResult.fail("No application name provided.")

        app_name = _resolve_app(app_alias)
        try:
            subprocess.run(
                ["open", "-a", app_name],
                check=True,
                capture_output=True,
            )
            return ActionResult.ok(f"{app_name} is open.")
        except subprocess.CalledProcessError:
            return ActionResult.fail(f"Couldn't open {app_name}.")


# ── Exports ───────────────────────────────────────────────────────────────────

ALL = [LaunchAppAction()]
