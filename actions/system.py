"""
actions/system.py — System-level actions for the Action Engine.

Actions registered:
  - get_system_stats : Report CPU, RAM, and optionally disk usage.
  - set_volume       : Set or adjust system audio volume on macOS.
  - get_volume       : Read the current system audio volume on macOS.
  - lock_screen      : Lock the macOS screen.
"""

from __future__ import annotations

import subprocess

from actions.base import ActionResult, BaseAction


# ── get_system_stats ──────────────────────────────────────────────────────────

class GetSystemStatsAction(BaseAction):
    """
    Report CPU and RAM usage (and optionally disk).

    Arguments:
        include_disk (bool): If True, also report disk usage. Default False.
    """

    name = "get_system_stats"
    description = "Report current CPU, RAM, and optionally disk usage."

    def execute(self, arguments: dict) -> ActionResult:
        try:
            import psutil
        except ImportError:
            return ActionResult.fail(
                "psutil is not installed. Run: pip install psutil"
            )

        cpu = psutil.cpu_percent(interval=0.1)
        ram = psutil.virtual_memory().percent
        include_disk = arguments.get("include_disk", False)

        if include_disk:
            disk = psutil.disk_usage("/").percent
            return ActionResult.ok(
                f"CPU is at {cpu}%, RAM is at {ram}%, and Disk is {disk}% full."
            )

        return ActionResult.ok(f"CPU is at {cpu}% and RAM is at {ram}%.")


# ── set_volume ────────────────────────────────────────────────────────────────

class SetVolumeAction(BaseAction):
    """
    Set or adjust macOS system audio volume via osascript.

    Arguments:
        level     (int):  Absolute volume level 0-100.
        direction (str):  'up' or 'down' (step by 10 if level not given).
    """

    name = "set_volume"
    description = "Set or adjust macOS system audio volume."
    _STEP = 10  # % change for relative up/down

    def execute(self, arguments: dict) -> ActionResult:
        level = arguments.get("level")
        direction = arguments.get("direction", "").lower()

        if level is not None:
            target = max(0, min(100, int(level)))
            return self._set_absolute(target)

        if direction == "up":
            return self._adjust(+self._STEP)
        if direction == "down":
            return self._adjust(-self._STEP)

        return ActionResult.fail("Provide 'level' (0-100) or 'direction' (up/down).")

    def _set_absolute(self, level: int) -> ActionResult:
        script = f"set volume output volume {level}"
        try:
            subprocess.run(["osascript", "-e", script], check=True, capture_output=True)
            return ActionResult.ok(f"Volume set to {level}%.")
        except subprocess.CalledProcessError as e:
            return ActionResult.fail(f"Could not set volume: {e}")

    def _adjust(self, delta: int) -> ActionResult:
        """Read current volume, then apply delta."""
        read_script = "output volume of (get volume settings)"
        try:
            result = subprocess.run(
                ["osascript", "-e", read_script],
                check=True, capture_output=True, text=True,
            )
            current = int(result.stdout.strip())
        except (subprocess.CalledProcessError, ValueError):
            current = 50  # safe fallback

        target = max(0, min(100, current + delta))
        return self._set_absolute(target)


# ── get_volume ────────────────────────────────────────────────────────────────

class GetVolumeAction(BaseAction):
    """Read the current macOS system audio volume."""

    name = "get_volume"
    description = "Read the current system audio volume."

    def execute(self, arguments: dict) -> ActionResult:
        script = "output volume of (get volume settings)"
        try:
            result = subprocess.run(
                ["osascript", "-e", script],
                check=True, capture_output=True, text=True,
            )
            level = result.stdout.strip()
            return ActionResult.ok(f"Volume is at {level}%.")
        except subprocess.CalledProcessError as e:
            return ActionResult.fail(f"Could not read volume: {e}")


# ── lock_screen ───────────────────────────────────────────────────────────────

class LockScreenAction(BaseAction):
    """Lock the macOS screen via the built-in screensaver mechanism."""

    name = "lock_screen"
    description = "Lock the macOS screen."

    def execute(self, arguments: dict) -> ActionResult:
        # macOS 12+: pmset displaysleepnow is the most reliable lock method.
        # Fallback: screensaver via osascript.
        for cmd in (
            ["pmset", "displaysleepnow"],
            ["osascript", "-e", 'tell application "System Events" to start current screen saver'],
        ):
            try:
                subprocess.run(cmd, check=True, capture_output=True)
                return ActionResult.ok("Screen locked.")
            except subprocess.CalledProcessError:
                continue

        return ActionResult.fail("Could not lock the screen.")


# ── Exports ───────────────────────────────────────────────────────────────────

ALL = [
    GetSystemStatsAction(),
    SetVolumeAction(),
    GetVolumeAction(),
    LockScreenAction(),
]
