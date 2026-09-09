"""
actions/datetime.py — Date and time actions for the Action Engine.

Actions registered:
  - get_time : Return the current local time as a spoken string.
  - get_date : Return today's date as a spoken string.

Wraps the same logic as tools/datetime_tool.py but adapted to the
BaseAction interface for full Action Engine integration.
"""

from __future__ import annotations

from datetime import datetime

from actions.base import ActionResult, BaseAction


# ── Helpers ───────────────────────────────────────────────────────────────────

def _ordinal(n: int) -> str:
    """Return integer with ordinal suffix: 1 -> '1st', 11 -> '11th', etc."""
    if 11 <= (n % 100) <= 13:
        suffix = "th"
    else:
        suffix = ["th", "st", "nd", "rd", "th"][min(n % 10, 4)]
    return f"{n}{suffix}"


# ── get_time ──────────────────────────────────────────────────────────────────

class GetTimeAction(BaseAction):
    """Return the current local time as a spoken string."""

    name = "get_time"
    description = "Tell the current local time."

    def execute(self, arguments: dict) -> ActionResult:
        now = datetime.now()
        time_str = now.strftime("%-I:%M %p")
        return ActionResult.ok(f"It's {time_str}.")


# ── get_date ──────────────────────────────────────────────────────────────────

class GetDateAction(BaseAction):
    """Return today's date as a spoken string."""

    name = "get_date"
    description = "Tell today's date."

    def execute(self, arguments: dict) -> ActionResult:
        now = datetime.now()
        day = _ordinal(now.day)
        date_str = now.strftime(f"%B {day}, %Y")
        return ActionResult.ok(f"Today is {date_str}.")


# ── Exports ───────────────────────────────────────────────────────────────────

ALL = [GetTimeAction(), GetDateAction()]
