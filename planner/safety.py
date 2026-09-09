"""
planner/safety.py — SafetyChecker for evaluating execution risk.

Assigns risk levels (LOW, MEDIUM, HIGH) to execution steps based on
their action type and arguments, and sets overall plan properties.
"""

from __future__ import annotations

import re

from planner.planner import ExecutionPlan, RiskLevel


class SafetyChecker:
    """Evaluates risk for each step in a plan and for the plan overall."""

    # ── Risk definitions ──────────────────────────────────────────────────────

    _LOW_ACTIONS = {
        "open_browser", "google_search", "open_url", "launch_app",
        "get_time", "get_date", "get_system_stats", "get_volume",
        "get_clipboard", "calculate", "list_directory", "read_file"
    }

    _MEDIUM_ACTIONS = {
        "copy_to_clipboard", "set_volume", "open_file", "lock_screen"
    }

    # Action names that trigger high risk
    _HIGH_ACTIONS = {
        "delete_file", "delete_directory", "kill_process", "shutdown",
        "restart", "format"
    }

    # Regex patterns in the raw input that suggest destructive intent,
    # regardless of which action was matched (acts as a safety net).
    _HIGH_PATTERNS = [
        r"\bdelete\b",
        r"\bremove\b",
        r"\brm\b",
        r"\bkill\b",
        r"\bshutdown\b",
        r"\brestart\b",
        r"\bformat\b",
        r"\berase\b",
        r"\bwipe\b",
    ]

    _MEDIUM_PATTERNS = [
        r"\bcreate\b",
        r"\bmove\b",
        r"\brename\b",
        r"\bmkdir\b",
    ]

    def evaluate(self, plan: ExecutionPlan) -> None:
        """
        Evaluate and mutate the ExecutionPlan in-place.
        Assigns risk to steps, overall risk, and sets confirmation prompt if HIGH.
        """
        if not plan.steps:
            return

        highest_risk = RiskLevel.LOW
        raw_text_lower = plan.raw_input.lower()

        # 1. Determine risk for each step
        for step in plan.steps:
            # Baseline from action name
            if step.type in self._HIGH_ACTIONS:
                step.risk = RiskLevel.HIGH
            elif step.type in self._MEDIUM_ACTIONS:
                step.risk = RiskLevel.MEDIUM
            elif step.type in self._LOW_ACTIONS:
                step.risk = RiskLevel.LOW
            else:
                # Unknown actions default to MEDIUM to be safe but not annoying
                step.risk = RiskLevel.MEDIUM

            # Keyword-based escalation from raw text
            if self._matches_pattern(raw_text_lower, self._HIGH_PATTERNS):
                step.risk = RiskLevel.HIGH
            elif step.risk == RiskLevel.LOW and self._matches_pattern(raw_text_lower, self._MEDIUM_PATTERNS):
                step.risk = RiskLevel.MEDIUM

            # Track highest overall risk
            if step.risk > highest_risk:
                highest_risk = step.risk

            # Configure continue_on_fail (don't continue after failing HIGH risk steps)
            if step.risk == RiskLevel.HIGH:
                step.continue_on_fail = False

        # 2. Set overall plan properties
        plan.overall_risk = highest_risk

        if highest_risk == RiskLevel.HIGH:
            plan.requires_confirmation = True
            plan.confirmation_prompt = self._build_prompt(plan)

    def _matches_pattern(self, text: str, patterns: list[str]) -> bool:
        """Return True if any pattern matches the text."""
        return any(re.search(p, text) for p in patterns)

    def _build_prompt(self, plan: ExecutionPlan) -> str:
        """Construct the spoken confirmation question."""
        # Simple extraction: if they said "delete downloads folder", repeat that.
        # Otherwise, generic prompt.
        match = re.search(r"\b(delete|remove|kill|shutdown|format|erase|wipe)\b\s+(.*)", plan.raw_input, re.IGNORECASE)
        if match:
            target = match.group(2).strip(" .?!")
            action = match.group(1).lower()
            return f"This will permanently {action} {target}. Do you want me to continue?"
        
        return "This is a potentially destructive action. Do you want me to continue?"
