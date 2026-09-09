"""
planner/planner.py — PlannerEngine: structured execution planning layer.

Sits above the actions/ engine. Takes raw user text, produces a fully
annotated ExecutionPlan with risk levels, continuation flags, and an
optional confirmation prompt for dangerous actions.

Data model (matches the spec JSON format):

  ExecutionPlan
    ├── raw_input: str
    ├── steps: list[ExecutionStep]
    │     ├── type: str           ← action name (e.g. "launch_app")
    │     ├── args: dict          ← arguments for that action
    │     ├── risk: RiskLevel     ← LOW | MEDIUM | HIGH
    │     ├── description: str    ← human-readable label
    │     └── continue_on_fail: bool
    ├── overall_risk: RiskLevel   ← highest risk across all steps
    ├── requires_confirmation: bool
    └── confirmation_prompt: str | None
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# ── Risk Levels ───────────────────────────────────────────────────────────────

class RiskLevel(str, Enum):
    """
    Ordered risk enumeration.  Comparison operators follow severity order:
        LOW < MEDIUM < HIGH
    """
    LOW    = "LOW"
    MEDIUM = "MEDIUM"
    HIGH   = "HIGH"

    def __lt__(self, other: "RiskLevel") -> bool:
        order = [RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH]
        return order.index(self) < order.index(other)

    def __le__(self, other: "RiskLevel") -> bool:
        return self == other or self < other

    def __gt__(self, other: "RiskLevel") -> bool:
        return not self <= other

    def __ge__(self, other: "RiskLevel") -> bool:
        return not self < other


# ── Data Structures ───────────────────────────────────────────────────────────

@dataclass
class ExecutionStep:
    """
    A single planned action with full risk metadata.

    Attributes:
        type:             Registered action name (e.g. "launch_app").
        args:             Arguments dict forwarded to execute().
        risk:             Risk level for this step.
        description:      Human-readable label used in confirmation prompts.
        continue_on_fail: If True, the executor continues to the next step
                          even if this one fails. LOW/MEDIUM steps default to
                          True; HIGH steps default to False.
    """
    type: str
    args: Dict[str, Any] = field(default_factory=dict)
    risk: RiskLevel = RiskLevel.LOW
    description: str = ""
    continue_on_fail: bool = True

    def to_dict(self) -> dict:
        return {
            "type":            self.type,
            "args":            self.args,
            "risk":            self.risk.value,
            "description":     self.description,
            "continue_on_fail": self.continue_on_fail,
        }


@dataclass
class ExecutionPlan:
    """
    Structured, risk-annotated plan produced by PlannerEngine.

    Attributes:
        raw_input:            The original user utterance.
        steps:                Ordered list of ExecutionSteps.
        overall_risk:         Highest risk level across all steps.
        requires_confirmation: True when any step is HIGH risk.
        confirmation_prompt:  Question to ask the user before executing
                              HIGH-risk steps (None if no confirmation needed).
    """
    raw_input: str = ""
    steps: List[ExecutionStep] = field(default_factory=list)
    overall_risk: RiskLevel = RiskLevel.LOW
    requires_confirmation: bool = False
    confirmation_prompt: Optional[str] = None

    # ── Convenience ───────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.steps)

    def __iter__(self):
        return iter(self.steps)

    def to_dict(self) -> dict:
        """Return a plain dict matching the spec JSON format."""
        return {
            "raw_input":            self.raw_input,
            "steps":                [s.to_dict() for s in self.steps],
            "overall_risk":         self.overall_risk.value,
            "requires_confirmation": self.requires_confirmation,
            "confirmation_prompt":  self.confirmation_prompt,
        }

    def to_json(self, indent: int = 2) -> str:
        """Return JSON string of the plan."""
        return json.dumps(self.to_dict(), indent=indent)


# ── PlannerEngine ─────────────────────────────────────────────────────────────

class PlannerEngine:
    """
    Public entry point for the planner/ package.

    Converts a raw user utterance into a fully annotated ExecutionPlan by:
      1. Delegating to actions.planner to get raw ActionSteps.
      2. Converting each ActionStep → ExecutionStep.
      3. Passing the plan through SafetyChecker to assign risk levels.

    Returns None when the utterance matches no action rules (caller falls
    through to the LLM as usual).
    """

    def build_plan(self, user_text: str) -> Optional[ExecutionPlan]:
        """
        Parse user_text and return a risk-annotated ExecutionPlan, or None.

        Args:
            user_text: Raw user utterance from the voice pipeline.

        Returns:
            ExecutionPlan, or None if no action rules matched.
        """
        try:
            import actions as _actions
            from planner.safety import SafetyChecker

            # 1. Get raw ActionPlan from the existing action engine planner
            raw_plan = _actions.planner.plan(user_text)
            if raw_plan is None:
                return None

            # 2. Convert ActionSteps → ExecutionSteps (risk assigned to LOW initially)
            exec_steps: List[ExecutionStep] = []
            for step in raw_plan.steps:
                exec_step = ExecutionStep(
                    type=step.action,
                    args=dict(step.arguments),
                    risk=RiskLevel.LOW,        # SafetyChecker will update this
                    description=step.description or step.action,
                    continue_on_fail=True,     # SafetyChecker may override for HIGH
                )
                exec_steps.append(exec_step)

            plan = ExecutionPlan(
                raw_input=user_text,
                steps=exec_steps,
            )

            # 3. Safety evaluation — assigns risk, confirmation prompt, overall_risk
            SafetyChecker().evaluate(plan)

            return plan

        except Exception:  # noqa: BLE001
            return None
