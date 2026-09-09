"""
actions/executor.py — Runs an ActionPlan step-by-step through the ActionRegistry.

The ActionExecutor iterates an ActionPlan, executes each step via the
registry, optionally passes the previous step's output into the next
step's arguments (chaining), and returns an aggregated list of results.

Chaining convention:
    If a step's arguments dict contains the key ``"__chain_input__"``,
    the executor replaces its value with the previous step's result.data.
    This allows steps to be linked: step 2 can consume step 1's output.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import List, Optional

from actions.base import ActionResult
from actions.planner import ActionPlan, ActionStep
from actions.registry import ActionRegistry


# ── Execution Report ──────────────────────────────────────────────────────────

@dataclass
class ExecutionReport:
    """
    Aggregated output from running an ActionPlan.

    Attributes:
        results:    Ordered list of ActionResults, one per step.
        succeeded:  Number of steps that returned success=True.
        failed:     Number of steps that returned success=False.
        total_ms:   Combined wall-clock time for all steps.
        plan:       The original ActionPlan that was executed.
    """
    results: List[ActionResult] = field(default_factory=list)
    succeeded: int = 0
    failed: int = 0
    total_ms: float = 0.0
    plan: Optional[ActionPlan] = None

    @property
    def all_ok(self) -> bool:
        return self.failed == 0 and self.succeeded > 0

    @property
    def any_ok(self) -> bool:
        return self.succeeded > 0


class ActionExecutor:
    """
    Executes an ActionPlan by dispatching each step through an ActionRegistry.

    Thread-safe — multiple callers can share one executor instance because
    it holds no mutable state between calls (the lock only guards the
    in-flight execution so results are not interleaved on the report).

    Args:
        registry: The ActionRegistry to resolve action names from.
        chain:    If True, pass previous step's result.data into the next
                  step's arguments under the key ``"__prev_output__"``.
    """

    def __init__(self, registry: ActionRegistry, chain: bool = True) -> None:
        self._registry = registry
        self._chain = chain
        self._lock = threading.Lock()

    # ── Public API ────────────────────────────────────────────────────────────

    def execute(self, plan: ActionPlan) -> ExecutionReport:
        """
        Run all steps in plan sequentially.

        Args:
            plan: An ActionPlan produced by ActionPlanner.

        Returns:
            ExecutionReport summarising all step results.
        """
        report = ExecutionReport(plan=plan)
        prev_result: Optional[ActionResult] = None

        with self._lock:
            for step in plan:
                result = self._run_step(step, prev_result)
                report.results.append(result)
                report.total_ms += result.duration_ms
                if result.success:
                    report.succeeded += 1
                else:
                    report.failed += 1

                prev_result = result

        return report

    def execute_step(self, step: ActionStep) -> ActionResult:
        """
        Execute a single ActionStep (no chaining).

        Useful when you want to run one action without constructing a plan.
        """
        return self._run_step(step, prev_result=None)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _run_step(
        self,
        step: ActionStep,
        prev_result: Optional[ActionResult],
    ) -> ActionResult:
        """Merge chain context, then dispatch through registry."""
        args = dict(step.arguments)  # shallow copy; don't mutate the plan

        if self._chain and prev_result is not None:
            # Inject previous step's output so actions can consume it
            args["__prev_output__"] = prev_result.data

        return self._registry.dispatch(step.action, args)
