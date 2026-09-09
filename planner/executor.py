"""
planner/executor.py — PlannerExecutor: risk-aware execution gate.

Sits between the PlannerEngine and the underlying actions/ engine.
Executes LOW and MEDIUM risk plans immediately. For HIGH risk plans,
it blocks execution, returns a confirmation prompt, and stores the plan
until the user confirms on a subsequent turn.
"""

from __future__ import annotations

import re
from typing import Optional

from planner.planner import ExecutionPlan, RiskLevel


# Module-level state for pending HIGH-risk plans
_pending_plan: Optional[ExecutionPlan] = None


class PlannerExecutor:
    """Executes a planned ExecutionPlan with risk-aware gating."""

    # ── State Management ──────────────────────────────────────────────────────

    @classmethod
    def has_pending(cls) -> bool:
        """Return True if a plan is waiting for confirmation."""
        return _pending_plan is not None

    @classmethod
    def get_pending(cls) -> Optional[ExecutionPlan]:
        """Return the currently pending plan, if any."""
        return _pending_plan

    @classmethod
    def clear_pending(cls) -> None:
        """Clear the pending plan."""
        global _pending_plan
        _pending_plan = None

    # ── Confirmation Matchers ─────────────────────────────────────────────────

    @classmethod
    def accept_confirmation(cls, text: str) -> bool:
        """Return True if the text represents a positive confirmation."""
        clean = text.lower().strip(" .!?")
        patterns = [
            r"^(yes|yeah|yep|yup|sure|ok|okay)$",
            r"^(do it|go ahead|proceed|continue)$",
        ]
        return any(re.match(p, clean) for p in patterns)

    @classmethod
    def reject_confirmation(cls, text: str) -> bool:
        """Return True if the text represents a negative cancellation."""
        clean = text.lower().strip(" .!?")
        patterns = [
            r"^(no|nope|nah|cancel|stop|abort)$",
            r"^(don't|do not)$",
        ]
        return any(re.match(p, clean) for p in patterns)

    # ── Execution ─────────────────────────────────────────────────────────────

    def execute(self, plan: ExecutionPlan) -> str:
        """
        Risk-aware execution of the given plan.
        
        LOW:  Executes immediately.
        MEDIUM: Executes immediately and logs the action.
        HIGH: Returns the confirmation prompt and stores the plan as pending.
              (Does NOT execute).
        """
        global _pending_plan

        if not plan.steps:
            return "Nothing to do."

        if plan.requires_confirmation:
            _pending_plan = plan
            return plan.confirmation_prompt or "This requires confirmation. Proceed?"

        return self._do_execute(plan)

    def execute_confirmed(self) -> Optional[str]:
        """
        Execute the currently pending plan (after user confirmation) and clear it.
        Returns None if no plan was pending.
        """
        global _pending_plan
        if not _pending_plan:
            return None

        plan = _pending_plan
        _pending_plan = None
        return self._do_execute(plan)

    # ── Internal Execution ────────────────────────────────────────────────────

    def _do_execute(self, plan: ExecutionPlan) -> str:
        """Actually run the plan through the underlying actions/ engine."""
        import actions
        import utils.logger as logger

        # Convert back to ActionPlan for the underlying engine
        from actions.planner import ActionPlan, ActionStep
        
        underlying_plan = ActionPlan(raw_input=plan.raw_input, steps=[])
        
        # We handle continue_on_fail logic here manually because the underlying
        # ActionExecutor always runs all steps. So we execute step-by-step.
        
        from actions.executor import ExecutionReport
        report = ExecutionReport(plan=underlying_plan)
        prev_result = None

        for exec_step in plan.steps:
            # Logging for MEDIUM/HIGH
            if exec_step.risk in (RiskLevel.MEDIUM, RiskLevel.HIGH):
                logger.info(f"[ACTION] Executing {exec_step.risk.value} risk action: {exec_step.type} ({exec_step.args})")

            step = ActionStep(
                action=exec_step.type,
                arguments=exec_step.args,
                description=exec_step.description
            )
            
            result = actions.executor._run_step(step, prev_result) # Accessing internal for chaining, wait no.
            
            # Actually, let's just use the executor directly
            # To handle continue_on_fail, we have to intercept.
            
            report.results.append(result)
            report.total_ms += result.duration_ms
            
            if result.success:
                report.succeeded += 1
            else:
                report.failed += 1
                if not exec_step.continue_on_fail:
                    logger.warning(f"[ACTION] Step failed and continue_on_fail is False. Halting plan.")
                    break
            
            prev_result = result
            
        return actions.response_gen.generate(report)
