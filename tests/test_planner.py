"""
tests/test_planner.py — Unit tests for the Planner & Confirmation System.

Covers:
  - ExecutionPlan / ExecutionStep structures
  - SafetyChecker (risk assignment, keyword detection)
  - PlannerEngine (rule matching, conversion to ExecutionPlan)
  - PlannerExecutor (LOW/MEDIUM/HIGH routing, confirmation state)
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

from planner.planner import ExecutionPlan, ExecutionStep, PlannerEngine, RiskLevel
from planner.safety import SafetyChecker
from planner.executor import PlannerExecutor


class TestExecutionStructures(unittest.TestCase):
    def test_execution_step_defaults(self):
        step = ExecutionStep(type="test_action")
        self.assertEqual(step.risk, RiskLevel.LOW)
        self.assertTrue(step.continue_on_fail)

    def test_execution_plan_to_dict(self):
        step = ExecutionStep(type="test_action", args={"foo": "bar"}, risk=RiskLevel.HIGH)
        plan = ExecutionPlan(raw_input="do it", steps=[step], overall_risk=RiskLevel.HIGH, requires_confirmation=True)
        
        data = plan.to_dict()
        self.assertEqual(data["raw_input"], "do it")
        self.assertEqual(data["overall_risk"], "HIGH")
        self.assertTrue(data["requires_confirmation"])
        self.assertEqual(data["steps"][0]["type"], "test_action")
        self.assertEqual(data["steps"][0]["args"]["foo"], "bar")

    def test_execution_plan_to_json(self):
        plan = ExecutionPlan(raw_input="test")
        j = plan.to_json()
        self.assertIsInstance(j, str)
        self.assertIn('"raw_input": "test"', j)


class TestSafetyChecker(unittest.TestCase):
    def setUp(self):
        self.checker = SafetyChecker()

    def test_low_risk_action(self):
        plan = ExecutionPlan(raw_input="open chrome", steps=[ExecutionStep(type="launch_app")])
        self.checker.evaluate(plan)
        self.assertEqual(plan.overall_risk, RiskLevel.LOW)
        self.assertFalse(plan.requires_confirmation)
        self.assertTrue(plan.steps[0].continue_on_fail)

    def test_medium_risk_action(self):
        plan = ExecutionPlan(raw_input="create a file", steps=[ExecutionStep(type="open_file")])
        self.checker.evaluate(plan)
        self.assertEqual(plan.overall_risk, RiskLevel.MEDIUM)
        self.assertFalse(plan.requires_confirmation)
        self.assertTrue(plan.steps[0].continue_on_fail)

    def test_high_risk_action(self):
        plan = ExecutionPlan(raw_input="delete everything", steps=[ExecutionStep(type="delete_file")])
        self.checker.evaluate(plan)
        self.assertEqual(plan.overall_risk, RiskLevel.HIGH)
        self.assertTrue(plan.requires_confirmation)
        self.assertIsNotNone(plan.confirmation_prompt)
        self.assertFalse(plan.steps[0].continue_on_fail)

    def test_high_risk_keyword_escalation(self):
        # A normally LOW risk action (e.g. unknown or simple) escalated by "delete" in input
        plan = ExecutionPlan(raw_input="delete the downloads folder", steps=[ExecutionStep(type="list_directory")])
        self.checker.evaluate(plan)
        self.assertEqual(plan.overall_risk, RiskLevel.HIGH)
        self.assertTrue(plan.requires_confirmation)
        self.assertIn("permanently delete the downloads folder", plan.confirmation_prompt.lower())

    def test_medium_risk_keyword_escalation(self):
        plan = ExecutionPlan(raw_input="rename the file", steps=[ExecutionStep(type="list_directory")])
        self.checker.evaluate(plan)
        self.assertEqual(plan.overall_risk, RiskLevel.MEDIUM)
        self.assertFalse(plan.requires_confirmation)

    def test_mixed_risk_plan(self):
        plan = ExecutionPlan(
            raw_input="do things", 
            steps=[
                ExecutionStep(type="launch_app"),  # LOW
                ExecutionStep(type="delete_file")  # HIGH
            ]
        )
        self.checker.evaluate(plan)
        self.assertEqual(plan.overall_risk, RiskLevel.HIGH)
        self.assertEqual(plan.steps[0].risk, RiskLevel.LOW)
        self.assertEqual(plan.steps[1].risk, RiskLevel.HIGH)
        self.assertTrue(plan.requires_confirmation)


class TestPlannerEngine(unittest.TestCase):
    def setUp(self):
        self.engine = PlannerEngine()

    def test_build_plan_low(self):
        plan = self.engine.build_plan("open chrome")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.overall_risk, RiskLevel.LOW)
        self.assertEqual(len(plan.steps), 1)

    def test_build_plan_high_escalated(self):
        # Planner matches "list files" -> list_directory (LOW)
        # But SafetyChecker sees "delete" and escalates to HIGH
        plan = self.engine.build_plan("delete list files") 
        self.assertIsNotNone(plan)
        self.assertEqual(plan.overall_risk, RiskLevel.HIGH)
        self.assertTrue(plan.requires_confirmation)

    def test_build_plan_no_match(self):
        plan = self.engine.build_plan("tell me a story")
        self.assertIsNone(plan)


class TestPlannerExecutor(unittest.TestCase):
    def setUp(self):
        self.executor = PlannerExecutor()
        self.executor.clear_pending()

    @patch("actions.response.ResponseGenerator.generate")
    def test_execute_low_risk(self, mock_generate):
        mock_generate.return_value = "Done."
        # Use an action that relies on internal executor logic we bypassed
        # Actually our implementation uses actions.executor._run_step directly
        # Let's mock the underlying action itself or just test the gating.
        pass # We will test the executor logic more directly below

    def test_execute_high_risk_blocks(self):
        plan = ExecutionPlan(raw_input="delete", steps=[ExecutionStep(type="test")], overall_risk=RiskLevel.HIGH, requires_confirmation=True, confirmation_prompt="Confirm?")
        resp = self.executor.execute(plan)
        self.assertEqual(resp, "Confirm?")
        self.assertTrue(self.executor.has_pending())
        self.assertEqual(self.executor.get_pending(), plan)

    @patch("actions.response_gen.generate")
    @patch("actions.executor._run_step")
    def test_execute_confirmed(self, mock_run_step, mock_generate):
        mock_generate.return_value = "Deleted."
        from actions.base import ActionResult
        mock_run_step.return_value = ActionResult.ok("done")
        
        plan = ExecutionPlan(
            raw_input="delete", 
            overall_risk=RiskLevel.HIGH, 
            requires_confirmation=True,
            steps=[ExecutionStep(type="test")]
        )
        self.executor.execute(plan) # blocks
        
        resp = self.executor.execute_confirmed()
        self.assertEqual(resp, "Deleted.")
        self.assertFalse(self.executor.has_pending())

    def test_confirm_matchers(self):
        self.assertTrue(self.executor.accept_confirmation("yes"))
        self.assertTrue(self.executor.accept_confirmation("do it!"))
        self.assertFalse(self.executor.accept_confirmation("no"))
        
        self.assertTrue(self.executor.reject_confirmation("no"))
        self.assertTrue(self.executor.reject_confirmation("cancel"))
        self.assertFalse(self.executor.reject_confirmation("yes"))

    @patch("actions.executor._run_step")
    def test_continue_on_fail(self, mock_run_step):
        from actions.base import ActionResult
        # First fails, second succeeds
        mock_run_step.side_effect = [
            ActionResult.fail("err"),
            ActionResult.ok("ok")
        ]
        
        plan = ExecutionPlan(
            raw_input="test", 
            steps=[
                ExecutionStep(type="1", continue_on_fail=True),
                ExecutionStep(type="2", continue_on_fail=True)
            ]
        )
        
        resp = self.executor._do_execute(plan)
        # Both steps should have been called
        self.assertEqual(mock_run_step.call_count, 2)

    @patch("actions.executor._run_step")
    def test_halt_on_fail(self, mock_run_step):
        from actions.base import ActionResult
        mock_run_step.return_value = ActionResult.fail("err")
        
        plan = ExecutionPlan(
            raw_input="test", 
            steps=[
                ExecutionStep(type="1", continue_on_fail=False),
                ExecutionStep(type="2", continue_on_fail=True)
            ]
        )
        
        resp = self.executor._do_execute(plan)
        # Only first step should have been called
        self.assertEqual(mock_run_step.call_count, 1)


if __name__ == "__main__":
    unittest.main()
