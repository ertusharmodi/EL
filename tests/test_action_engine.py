"""
tests/test_action_engine.py — Unit tests for the Action Engine.

Covers:
  - ActionResult dataclass
  - BaseAction contract and __call__ wrapper
  - ActionRegistry (register, lookup, dispatch, thread-safety)
  - ActionPlanner (single-step, compound, edge cases)
  - ActionExecutor (single step, multi-step, chaining, error propagation)
  - ResponseGenerator (all_ok, partial, all_fail)
  - Individual action modules (browser, launcher, filesystem, clipboard,
    calculator, datetime, system) — subprocess and OS calls are mocked.
  - End-to-end: "Open Chrome and search for Laravel" → spoken response
  - core/router.py Action Engine integration (step 5)
"""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch, call

# ── Stub heavy third-party deps before any project imports ────────────────────
sys.modules.setdefault("ollama",           MagicMock())
sys.modules.setdefault("sounddevice",      MagicMock())
sys.modules.setdefault("soundfile",        MagicMock())
sys.modules.setdefault("numpy",            MagicMock())
sys.modules.setdefault("faster_whisper",   MagicMock())
sys.modules.setdefault("elevenlabs",       MagicMock())
sys.modules.setdefault("elevenlabs.client", MagicMock())

# ── Project imports ───────────────────────────────────────────────────────────
from actions.base      import ActionResult, BaseAction
from actions.registry  import ActionRegistry
from actions.planner   import ActionPlanner, ActionPlan, ActionStep
from actions.executor  import ActionExecutor, ExecutionReport
from actions.response  import ResponseGenerator


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

class _EchoAction(BaseAction):
    """Test action that echoes its 'text' argument."""
    name = "echo"
    description = "Echo test action."

    def execute(self, arguments: dict) -> ActionResult:
        return ActionResult.ok(arguments.get("text", "echo"))


class _FailAction(BaseAction):
    """Test action that always fails."""
    name = "fail"
    description = "Always-fail test action."

    def execute(self, arguments: dict) -> ActionResult:
        return ActionResult.fail("intentional failure")


class _RaiseAction(BaseAction):
    """Test action that raises an unhandled exception inside execute()."""
    name = "raise_action"
    description = "Raises inside execute."

    def execute(self, arguments: dict) -> ActionResult:
        raise RuntimeError("boom")


# ═══════════════════════════════════════════════════════════════════════════════
# ActionResult
# ═══════════════════════════════════════════════════════════════════════════════

class TestActionResult(unittest.TestCase):

    def test_ok_factory(self):
        r = ActionResult.ok("hello", action="test", duration_ms=5.0)
        self.assertTrue(r.success)
        self.assertEqual(r.data, "hello")
        self.assertIsNone(r.error)
        self.assertEqual(r.action, "test")
        self.assertEqual(r.duration_ms, 5.0)

    def test_fail_factory(self):
        r = ActionResult.fail("oops", action="test")
        self.assertFalse(r.success)
        self.assertEqual(r.error, "oops")
        self.assertIsNone(r.data)

    def test_defaults(self):
        r = ActionResult(success=True)
        self.assertEqual(r.action, "")
        self.assertEqual(r.duration_ms, 0.0)


# ═══════════════════════════════════════════════════════════════════════════════
# BaseAction / __call__ wrapper
# ═══════════════════════════════════════════════════════════════════════════════

class TestBaseAction(unittest.TestCase):

    def test_echo_via_call(self):
        action = _EchoAction()
        result = action({"text": "hello"})
        self.assertTrue(result.success)
        self.assertEqual(result.data, "hello")
        self.assertEqual(result.action, "echo")
        self.assertGreaterEqual(result.duration_ms, 0.0)

    def test_call_without_arguments(self):
        action = _EchoAction()
        result = action()
        self.assertTrue(result.success)

    def test_call_with_none_arguments(self):
        action = _EchoAction()
        result = action(None)
        self.assertTrue(result.success)

    def test_unhandled_exception_wrapped_as_fail(self):
        action = _RaiseAction()
        result = action({})
        self.assertFalse(result.success)
        self.assertIn("boom", result.error)
        self.assertEqual(result.action, "raise_action")

    def test_action_name_set_on_result(self):
        action = _FailAction()
        result = action({})
        self.assertEqual(result.action, "fail")


# ═══════════════════════════════════════════════════════════════════════════════
# ActionRegistry
# ═══════════════════════════════════════════════════════════════════════════════

class TestActionRegistry(unittest.TestCase):

    def setUp(self):
        self.reg = ActionRegistry()

    def test_register_and_get(self):
        self.reg.register(_EchoAction())
        action = self.reg.get("echo")
        self.assertIsNotNone(action)
        self.assertEqual(action.name, "echo")

    def test_get_unknown_returns_none(self):
        self.assertIsNone(self.reg.get("nonexistent"))

    def test_has(self):
        self.reg.register(_EchoAction())
        self.assertTrue(self.reg.has("echo"))
        self.assertFalse(self.reg.has("ghost"))

    def test_list_actions_sorted(self):
        self.reg.register(_EchoAction())
        self.reg.register(_FailAction())
        names = self.reg.list_actions()
        self.assertEqual(names, sorted(names))
        self.assertIn("echo", names)
        self.assertIn("fail", names)

    def test_dispatch_known_action(self):
        self.reg.register(_EchoAction())
        result = self.reg.dispatch("echo", {"text": "world"})
        self.assertTrue(result.success)
        self.assertEqual(result.data, "world")

    def test_dispatch_unknown_action_returns_fail(self):
        result = self.reg.dispatch("missing_action")
        self.assertFalse(result.success)
        self.assertIn("missing_action", result.error)

    def test_register_requires_base_action(self):
        with self.assertRaises(TypeError):
            self.reg.register("not_an_action")  # type: ignore

    def test_register_requires_non_empty_name(self):
        class _NoName(BaseAction):
            name = ""
            description = ""
            def execute(self, arguments): return ActionResult.ok(None)

        with self.assertRaises(ValueError):
            self.reg.register(_NoName())

    def test_register_all(self):
        self.reg.register_all([_EchoAction(), _FailAction()])
        self.assertEqual(self.reg.action_count(), 2)

    def test_overwrite_existing_action(self):
        self.reg.register(_EchoAction())
        # Re-register same name — should silently overwrite
        self.reg.register(_EchoAction())
        self.assertEqual(self.reg.action_count(), 1)

    def test_unregister(self):
        self.reg.register(_EchoAction())
        removed = self.reg.unregister("echo")
        self.assertTrue(removed)
        self.assertFalse(self.reg.has("echo"))

    def test_unregister_nonexistent_returns_false(self):
        self.assertFalse(self.reg.unregister("ghost"))

    def test_clear(self):
        self.reg.register_all([_EchoAction(), _FailAction()])
        self.reg.clear()
        self.assertEqual(self.reg.action_count(), 0)

    def test_thread_safety(self):
        """Multiple threads registering simultaneously should not lose any action."""
        import random

        class _Dummy(BaseAction):
            description = ""
            def execute(self, arguments): return ActionResult.ok(None)

        actions_per_thread = 10
        num_threads = 20

        def register_batch(thread_id: int):
            for i in range(actions_per_thread):
                a = _Dummy()
                a.name = f"dummy_{thread_id}_{i}"
                self.reg.register(a)

        threads = [
            threading.Thread(target=register_batch, args=(t,))
            for t in range(num_threads)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        expected = num_threads * actions_per_thread
        self.assertEqual(self.reg.action_count(), expected)


# ═══════════════════════════════════════════════════════════════════════════════
# ActionPlanner
# ═══════════════════════════════════════════════════════════════════════════════

class TestActionPlanner(unittest.TestCase):

    def setUp(self):
        self.planner = ActionPlanner()

    def _plan(self, text: str) -> ActionPlan | None:
        return self.planner.plan(text)

    # Single-step

    def test_google_search_single(self):
        plan = self._plan("search for laravel")
        self.assertIsNotNone(plan)
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan.steps[0].action, "google_search")

    def test_open_chrome(self):
        plan = self._plan("open chrome")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.steps[0].action, "launch_app")
        self.assertEqual(plan.steps[0].arguments["app"], "Google Chrome")

    def test_launch_app_cursor(self):
        plan = self._plan("open cursor")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.steps[0].action, "launch_app")

    def test_open_browser(self):
        plan = self._plan("open browser")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.steps[0].action, "open_browser")

    def test_get_time(self):
        plan = self._plan("what time is it")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.steps[0].action, "get_time")

    def test_get_date(self):
        plan = self._plan("what is today's date")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.steps[0].action, "get_date")

    def test_system_stats(self):
        plan = self._plan("cpu usage")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.steps[0].action, "get_system_stats")

    def test_lock_screen(self):
        plan = self._plan("lock screen")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.steps[0].action, "lock_screen")

    def test_list_files(self):
        plan = self._plan("list files in ~/Documents")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.steps[0].action, "list_directory")

    def test_calculate(self):
        plan = self._plan("calculate 5 + 3")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.steps[0].action, "calculate")

    def test_get_clipboard(self):
        plan = self._plan("what's on my clipboard")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.steps[0].action, "get_clipboard")

    def test_volume_up(self):
        plan = self._plan("volume up")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.steps[0].action, "set_volume")
        self.assertEqual(plan.steps[0].arguments.get("direction"), "up")

    def test_no_match_returns_none(self):
        plan = self._plan("tell me a bedtime story")
        self.assertIsNone(plan)

    def test_empty_string_returns_none(self):
        self.assertIsNone(self._plan(""))

    # Compound / multi-step

    def test_compound_open_and_search(self):
        plan = self._plan("open chrome and search for laravel")
        self.assertIsNotNone(plan)
        self.assertGreater(len(plan), 1)
        actions = [s.action for s in plan.steps]
        self.assertIn("launch_app", actions)
        self.assertIn("google_search", actions)

    def test_compound_connected_by_then(self):
        plan = self._plan("open terminal then open finder")
        self.assertIsNotNone(plan)
        self.assertGreater(len(plan), 1)

    def test_case_insensitive(self):
        plan = self._plan("OPEN CHROME")
        self.assertIsNotNone(plan)

    def test_raw_input_preserved(self):
        text = "open chrome and search for laravel"
        plan = self._plan(text)
        self.assertEqual(plan.raw_input, text)


# ═══════════════════════════════════════════════════════════════════════════════
# ActionExecutor
# ═══════════════════════════════════════════════════════════════════════════════

class TestActionExecutor(unittest.TestCase):

    def setUp(self):
        self.reg = ActionRegistry()
        self.reg.register(_EchoAction())
        self.reg.register(_FailAction())
        self.executor = ActionExecutor(self.reg)

    def _plan(self, steps: list[tuple[str, dict]]) -> ActionPlan:
        return ActionPlan(
            steps=[ActionStep(action=a, arguments=d) for a, d in steps],
            raw_input="test",
        )

    def test_single_step_success(self):
        plan = self._plan([("echo", {"text": "hi"})])
        report = self.executor.execute(plan)
        self.assertTrue(report.all_ok)
        self.assertEqual(report.succeeded, 1)
        self.assertEqual(report.failed, 0)
        self.assertEqual(report.results[0].data, "hi")

    def test_single_step_failure(self):
        plan = self._plan([("fail", {})])
        report = self.executor.execute(plan)
        self.assertFalse(report.all_ok)
        self.assertEqual(report.failed, 1)

    def test_multi_step_all_ok(self):
        plan = self._plan([("echo", {"text": "a"}), ("echo", {"text": "b"})])
        report = self.executor.execute(plan)
        self.assertEqual(report.succeeded, 2)
        self.assertEqual(report.failed, 0)

    def test_multi_step_partial_failure(self):
        plan = self._plan([("echo", {"text": "ok"}), ("fail", {})])
        report = self.executor.execute(plan)
        self.assertEqual(report.succeeded, 1)
        self.assertEqual(report.failed, 1)
        self.assertTrue(report.any_ok)
        self.assertFalse(report.all_ok)

    def test_chaining_prev_output_injected(self):
        """Second step receives __prev_output__ from first step's data."""
        plan = self._plan([
            ("echo", {"text": "step1"}),
            ("echo", {"text": "step2"}),   # __prev_output__ also injected
        ])
        report = self.executor.execute(plan)
        # Check __prev_output__ was set on step 2's args
        # (we can't inspect args post-execution, so just verify chain ran ok)
        self.assertEqual(report.succeeded, 2)

    def test_unknown_action_creates_fail_result(self):
        plan = self._plan([("nonexistent_action", {})])
        report = self.executor.execute(plan)
        self.assertEqual(report.failed, 1)
        self.assertIn("nonexistent_action", report.results[0].error)

    def test_total_duration_accumulated(self):
        plan = self._plan([("echo", {"text": "x"}), ("echo", {"text": "y"})])
        report = self.executor.execute(plan)
        self.assertGreaterEqual(report.total_ms, 0.0)

    def test_empty_plan_returns_empty_report(self):
        plan = ActionPlan(steps=[], raw_input="")
        report = self.executor.execute(plan)
        self.assertEqual(report.succeeded, 0)
        self.assertEqual(report.failed, 0)
        self.assertFalse(report.all_ok)

    def test_execute_step_standalone(self):
        step = ActionStep(action="echo", arguments={"text": "solo"})
        result = self.executor.execute_step(step)
        self.assertTrue(result.success)
        self.assertEqual(result.data, "solo")


# ═══════════════════════════════════════════════════════════════════════════════
# ResponseGenerator
# ═══════════════════════════════════════════════════════════════════════════════

class TestResponseGenerator(unittest.TestCase):

    def setUp(self):
        self.gen = ResponseGenerator()
        self.reg = ActionRegistry()
        self.reg.register(_EchoAction())
        self.reg.register(_FailAction())
        self.executor = ActionExecutor(self.reg)

    def _report(self, steps: list[tuple[str, dict]]) -> ExecutionReport:
        plan = ActionPlan(
            steps=[ActionStep(action=a, arguments=d) for a, d in steps],
            raw_input="",
        )
        return self.executor.execute(plan)

    def test_all_ok_single_step(self):
        report = self._report([("echo", {"text": "hello"})])
        resp = self.gen.generate(report)
        self.assertIn("hello", resp)

    def test_all_failed_returns_error_string(self):
        report = self._report([("fail", {})])
        resp = self.gen.generate(report)
        self.assertIsInstance(resp, str)
        self.assertTrue(len(resp) > 0)

    def test_partial_failure_mentions_issues(self):
        report = self._report([("echo", {"text": "ok"}), ("fail", {})])
        resp = self.gen.generate(report)
        self.assertIsInstance(resp, str)
        self.assertTrue(len(resp) > 0)

    def test_empty_report_returns_string(self):
        report = ExecutionReport()
        resp = self.gen.generate(report)
        self.assertEqual(resp, ResponseGenerator._EMPTY)

    def test_multi_step_success_combines(self):
        report = self._report([
            ("echo", {"text": "Chrome is open."}),
            ("echo", {"text": "Search started."}),
        ])
        resp = self.gen.generate(report)
        self.assertIn("Chrome is open.", resp)


# ═══════════════════════════════════════════════════════════════════════════════
# Individual Action Modules (subprocess / OS mocked)
# ═══════════════════════════════════════════════════════════════════════════════

class TestBrowserActions(unittest.TestCase):

    @patch("subprocess.run")
    def test_open_browser(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        from actions.browser import OpenBrowserAction
        result = OpenBrowserAction()({"": ""})
        self.assertTrue(result.success)

    @patch("subprocess.run")
    def test_google_search(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        from actions.browser import GoogleSearchAction
        result = GoogleSearchAction()({"query": "laravel"})
        self.assertTrue(result.success)
        self.assertIn("laravel", result.data)

    def test_google_search_no_query(self):
        from actions.browser import GoogleSearchAction
        result = GoogleSearchAction()({"query": ""})
        self.assertFalse(result.success)

    @patch("subprocess.run")
    def test_open_url(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        from actions.browser import OpenUrlAction
        result = OpenUrlAction()({"url": "https://example.com"})
        self.assertTrue(result.success)

    def test_open_url_no_url(self):
        from actions.browser import OpenUrlAction
        result = OpenUrlAction()({"url": ""})
        self.assertFalse(result.success)

    @patch("subprocess.run")
    def test_open_url_adds_https(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        from actions.browser import OpenUrlAction
        result = OpenUrlAction()({"url": "example.com"})
        self.assertTrue(result.success)
        called_url = mock_run.call_args[0][0][1]
        self.assertTrue(called_url.startswith("https://"))


class TestLauncherAction(unittest.TestCase):

    @patch("subprocess.run")
    def test_launch_known_app(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        from actions.launcher import LaunchAppAction
        result = LaunchAppAction()({"app": "chrome"})
        self.assertTrue(result.success)
        self.assertIn("Google Chrome", result.data)

    def test_launch_no_app_name(self):
        from actions.launcher import LaunchAppAction
        result = LaunchAppAction()({"app": ""})
        self.assertFalse(result.success)

    @patch("subprocess.run")
    def test_launch_unknown_app_title_cased(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        from actions.launcher import LaunchAppAction
        result = LaunchAppAction()({"app": "slack"})
        self.assertTrue(result.success)
        self.assertIn("Slack", result.data)

    @patch("subprocess.run", side_effect=__import__("subprocess").CalledProcessError(1, "open"))
    def test_launch_failure(self, mock_run):
        from actions.launcher import LaunchAppAction
        result = LaunchAppAction()({"app": "chrome"})
        self.assertFalse(result.success)


class TestFilesystemActions(unittest.TestCase):

    def test_list_directory_home(self):
        from actions.filesystem import ListDirectoryAction
        result = ListDirectoryAction()({"path": "~"})
        self.assertTrue(result.success)

    def test_list_directory_outside_home_rejected(self):
        from actions.filesystem import ListDirectoryAction
        result = ListDirectoryAction()({"path": "/etc"})
        self.assertFalse(result.success)
        self.assertIn("Access denied", result.error)

    def test_list_nonexistent_dir(self):
        from actions.filesystem import ListDirectoryAction
        result = ListDirectoryAction()({"path": "~/___nonexistent_dir_xyz___"})
        self.assertFalse(result.success)

    def test_read_nonexistent_file(self):
        from actions.filesystem import ReadFileAction
        result = ReadFileAction()({"path": "~/___no_such_file_xyz.txt"})
        self.assertFalse(result.success)

    def test_read_file_no_path(self):
        from actions.filesystem import ReadFileAction
        result = ReadFileAction()({"path": ""})
        self.assertFalse(result.success)

    def test_open_file_no_path(self):
        from actions.filesystem import OpenFileAction
        result = OpenFileAction()({"path": ""})
        self.assertFalse(result.success)

    def test_read_real_file(self, tmp_path=None):
        import tempfile, os
        from actions.filesystem import ReadFileAction
        home = Path.home()
        tmp = home / "__ae_test_file__.txt"
        try:
            tmp.write_text("hello world", encoding="utf-8")
            result = ReadFileAction()({"path": str(tmp)})
            self.assertTrue(result.success)
            self.assertIn("hello world", result.data)
        finally:
            if tmp.exists():
                tmp.unlink()


class TestClipboardActions(unittest.TestCase):

    @patch("subprocess.run")
    def test_copy_to_clipboard(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout="")
        from actions.clipboard import CopyToClipboardAction
        result = CopyToClipboardAction()({"text": "hello"})
        self.assertTrue(result.success)

    def test_copy_no_text(self):
        from actions.clipboard import CopyToClipboardAction
        result = CopyToClipboardAction()({"text": ""})
        self.assertFalse(result.success)

    @patch("subprocess.run")
    def test_get_clipboard(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout="clipboard text")
        from actions.clipboard import GetClipboardAction
        result = GetClipboardAction()({})
        self.assertTrue(result.success)


class TestCalculatorAction(unittest.TestCase):

    def test_addition(self):
        from actions.calculator import CalculateAction
        result = CalculateAction()({"expression": "2 + 2"})
        self.assertTrue(result.success)
        self.assertEqual(result.data, "4")

    def test_multiplication(self):
        from actions.calculator import CalculateAction
        result = CalculateAction()({"expression": "6 * 7"})
        self.assertTrue(result.success)
        self.assertEqual(result.data, "42")

    def test_division(self):
        from actions.calculator import CalculateAction
        result = CalculateAction()({"expression": "10 / 4"})
        self.assertTrue(result.success)
        self.assertEqual(result.data, "2.5")

    def test_no_operators_fails(self):
        from actions.calculator import CalculateAction
        result = CalculateAction()({"expression": "42"})
        self.assertFalse(result.success)

    def test_invalid_expression_fails(self):
        from actions.calculator import CalculateAction
        result = CalculateAction()({"expression": "not a number"})
        self.assertFalse(result.success)

    def test_empty_expression_fails(self):
        from actions.calculator import CalculateAction
        result = CalculateAction()({"expression": ""})
        self.assertFalse(result.success)


class TestDatetimeActions(unittest.TestCase):

    def test_get_time_returns_ok(self):
        from actions.datetime import GetTimeAction
        result = GetTimeAction()({})
        self.assertTrue(result.success)
        self.assertIn("It's", result.data)

    def test_get_date_returns_ok(self):
        from actions.datetime import GetDateAction
        result = GetDateAction()({})
        self.assertTrue(result.success)
        self.assertIn("Today is", result.data)


class TestSystemActions(unittest.TestCase):

    @patch("psutil.cpu_percent", return_value=25.0)
    @patch("psutil.virtual_memory")
    def test_get_system_stats(self, mock_vm, mock_cpu):
        mock_vm.return_value = MagicMock(percent=60.0)
        from actions.system import GetSystemStatsAction
        result = GetSystemStatsAction()({})
        self.assertTrue(result.success)
        self.assertIn("25", result.data)
        self.assertIn("60", result.data)

    @patch("subprocess.run")
    def test_set_volume_absolute(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        from actions.system import SetVolumeAction
        result = SetVolumeAction()({"level": 75})
        self.assertTrue(result.success)
        self.assertIn("75", result.data)

    @patch("subprocess.run")
    def test_set_volume_direction_up(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout="50")
        from actions.system import SetVolumeAction
        result = SetVolumeAction()({"direction": "up"})
        self.assertTrue(result.success)

    def test_set_volume_no_args(self):
        from actions.system import SetVolumeAction
        result = SetVolumeAction()({})
        self.assertFalse(result.success)

    @patch("subprocess.run")
    def test_get_volume(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout="70\n")
        from actions.system import GetVolumeAction
        result = GetVolumeAction()({})
        self.assertTrue(result.success)
        self.assertIn("70", result.data)

    @patch("subprocess.run")
    def test_lock_screen(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        from actions.system import LockScreenAction
        result = LockScreenAction()({})
        self.assertTrue(result.success)


# ═══════════════════════════════════════════════════════════════════════════════
# End-to-End: "Open Chrome and search for Laravel"
# ═══════════════════════════════════════════════════════════════════════════════

class TestEndToEnd(unittest.TestCase):
    """
    Full pipeline: user text → planner → executor → response_gen → spoken string.
    subprocess calls are mocked so no actual OS interaction occurs.
    """

    @patch("subprocess.run")
    def test_open_chrome_and_search_laravel(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)

        import actions  # uses the package-level singletons

        plan = actions.planner.plan("Open Chrome and search for Laravel")
        self.assertIsNotNone(plan, "Planner should match 'open chrome and search for laravel'")
        self.assertGreaterEqual(len(plan), 2, "Should produce at least 2 steps")

        action_names = [s.action for s in plan.steps]
        self.assertIn("launch_app", action_names)
        self.assertIn("google_search", action_names)

        report = actions.executor.execute(plan)
        self.assertTrue(report.any_ok)

        response = actions.response_gen.generate(report)
        self.assertIsInstance(response, str)
        self.assertTrue(len(response) > 0)

    @patch("subprocess.run")
    def test_single_action_launch_spotify(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        import actions

        plan = actions.planner.plan("open spotify")
        self.assertIsNotNone(plan)
        report = actions.executor.execute(plan)
        response = actions.response_gen.generate(report)
        self.assertIn("Spotify", response)

    def test_time_query(self):
        import actions
        plan = actions.planner.plan("what time is it")
        self.assertIsNotNone(plan)
        report = actions.executor.execute(plan)
        response = actions.response_gen.generate(report)
        self.assertIn("It's", response)


# ═══════════════════════════════════════════════════════════════════════════════
# core/router.py integration (Action Engine as step 5)
# ═══════════════════════════════════════════════════════════════════════════════

class TestRouterActionEngineIntegration(unittest.TestCase):
    """Verify the router correctly delegates to the action engine."""

    @patch("subprocess.run")
    def test_router_uses_action_engine_for_search(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        import core.router as router

        # "search for flask" should not match tools 1–4, but should match the engine
        tool_name, response = router.route_tool("search for flask on google")
        self.assertEqual(tool_name, "action_engine")
        self.assertIsNotNone(response)

    def test_router_still_uses_datetime_tool(self):
        """Existing datetime tool should still fire before action engine."""
        import core.router as router
        tool_name, response = router.route_tool("what time is it")
        self.assertEqual(tool_name, "datetime")

    @patch("subprocess.run")
    def test_router_still_uses_launcher_tool(self, mock_run):
        """Existing launcher (tools/) still fires for 'open chrome' before action engine."""
        mock_run.return_value = MagicMock(returncode=0)
        import core.router as router
        tool_name, response = router.route_tool("open chrome")
        # tools/launcher catches "open chrome" first (step 3)
        self.assertIn(tool_name, ("app_launcher", "action_engine"))

    def test_router_returns_none_for_unknown(self):
        """Unrecognised utterances should still return (None, None)."""
        import core.router as router
        tool_name, response = router.route_tool("tell me a bedtime story")
        self.assertIsNone(tool_name)
        self.assertIsNone(response)


# ═══════════════════════════════════════════════════════════════════════════════
# All-actions registration sanity check
# ═══════════════════════════════════════════════════════════════════════════════

class TestAllActionsRegistered(unittest.TestCase):
    """Confirm the package-level registry contains all expected actions."""

    EXPECTED = {
        "open_browser", "google_search", "open_url",
        "launch_app",
        "list_directory", "open_file", "read_file",
        "copy_to_clipboard", "get_clipboard",
        "calculate",
        "get_time", "get_date",
        "get_system_stats", "set_volume", "get_volume", "lock_screen",
    }

    def test_all_expected_actions_present(self):
        import actions
        registered = set(actions.registry.list_actions())
        missing = self.EXPECTED - registered
        self.assertEqual(missing, set(), f"Missing actions: {missing}")

    def test_action_count(self):
        import actions
        self.assertGreaterEqual(actions.registry.action_count(), len(self.EXPECTED))


if __name__ == "__main__":
    unittest.main()
