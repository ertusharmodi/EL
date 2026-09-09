"""
core/router.py — Central tool/action dispatcher for Eleven's voice pipeline.

Call order inside engine.py (step 3):
    tool_name, response = route_tool(user_text)

Routing priority:
    1. System tool        (psutil diagnostics)
    2. DateTime tool      (time / date queries)
    3. App Launcher tool  (open <app>)
    4. Calculator tool    (math expressions)
    5. Action Engine      (multi-step desktop automation via ActionPlanner)

The Action Engine (step 5) is only invoked when the four deterministic
tools above all return None. It maps the utterance to an ActionPlan, runs
it through the ActionExecutor, and formats the result into a spoken string.

No existing tools are removed or modified.
"""

from typing import Tuple, Optional
from tools import calculator, datetime_tool, system, launcher


def route_tool(user_text: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Evaluate user_text against all available tools and the Action Engine.

    Returns:
        (tool_name, response) if a handler matched.
        (None, None) if nothing matched — caller falls back to LLM.
    """

    # 1. System Tool
    sys_resp = system.execute(user_text)
    if sys_resp is not None:
        return "system", sys_resp

    # 2. DateTime Tool
    dt_resp = datetime_tool.execute(user_text)
    if dt_resp is not None:
        return "datetime", dt_resp

    # 3. App Launcher Tool
    app_resp = launcher.execute(user_text)
    if app_resp is not None:
        return "app_launcher", app_resp

    # 4. Calculator Tool
    # Evaluated last among the simple tools to avoid intercepting normal
    # sentences that happen to contain numbers or minus signs.
    calc_resp = calculator.execute(user_text)
    if calc_resp is not None:
        return "calculator", calc_resp

    # 5. Action Engine — multi-step desktop automation (via Planner System)
    action_resp = _route_action_engine(user_text)
    if action_resp is not None:
        return "action_engine", action_resp

    return None, None


# ── Action Engine integration ─────────────────────────────────────────────────

def _route_action_engine(user_text: str) -> Optional[str]:
    """
    Attempt to match user_text to an ExecutionPlan and execute it, 
    accounting for HIGH-risk confirmation gates.

    Returns a spoken response string on success, or None if the planner
    found no matching rules (so the engine falls back to LLM).
    """
    try:
        from planner import engine as planner_engine
        from planner import executor as planner_executor

        # 1. Check for pending confirmations FIRST
        if planner_executor.has_pending():
            if planner_executor.accept_confirmation(user_text):
                return planner_executor.execute_confirmed()
            elif planner_executor.reject_confirmation(user_text):
                planner_executor.clear_pending()
                return "Action cancelled."
            else:
                # User said something unrelated. Cancel the pending plan.
                planner_executor.clear_pending()
                # Fall through to process the new utterance normally

        # 2. Build a new plan
        plan = planner_engine.build_plan(user_text)
        if plan is None:
            return None

        # 3. Execute with risk gating
        return planner_executor.execute(plan)

    except Exception:  # noqa: BLE001
        # Never crash the voice loop due to an Action Engine failure.
        import utils.logger as logger
        import traceback
        logger.debug(f"[ACTION ENGINE] Error:\n{traceback.format_exc()}")
        return None
