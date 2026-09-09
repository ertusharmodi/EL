"""
actions/calculator.py — Calculator action for the Action Engine.

Actions registered:
  - calculate : Safely evaluate a mathematical expression.

Wraps the same safe-eval logic used by tools/calculator.py but adapted
to the BaseAction interface so it integrates with the full Action Engine.
"""

from __future__ import annotations

import ast
import operator
import re

from actions.base import ActionResult, BaseAction


# ── Safe evaluator (identical to tools/calculator.py) ────────────────────────

_OPS = {
    ast.Add:  operator.add,
    ast.Sub:  operator.sub,
    ast.Mult: operator.mul,
    ast.Div:  operator.truediv,
    ast.Pow:  operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node):
    if isinstance(node, ast.Num):        # Python < 3.8
        return node.n
    elif isinstance(node, ast.Constant):
        return node.value
    elif isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    elif isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_safe_eval(node.operand))
    else:
        raise TypeError(f"Unsupported node: {type(node)}")


def _evaluate(expression: str) -> str | None:
    """
    Evaluate a math expression string, return result string or None on failure.
    """
    clean = (
        expression.lower()
        .replace("calculate", "")
        .replace("what is", "")
        .replace("=", "")
        .strip()
    )

    if not any(op in clean for op in "+-*/"):
        return None

    clean = re.sub(r"[^0-9+\-*/().]", "", clean)
    if not clean:
        return None

    try:
        tree = ast.parse(clean, mode="eval").body
        val = _safe_eval(tree)
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        if isinstance(val, float):
            return f"{val:.4f}".rstrip("0").rstrip(".")
        return str(val)
    except Exception:  # noqa: BLE001
        return None


# ── calculate ─────────────────────────────────────────────────────────────────

class CalculateAction(BaseAction):
    """
    Safely evaluate a mathematical expression.

    Arguments:
        expression (str): The math expression, e.g. "2 + 2", "12 * 8 / 4".
    """

    name = "calculate"
    description = "Evaluate a safe mathematical expression."

    def execute(self, arguments: dict) -> ActionResult:
        expression: str = arguments.get("expression", "").strip()
        if not expression:
            return ActionResult.fail("No expression provided.")

        result = _evaluate(expression)
        if result is None:
            return ActionResult.fail(f"Could not evaluate: '{expression}'")

        return ActionResult.ok(result)


# ── Exports ───────────────────────────────────────────────────────────────────

ALL = [CalculateAction()]
