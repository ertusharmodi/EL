"""
planner/__init__.py — Action Planner & Confirmation System.

Sits above the actions/ engine. Provides structured planning, risk evaluation,
and confirmation gating for high-risk actions.
"""

from planner.planner import PlannerEngine
from planner.executor import PlannerExecutor

# Singletons
engine = PlannerEngine()
executor = PlannerExecutor()

__all__ = ["engine", "executor", "PlannerEngine", "PlannerExecutor"]
