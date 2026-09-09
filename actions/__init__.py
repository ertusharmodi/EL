"""
actions/__init__.py — Action Engine package initialiser.

Imports every action module, registers all actions into the shared
`registry` singleton, and exports the core pipeline objects so callers
can import them with a single line:

    from actions import registry, planner, executor, response_gen

The module-level `registry` singleton is thread-safe and shared across
the entire process — the same instance is used by the engine loop,
the executor, and any unit tests that import this package.
"""

from actions.registry import ActionRegistry
from actions.planner  import ActionPlanner
from actions.executor import ActionExecutor
from actions.response import ResponseGenerator

# ── Singleton objects ─────────────────────────────────────────────────────────
registry     = ActionRegistry()
planner      = ActionPlanner()
executor     = ActionExecutor(registry)
response_gen = ResponseGenerator()

# ── Register all built-in actions ─────────────────────────────────────────────
from actions import browser, launcher, filesystem, clipboard, calculator, datetime, system  # noqa: E402

for _module in (browser, launcher, filesystem, clipboard, calculator, datetime, system):
    registry.register_all(_module.ALL)

# ── Public API ─────────────────────────────────────────────────────────────────
__all__ = [
    "registry",
    "planner",
    "executor",
    "response_gen",
    "ActionRegistry",
    "ActionPlanner",
    "ActionExecutor",
    "ResponseGenerator",
]
