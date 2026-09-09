"""
actions/registry.py — Central thread-safe registry for all Action Engine actions.

Usage:
    from actions.registry import ActionRegistry

    registry = ActionRegistry()
    registry.register(MyAction())
    result = registry.dispatch("my_action", {"arg": "value"})
"""

from __future__ import annotations

import threading
from typing import Dict, List, Optional

from actions.base import ActionResult, BaseAction


class ActionRegistry:
    """
    Thread-safe registry that stores and dispatches BaseAction instances.

    All public methods acquire an RLock, making the registry safe for use
    from multiple threads (e.g., the voice loop + async context updater).

    Design:
        - Actions are stored by their ``name`` attribute.
        - Re-registering an action under the same name silently overwrites
          the previous one (useful for hot-reloading in tests).
        - ``dispatch()`` is the primary entry point; it resolves the action
          and delegates to its ``__call__`` (timed + exception-safe) wrapper.
    """

    def __init__(self) -> None:
        self._lock: threading.RLock = threading.RLock()
        self._actions: Dict[str, BaseAction] = {}

    # ── Registration ──────────────────────────────────────────────────────────

    def register(self, action: BaseAction) -> None:
        """
        Register an action instance.

        Args:
            action: A fully initialised BaseAction subclass.

        Raises:
            TypeError: If action is not a BaseAction subclass.
            ValueError: If action.name is empty.
        """
        if not isinstance(action, BaseAction):
            raise TypeError(
                f"Expected BaseAction subclass, got {type(action).__name__!r}"
            )
        if not action.name:
            raise ValueError("Action must have a non-empty 'name' attribute.")

        with self._lock:
            self._actions[action.name] = action

    def register_all(self, actions: List[BaseAction]) -> None:
        """Batch-register a list of actions."""
        for action in actions:
            self.register(action)

    # ── Lookup ────────────────────────────────────────────────────────────────

    def get(self, name: str) -> Optional[BaseAction]:
        """
        Return the action registered under *name*, or None if not found.

        Args:
            name: The action's unique identifier string.

        Returns:
            The BaseAction instance, or None.
        """
        with self._lock:
            return self._actions.get(name)

    def has(self, name: str) -> bool:
        """Return True if an action with this name is registered."""
        with self._lock:
            return name in self._actions

    def list_actions(self) -> List[str]:
        """Return a sorted list of all registered action names."""
        with self._lock:
            return sorted(self._actions.keys())

    def action_count(self) -> int:
        """Return the number of registered actions."""
        with self._lock:
            return len(self._actions)

    # ── Dispatch ──────────────────────────────────────────────────────────────

    def dispatch(self, name: str, arguments: dict | None = None) -> ActionResult:
        """
        Look up and execute the named action.

        Args:
            name:      Registered action name.
            arguments: Arguments dict passed to the action's execute().

        Returns:
            ActionResult — always; wraps missing-action errors as failures.
        """
        if arguments is None:
            arguments = {}

        action = self.get(name)
        if action is None:
            return ActionResult.fail(
                error=f"Unknown action: {name!r}. Available: {self.list_actions()}",
                action=name,
            )
        # Delegate to __call__ (timed + exception-safe)
        return action(arguments)

    # ── Dev helpers ───────────────────────────────────────────────────────────

    def unregister(self, name: str) -> bool:
        """
        Remove an action by name (useful in tests for isolation).

        Returns:
            True if the action existed and was removed, False otherwise.
        """
        with self._lock:
            return self._actions.pop(name, None) is not None

    def clear(self) -> None:
        """Remove all registered actions (useful in tests)."""
        with self._lock:
            self._actions.clear()

    def __repr__(self) -> str:  # pragma: no cover
        return f"<ActionRegistry actions={self.list_actions()}>"
