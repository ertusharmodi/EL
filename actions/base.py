"""
actions/base.py — Common contract for every action in the Action Engine.

Every action module must subclass BaseAction and implement execute().
The execute() method always returns an ActionResult so callers never
need to catch exceptions — errors are wrapped and surfaced as data.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


# ── Result ────────────────────────────────────────────────────────────────────

@dataclass
class ActionResult:
    """
    Immutable result returned by every action.

    Attributes:
        success:    True if the action completed without error.
        data:       Primary output payload (string, dict, list, …).
        error:      Human-readable error message when success=False.
        action:     Name of the action that produced this result.
        duration_ms: Wall-clock time the execute() call took, in milliseconds.
    """
    success: bool
    data: Any = None
    error: Optional[str] = None
    action: str = ""
    duration_ms: float = 0.0

    @classmethod
    def ok(cls, data: Any, action: str = "", duration_ms: float = 0.0) -> "ActionResult":
        return cls(success=True, data=data, action=action, duration_ms=duration_ms)

    @classmethod
    def fail(cls, error: str, action: str = "", duration_ms: float = 0.0) -> "ActionResult":
        return cls(success=False, error=error, action=action, duration_ms=duration_ms)

    def __repr__(self) -> str:  # pragma: no cover
        if self.success:
            return f"ActionResult(ok, action={self.action!r}, data={self.data!r})"
        return f"ActionResult(fail, action={self.action!r}, error={self.error!r})"


# ── Base Action ───────────────────────────────────────────────────────────────

class BaseAction(ABC):
    """
    Abstract base class for all Action Engine actions.

    Subclasses must:
    1. Set ``name`` (str) — unique identifier used in the registry.
    2. Set ``description`` (str) — one-line human description.
    3. Implement ``execute(arguments: dict) -> ActionResult``.

    The ``__call__`` wrapper times the call and guarantees ActionResult is
    always returned even if execute() raises an unexpected exception.
    """

    #: Unique action name, used as the registry key.
    name: str = ""

    #: One-line human description.
    description: str = ""

    @abstractmethod
    def execute(self, arguments: dict) -> ActionResult:
        """
        Run the action with the given keyword arguments.

        Args:
            arguments: Arbitrary key-value pairs specific to this action.

        Returns:
            ActionResult — always; never raises.
        """
        ...  # pragma: no cover

    def __call__(self, arguments: dict | None = None) -> ActionResult:
        """Timed, exception-safe wrapper around execute()."""
        if arguments is None:
            arguments = {}
        t0 = time.perf_counter()
        try:
            result = self.execute(arguments)
        except Exception as exc:  # noqa: BLE001
            duration_ms = (time.perf_counter() - t0) * 1000
            return ActionResult.fail(
                error=f"Unexpected error in {self.name!r}: {exc}",
                action=self.name,
                duration_ms=duration_ms,
            )
        duration_ms = (time.perf_counter() - t0) * 1000
        result.action = self.name
        result.duration_ms = duration_ms
        return result

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Action name={self.name!r}>"
