"""BudgetGuard — enforces hard caps on cost, steps, and wall-clock time.

Intentionally has zero dependencies on the model router, orchestrator logic,
or any I/O — so it can be instantiated and tested in complete isolation.

Typical usage inside the agent loop
------------------------------------
    guard = BudgetGuard(max_cost_usd=2.0, max_steps=30, max_seconds=600)

    # Before starting each step:
    guard.record_step()

    # After a model call returns its usage:
    guard.record_cost(response_cost_usd)

    # At any point (e.g. top of the loop) to catch the time cap:
    guard.check()
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class BudgetExceeded(Exception):
    """Raised when any hard cap is breached.

    Attributes
    ----------
    cap:
        Which limit was hit — one of ``"cost"``, ``"steps"``, or ``"time"``.
    used:
        The value that caused the breach (USD, step count, or seconds).
    limit:
        The configured ceiling for that cap.
    """

    def __init__(self, cap: str, used: float, limit: float) -> None:
        self.cap = cap
        self.used = used
        self.limit = limit
        super().__init__(
            f"Budget exceeded [{cap}]: used {used:.4g}, limit {limit:.4g}"
        )


# ---------------------------------------------------------------------------
# Snapshot — read-only view of current consumption (for telemetry / display)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BudgetSnapshot:
    cost_usd: float
    cost_limit: float
    steps: int
    steps_limit: int
    elapsed_seconds: float
    seconds_limit: float

    @property
    def cost_pct(self) -> float:
        return self.cost_usd / self.cost_limit if self.cost_limit else 0.0

    @property
    def steps_pct(self) -> float:
        return self.steps / self.steps_limit if self.steps_limit else 0.0

    @property
    def time_pct(self) -> float:
        return self.elapsed_seconds / self.seconds_limit if self.seconds_limit else 0.0


# ---------------------------------------------------------------------------
# BudgetGuard
# ---------------------------------------------------------------------------


class BudgetGuard:
    """Tracks cumulative spend, step count, and elapsed time.

    All three caps are enforced eagerly — the moment a cap is breached,
    ``BudgetExceeded`` is raised so the caller can abort cleanly.

    Parameters
    ----------
    max_cost_usd:
        Hard ceiling on total model-API spend for the task.
    max_steps:
        Hard ceiling on the number of ACT-phase steps.
    max_seconds:
        Hard ceiling on wall-clock time since ``BudgetGuard`` was created.
    _clock:
        Injected callable that returns the current time in seconds.
        Defaults to ``time.monotonic``; override in tests to avoid real waits.
    """

    def __init__(
        self,
        max_cost_usd: float,
        max_steps: int,
        max_seconds: float,
        *,
        _clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_cost_usd <= 0:
            raise ValueError(f"max_cost_usd must be positive, got {max_cost_usd}")
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        if max_seconds <= 0:
            raise ValueError(f"max_seconds must be positive, got {max_seconds}")

        self._max_cost_usd = max_cost_usd
        self._max_steps = max_steps
        self._max_seconds = max_seconds
        self._clock = _clock

        self._cost_usd: float = 0.0
        self._steps: int = 0
        self._started_at: float = _clock()

    # ------------------------------------------------------------------
    # Recording methods — each enforces its own cap immediately
    # ------------------------------------------------------------------

    def record_cost(self, amount: float) -> None:
        """Accumulate *amount* USD and raise if the cost cap is now exceeded.

        Parameters
        ----------
        amount:
            Must be non-negative. Zero is a no-op (useful when a call is
            cached and incurs no charge).
        """
        if amount < 0:
            raise ValueError(f"Cost amount must be non-negative, got {amount}")
        self._cost_usd += amount
        if self._cost_usd > self._max_cost_usd:
            raise BudgetExceeded("cost", self._cost_usd, self._max_cost_usd)

    def record_step(self) -> None:
        """Increment the step counter and raise if the step cap is now exceeded."""
        self._steps += 1
        if self._steps > self._max_steps:
            raise BudgetExceeded("steps", self._steps, self._max_steps)

    # ------------------------------------------------------------------
    # Explicit check — call at the top of the agent loop for the time cap
    # ------------------------------------------------------------------

    def check(self) -> None:
        """Raise ``BudgetExceeded`` if any cap is currently exceeded.

        Cost and step caps are also rechecked here, but they would already
        have been caught by ``record_cost`` / ``record_step``.  The time cap
        is *only* detectable here because it advances without any explicit
        recording call.
        """
        elapsed = self.elapsed_seconds
        if elapsed > self._max_seconds:
            raise BudgetExceeded("time", elapsed, self._max_seconds)
        if self._cost_usd > self._max_cost_usd:
            raise BudgetExceeded("cost", self._cost_usd, self._max_cost_usd)
        if self._steps > self._max_steps:
            raise BudgetExceeded("steps", self._steps, self._max_steps)

    # ------------------------------------------------------------------
    # Read-only properties
    # ------------------------------------------------------------------

    @property
    def elapsed_seconds(self) -> float:
        return self._clock() - self._started_at

    @property
    def cost_usd(self) -> float:
        return self._cost_usd

    @property
    def steps(self) -> int:
        return self._steps

    def snapshot(self) -> BudgetSnapshot:
        """Return a frozen view of current consumption for telemetry."""
        return BudgetSnapshot(
            cost_usd=self._cost_usd,
            cost_limit=self._max_cost_usd,
            steps=self._steps,
            steps_limit=self._max_steps,
            elapsed_seconds=self.elapsed_seconds,
            seconds_limit=self._max_seconds,
        )
