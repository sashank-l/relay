"""Unit tests for BudgetGuard.

The clock is always injected via _clock= so no test waits on real time.
"""

import pytest

from relay.orchestrator.budget import BudgetExceeded, BudgetGuard, BudgetSnapshot


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_guard(
    max_cost_usd: float = 1.0,
    max_steps: int = 5,
    max_seconds: float = 60.0,
    clock_value: float = 0.0,
) -> tuple[BudgetGuard, list[float]]:
    """Return a guard wired to a mutable clock list so tests can advance time."""
    tick = [clock_value]
    guard = BudgetGuard(
        max_cost_usd=max_cost_usd,
        max_steps=max_steps,
        max_seconds=max_seconds,
        _clock=lambda: tick[0],
    )
    return guard, tick


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_rejects_zero_cost_limit(self):
        with pytest.raises(ValueError, match="max_cost_usd"):
            BudgetGuard(max_cost_usd=0, max_steps=5, max_seconds=60)

    def test_rejects_negative_cost_limit(self):
        with pytest.raises(ValueError, match="max_cost_usd"):
            BudgetGuard(max_cost_usd=-1.0, max_steps=5, max_seconds=60)

    def test_rejects_zero_step_limit(self):
        with pytest.raises(ValueError, match="max_steps"):
            BudgetGuard(max_cost_usd=1.0, max_steps=0, max_seconds=60)

    def test_rejects_zero_time_limit(self):
        with pytest.raises(ValueError, match="max_seconds"):
            BudgetGuard(max_cost_usd=1.0, max_steps=5, max_seconds=0)

    def test_starts_at_zero(self):
        guard, _ = make_guard()
        assert guard.cost_usd == 0.0
        assert guard.steps == 0


# ---------------------------------------------------------------------------
# Cost cap
# ---------------------------------------------------------------------------


class TestCostCap:
    def test_single_cost_under_limit(self):
        guard, _ = make_guard(max_cost_usd=1.0)
        guard.record_cost(0.50)  # no exception
        assert guard.cost_usd == 0.50

    def test_accumulates_across_calls(self):
        guard, _ = make_guard(max_cost_usd=1.0)
        guard.record_cost(0.30)
        guard.record_cost(0.40)
        assert guard.cost_usd == pytest.approx(0.70)

    def test_exactly_at_limit_does_not_raise(self):
        guard, _ = make_guard(max_cost_usd=1.0)
        guard.record_cost(1.0)  # == limit, not over

    def test_one_cent_over_limit_raises(self):
        guard, _ = make_guard(max_cost_usd=1.0)
        guard.record_cost(0.99)
        with pytest.raises(BudgetExceeded) as exc_info:
            guard.record_cost(0.02)
        err = exc_info.value
        assert err.cap == "cost"
        assert err.used == pytest.approx(1.01)
        assert err.limit == 1.0

    def test_single_call_over_limit_raises(self):
        guard, _ = make_guard(max_cost_usd=0.10)
        with pytest.raises(BudgetExceeded) as exc_info:
            guard.record_cost(0.50)
        assert exc_info.value.cap == "cost"

    def test_zero_cost_is_a_no_op(self):
        guard, _ = make_guard(max_cost_usd=1.0)
        for _ in range(100):
            guard.record_cost(0.0)  # should never raise
        assert guard.cost_usd == 0.0

    def test_negative_amount_raises_value_error(self):
        guard, _ = make_guard()
        with pytest.raises(ValueError, match="non-negative"):
            guard.record_cost(-0.01)

    def test_cost_state_preserved_after_breach(self):
        """Accumulated cost is not rolled back when the cap is breached."""
        guard, _ = make_guard(max_cost_usd=1.0)
        guard.record_cost(0.80)
        with pytest.raises(BudgetExceeded):
            guard.record_cost(0.30)
        assert guard.cost_usd == pytest.approx(1.10)


# ---------------------------------------------------------------------------
# Step cap
# ---------------------------------------------------------------------------


class TestStepCap:
    def test_steps_under_limit(self):
        guard, _ = make_guard(max_steps=3)
        guard.record_step()
        guard.record_step()
        guard.record_step()
        assert guard.steps == 3

    def test_exactly_at_limit_does_not_raise(self):
        guard, _ = make_guard(max_steps=3)
        for _ in range(3):
            guard.record_step()

    def test_one_over_limit_raises(self):
        guard, _ = make_guard(max_steps=3)
        for _ in range(3):
            guard.record_step()
        with pytest.raises(BudgetExceeded) as exc_info:
            guard.record_step()
        err = exc_info.value
        assert err.cap == "steps"
        assert err.used == 4
        assert err.limit == 3

    def test_step_count_preserved_after_breach(self):
        guard, _ = make_guard(max_steps=2)
        guard.record_step()
        guard.record_step()
        with pytest.raises(BudgetExceeded):
            guard.record_step()
        assert guard.steps == 3


# ---------------------------------------------------------------------------
# Time cap
# ---------------------------------------------------------------------------


class TestTimeCap:
    def test_no_exception_within_time_limit(self):
        guard, tick = make_guard(max_seconds=60.0)
        tick[0] = 30.0   # 30 s elapsed
        guard.check()    # no exception

    def test_exactly_at_limit_does_not_raise(self):
        guard, tick = make_guard(max_seconds=60.0)
        tick[0] = 60.0
        guard.check()

    def test_one_second_over_raises(self):
        guard, tick = make_guard(max_seconds=60.0)
        tick[0] = 61.0
        with pytest.raises(BudgetExceeded) as exc_info:
            guard.check()
        err = exc_info.value
        assert err.cap == "time"
        assert err.used == pytest.approx(61.0)
        assert err.limit == 60.0

    def test_elapsed_seconds_property(self):
        guard, tick = make_guard(max_seconds=60.0)
        tick[0] = 15.0
        assert guard.elapsed_seconds == pytest.approx(15.0)

    def test_time_cap_only_detectable_via_check(self):
        """record_cost and record_step don't poll the clock."""
        guard, tick = make_guard(max_seconds=10.0)
        tick[0] = 999.0   # way past the limit
        # these must not raise — time is only checked by check()
        guard.record_cost(0.01)
        guard.record_step()


# ---------------------------------------------------------------------------
# check() catches all three caps
# ---------------------------------------------------------------------------


class TestExplicitCheck:
    def test_check_passes_when_all_under(self):
        guard, tick = make_guard(max_cost_usd=1.0, max_steps=5, max_seconds=60.0)
        guard.record_cost(0.50)
        guard.record_step()
        tick[0] = 30.0
        guard.check()  # no exception

    def test_check_catches_cost_breach(self):
        guard, _ = make_guard(max_cost_usd=1.0)
        guard._cost_usd = 1.50  # force internal state past limit
        with pytest.raises(BudgetExceeded) as exc_info:
            guard.check()
        assert exc_info.value.cap == "cost"

    def test_check_catches_step_breach(self):
        guard, _ = make_guard(max_steps=5)
        guard._steps = 6  # force past limit
        with pytest.raises(BudgetExceeded) as exc_info:
            guard.check()
        assert exc_info.value.cap == "steps"

    def test_time_checked_before_cost_and_steps(self):
        """Time cap takes priority in check() to surface the most actionable limit."""
        guard, tick = make_guard(max_cost_usd=1.0, max_steps=5, max_seconds=60.0)
        guard._cost_usd = 99.0   # cost also over
        guard._steps = 99        # steps also over
        tick[0] = 999.0          # time also over
        with pytest.raises(BudgetExceeded) as exc_info:
            guard.check()
        assert exc_info.value.cap == "time"


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------


class TestSnapshot:
    def test_snapshot_reflects_current_state(self):
        guard, tick = make_guard(max_cost_usd=2.0, max_steps=10, max_seconds=120.0)
        guard.record_cost(0.75)
        guard.record_step()
        guard.record_step()
        tick[0] = 45.0

        snap = guard.snapshot()
        assert isinstance(snap, BudgetSnapshot)
        assert snap.cost_usd == pytest.approx(0.75)
        assert snap.cost_limit == 2.0
        assert snap.steps == 2
        assert snap.steps_limit == 10
        assert snap.elapsed_seconds == pytest.approx(45.0)
        assert snap.seconds_limit == 120.0

    def test_snapshot_is_frozen(self):
        guard, _ = make_guard()
        snap = guard.snapshot()
        with pytest.raises(Exception):  # dataclass(frozen=True) raises FrozenInstanceError
            snap.cost_usd = 99.0  # type: ignore[misc]

    def test_cost_pct(self):
        guard, _ = make_guard(max_cost_usd=2.0)
        guard.record_cost(1.0)
        assert guard.snapshot().cost_pct == pytest.approx(0.50)

    def test_steps_pct(self):
        guard, _ = make_guard(max_steps=4)
        guard.record_step()
        assert guard.snapshot().steps_pct == pytest.approx(0.25)

    def test_time_pct(self):
        guard, tick = make_guard(max_seconds=100.0)
        tick[0] = 25.0
        assert guard.snapshot().time_pct == pytest.approx(0.25)

    def test_snapshot_is_a_point_in_time(self):
        """A snapshot taken earlier should not update when more cost is recorded."""
        guard, _ = make_guard(max_cost_usd=2.0)
        guard.record_cost(0.10)
        snap = guard.snapshot()
        guard.record_cost(0.50)
        assert snap.cost_usd == pytest.approx(0.10)  # unchanged


# ---------------------------------------------------------------------------
# BudgetExceeded exception shape
# ---------------------------------------------------------------------------


class TestBudgetExceededException:
    def test_str_contains_cap_name(self):
        err = BudgetExceeded("cost", used=1.5, limit=1.0)
        assert "cost" in str(err)

    def test_attributes_accessible(self):
        err = BudgetExceeded("steps", used=6, limit=5)
        assert err.cap == "steps"
        assert err.used == 6
        assert err.limit == 5

    def test_is_exception(self):
        assert isinstance(BudgetExceeded("time", 61, 60), Exception)
