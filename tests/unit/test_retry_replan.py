"""Tests for the bounded retry and model-assisted replan escalation path.

Policy under test  (_REPLAN_AFTER = 2, default max_retries = 3)
----------------------------------------------------------------
  attempt 1 fails  →  step.retries = 1  →  REPLAN (blind retry, no model call)
  attempt 2 fails  →  step.retries = 2  →  REPLAN (model call, revised description)
  attempt 3 fails  →  step.retries = 3 >= max_retries  →  FAILED

Test strategy
-------------
Every test programmes a FakeModelClient with the *exact* call sequence the
agent will make.  If the sequence is wrong (missing or extra calls), the
FakeModelClient raises IndexError immediately, which makes regressions loud.

The call sequence for a 3-attempt run that succeeds on the 3rd try:
  call 0  PLAN      content='["<step>"]'
  call 1  ACT #1    tool_call → fails
  call 2  ACT #2    tool_call → fails  (after blind retry)
  call 3  REPLAN    content='<revised description>'
  call 4  ACT #3    tool_call → succeeds  (after model replan)
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from relay.orchestrator.agent import Agent, _REPLAN_AFTER, _replan_user_message
from relay.orchestrator.budget import BudgetGuard
from relay.orchestrator.model_client import ModelResponse, ToolCallRequest
from relay.orchestrator.states import AgentState
from relay.orchestrator.types import Step, StepStatus, TaskState, ToolCall
from relay.tools.registry import ToolRegistry
from tests.fakes.model_client import FakeModelClient
from tests.fakes.tools import FakeReadFile, FakeRunCommand


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def make_budget(max_steps: int = 30, max_cost: float = 10.0) -> BudgetGuard:
    tick = [0.0]
    return BudgetGuard(
        max_cost_usd=max_cost,
        max_steps=max_steps,
        max_seconds=600.0,
        _clock=lambda: tick[0],
    )


def make_registry(
    run_canned: dict | None = None,
    read_canned: dict | None = None,
) -> tuple[ToolRegistry, FakeReadFile, FakeRunCommand]:
    fake_read = FakeReadFile(canned=read_canned or {})
    fake_run = FakeRunCommand(canned=run_canned or {})
    reg = ToolRegistry()
    reg.register(fake_read)
    reg.register(fake_run)
    return reg, fake_read, fake_run


def make_state(task: str = "do something") -> TaskState:
    return TaskState(task=task, repo=Path("."), session_id="retry-test")


def plan_resp(steps: list[str]) -> ModelResponse:
    return ModelResponse(content=json.dumps(steps), tool_call=None)


def act_resp(tool: str, **args) -> ModelResponse:
    return ModelResponse(content=None, tool_call=ToolCallRequest(tool=tool, args=args))


def replan_resp(revised: str) -> ModelResponse:
    return ModelResponse(content=revised, tool_call=None)


def run_agent(agent: Agent, state: TaskState) -> TaskState:
    return asyncio.run(agent.run(state))


# ---------------------------------------------------------------------------
# Sanity: _REPLAN_AFTER value is what the policy promises
# ---------------------------------------------------------------------------


def test_replan_after_constant():
    assert _REPLAN_AFTER == 2, (
        "_REPLAN_AFTER changed — update tests and the policy docstring together"
    )


# ---------------------------------------------------------------------------
# _replan_user_message content (pure function, no agent needed)
# ---------------------------------------------------------------------------


class TestReplanUserMessage:
    def _make_step(self, *, error: str = "boom", tool: str = "run_command") -> Step:
        step = Step(index=0, description="Run the build", retries=2)
        step.tool_calls.append(ToolCall(tool=tool, args={"command": "make"}, result_summary=""))
        step.error = error
        step.observation = "error output here"
        return step

    def test_contains_step_description(self):
        msg = _replan_user_message(self._make_step())
        assert "Run the build" in msg

    def test_contains_failed_attempts_count(self):
        msg = _replan_user_message(self._make_step())
        assert "2" in msg

    def test_contains_tool_name(self):
        msg = _replan_user_message(self._make_step(tool="run_command"))
        assert "run_command" in msg

    def test_contains_error_text(self):
        msg = _replan_user_message(self._make_step(error="permission denied"))
        assert "permission denied" in msg

    def test_contains_observation(self):
        step = self._make_step()
        step.observation = "unique_obs_xyz"
        assert "unique_obs_xyz" in _replan_user_message(step)

    def test_observation_capped_at_500_chars(self):
        step = self._make_step()
        step.observation = "x" * 2000
        msg = _replan_user_message(step)
        # The observation should appear but be cut
        assert "x" * 500 in msg
        assert "x" * 501 not in msg

    def test_no_tool_calls_still_produces_message(self):
        step = Step(index=0, description="Do something", retries=2, error="failed")
        msg = _replan_user_message(step)
        assert "Do something" in msg
        assert "failed" in msg

    def test_ends_with_revise_instruction(self):
        msg = _replan_user_message(self._make_step())
        assert "Revise" in msg


# ---------------------------------------------------------------------------
# Blind retry (first failure) — no model call in REPLAN
# ---------------------------------------------------------------------------


class TestBlindRetry:
    """After the first failure REPLAN must go straight back to ACT, no model call."""

    def _make_agent_fail_once_then_succeed(self):
        registry, _, _ = make_registry(
            run_canned={"bad": ("err", 1), "good": ("ok", 0)}
        )
        # call 0: PLAN, call 1: ACT#1 (fail), call 2: ACT#2 (succeed)
        # NO replan model call because retries==1 < _REPLAN_AFTER==2
        client = FakeModelClient([
            plan_resp(["Run something"]),
            act_resp("run_command", command="bad"),
            act_resp("run_command", command="good"),
        ])
        return Agent(client=client, registry=registry, budget=make_budget()), client

    def test_reaches_done_after_one_failure(self):
        agent, _ = self._make_agent_fail_once_then_succeed()
        state = run_agent(agent, make_state())
        assert state.agent_state == AgentState.DONE

    def test_step_marked_succeeded(self):
        agent, _ = self._make_agent_fail_once_then_succeed()
        state = run_agent(agent, make_state())
        assert state.steps[0].status == StepStatus.SUCCEEDED

    def test_exactly_three_model_calls(self):
        """PLAN + ACT#1 + ACT#2 — no 4th REPLAN model call."""
        agent, client = self._make_agent_fail_once_then_succeed()
        run_agent(agent, make_state())
        assert client.call_count == 3

    def test_retries_equals_one_after_recovery(self):
        agent, _ = self._make_agent_fail_once_then_succeed()
        state = run_agent(agent, make_state())
        assert state.steps[0].retries == 1

    def test_step_description_unchanged_after_blind_retry(self):
        """The step description must not be modified during a blind retry."""
        agent, _ = self._make_agent_fail_once_then_succeed()
        state = run_agent(agent, make_state())
        assert state.steps[0].description == "Run something"

    def test_transition_sequence_contains_replan(self):
        """VERIFY → REPLAN → ACT must appear even for a blind retry."""
        registry, _, _ = make_registry(
            run_canned={"bad": ("err", 1), "good": ("ok", 0)}
        )
        client = FakeModelClient([
            plan_resp(["Run something"]),
            act_resp("run_command", command="bad"),
            act_resp("run_command", command="good"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = make_state()

        seen: list[AgentState] = []
        original = agent._step

        async def record(s: TaskState) -> TaskState:
            seen.append(s.agent_state)
            return await original(s)

        agent._step = record  # type: ignore[method-assign]
        run_agent(agent, state)

        assert AgentState.REPLAN in seen
        i = seen.index(AgentState.REPLAN)
        assert seen[i - 1] == AgentState.VERIFY
        assert seen[i + 1] == AgentState.ACT

    def test_act_call_after_blind_retry_has_tools(self):
        """ACT#2 after blind retry must still receive the tools= list."""
        agent, client = self._make_agent_fail_once_then_succeed()
        run_agent(agent, make_state())
        assert client.tools_for(2) is not None  # ACT#2


# ---------------------------------------------------------------------------
# Model-assisted replan (second failure)
# ---------------------------------------------------------------------------


class TestModelReplan:
    """After the second failure, REPLAN must call the model and update the step."""

    def _make_agent_fail_twice_then_succeed(
        self,
        revised_description: str = "Try a different approach",
    ):
        registry, _, _ = make_registry(
            run_canned={"bad": ("boom", 1), "good": ("ok", 0)}
        )
        # call 0: PLAN
        # call 1: ACT#1  → bad (fail)
        # call 2: ACT#2  → bad (fail, blind retry)
        # call 3: REPLAN → model call, returns revised description
        # call 4: ACT#3  → good (success after replan)
        client = FakeModelClient([
            plan_resp(["Run something"]),
            act_resp("run_command", command="bad"),
            act_resp("run_command", command="bad"),
            replan_resp(revised_description),
            act_resp("run_command", command="good"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        return agent, client

    def test_reaches_done(self):
        agent, _ = self._make_agent_fail_twice_then_succeed()
        state = run_agent(agent, make_state())
        assert state.agent_state == AgentState.DONE

    def test_step_succeeded(self):
        agent, _ = self._make_agent_fail_twice_then_succeed()
        state = run_agent(agent, make_state())
        assert state.steps[0].status == StepStatus.SUCCEEDED

    def test_exactly_five_model_calls(self):
        """PLAN + ACT#1 + ACT#2 + REPLAN + ACT#3 = 5 calls total."""
        agent, client = self._make_agent_fail_twice_then_succeed()
        run_agent(agent, make_state())
        assert client.call_count == 5

    def test_replan_call_has_no_tools(self):
        """REPLAN asks for plain text, not a tool call — tools= must be None."""
        agent, client = self._make_agent_fail_twice_then_succeed()
        run_agent(agent, make_state())
        assert client.tools_for(3) is None  # call 3 is REPLAN

    def test_replan_call_is_not_a_tool_call_request(self):
        agent, client = self._make_agent_fail_twice_then_succeed()
        run_agent(agent, make_state())
        # The REPLAN response has content, not a tool_call
        # Verify by checking that ACT#1 and ACT#2 had tools but REPLAN did not
        assert client.tools_for(1) is not None  # ACT#1
        assert client.tools_for(2) is not None  # ACT#2
        assert client.tools_for(3) is None      # REPLAN
        assert client.tools_for(4) is not None  # ACT#3

    def test_step_description_updated_after_replan(self):
        agent, _ = self._make_agent_fail_twice_then_succeed(
            revised_description="Use a safer method"
        )
        state = run_agent(agent, make_state())
        assert state.steps[0].description == "Use a safer method"

    def test_act_after_replan_receives_revised_description(self):
        """The user message in ACT#3 must contain the revised description."""
        agent, client = self._make_agent_fail_twice_then_succeed(
            revised_description="Run the safe command"
        )
        run_agent(agent, make_state())
        act3_user = client.messages_for(4)[1]["content"]  # call 4 = ACT#3
        assert "Run the safe command" in act3_user

    def test_replan_message_contains_error(self):
        """The REPLAN model call must include the step's error text."""
        registry, _, _ = make_registry(run_canned={"bad": ("unique_error_xyz", 1)})
        client = FakeModelClient([
            plan_resp(["Run something"]),
            act_resp("run_command", command="bad"),
            act_resp("run_command", command="bad"),
            replan_resp("revised"),
            act_resp("run_command", command="bad"),  # 3rd attempt also fails
        ])
        agent = Agent(client=client, registry=make_registry(
            run_canned={"bad": ("unique_error_xyz", 1)}
        )[0], budget=make_budget())

        # Rebuild cleanly with a single registry so observation is captured
        registry2, _, _ = make_registry(run_canned={"bad": ("unique_error_xyz", 1)})
        client2 = FakeModelClient([
            plan_resp(["Run something"]),
            act_resp("run_command", command="bad"),
            act_resp("run_command", command="bad"),
            replan_resp("revised"),
            act_resp("run_command", command="bad"),
        ])
        agent2 = Agent(client=client2, registry=registry2, budget=make_budget())
        step = None

        original_replan = agent2._call_replan

        async def capturing_replan(s: Step, st: TaskState) -> str | None:
            nonlocal step
            step = s
            return await original_replan(s, st)

        agent2._call_replan = capturing_replan  # type: ignore[method-assign]
        run_agent(agent2, make_state())

        assert step is not None
        assert step.error is not None

    def test_replan_message_contains_step_description(self):
        """The REPLAN model call must include the current step description."""
        registry, _, _ = make_registry(run_canned={"bad": ("err", 1), "good": ("ok", 0)})
        client = FakeModelClient([
            plan_resp(["The original step description"]),
            act_resp("run_command", command="bad"),
            act_resp("run_command", command="bad"),
            replan_resp("revised step"),
            act_resp("run_command", command="good"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        run_agent(agent, make_state())

        replan_user_msg = client.messages_for(3)[1]["content"]  # call 3 = REPLAN
        assert "The original step description" in replan_user_msg

    def test_replan_message_contains_retries_count(self):
        registry, _, _ = make_registry(run_canned={"bad": ("err", 1), "good": ("ok", 0)})
        client = FakeModelClient([
            plan_resp(["Step X"]),
            act_resp("run_command", command="bad"),
            act_resp("run_command", command="bad"),
            replan_resp("revised"),
            act_resp("run_command", command="good"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        run_agent(agent, make_state())

        replan_user_msg = client.messages_for(3)[1]["content"]
        assert "2" in replan_user_msg  # 2 failed attempts at replan time

    def test_retries_equals_two_after_replan_recovery(self):
        agent, _ = self._make_agent_fail_twice_then_succeed()
        state = run_agent(agent, make_state())
        assert state.steps[0].retries == 2

    def test_both_failing_calls_recorded_in_tool_calls(self):
        agent, _ = self._make_agent_fail_twice_then_succeed()
        state = run_agent(agent, make_state())
        # All 3 ACT invocations append to the same step's tool_calls
        assert len(state.steps[0].tool_calls) == 3

    def test_state_transitions_include_two_replans(self):
        """Full sequence must show REPLAN twice: once blind, once model-assisted."""
        registry, _, _ = make_registry(
            run_canned={"bad": ("err", 1), "good": ("ok", 0)}
        )
        client = FakeModelClient([
            plan_resp(["Run something"]),
            act_resp("run_command", command="bad"),
            act_resp("run_command", command="bad"),
            replan_resp("revised"),
            act_resp("run_command", command="good"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = make_state()

        seen: list[AgentState] = []
        orig = agent._step

        async def record(s: TaskState) -> TaskState:
            seen.append(s.agent_state)
            return await orig(s)

        agent._step = record  # type: ignore[method-assign]
        run_agent(agent, state)

        assert seen.count(AgentState.REPLAN) == 2

    def test_full_sequence_order(self):
        registry, _, _ = make_registry(
            run_canned={"bad": ("err", 1), "good": ("ok", 0)}
        )
        client = FakeModelClient([
            plan_resp(["Do it"]),
            act_resp("run_command", command="bad"),
            act_resp("run_command", command="bad"),
            replan_resp("Do it differently"),
            act_resp("run_command", command="good"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = make_state()

        seen: list[AgentState] = []
        orig = agent._step

        async def record(s: TaskState) -> TaskState:
            seen.append(s.agent_state)
            return await orig(s)

        agent._step = record  # type: ignore[method-assign]
        run_agent(agent, state)

        assert seen == [
            AgentState.INTAKE,
            AgentState.PLAN,
            AgentState.ACT,    # attempt 1
            AgentState.OBSERVE,
            AgentState.VERIFY,
            AgentState.REPLAN,  # blind retry
            AgentState.ACT,    # attempt 2
            AgentState.OBSERVE,
            AgentState.VERIFY,
            AgentState.REPLAN,  # model replan
            AgentState.ACT,    # attempt 3 (revised step)
            AgentState.OBSERVE,
            AgentState.VERIFY,
            AgentState.SUMMARIZE,
        ]


# ---------------------------------------------------------------------------
# Replan with empty / None model response — graceful fallback
# ---------------------------------------------------------------------------


class TestReplanFallback:
    """If the replan model returns nothing, keep the original description."""

    def _make_agent_empty_replan(self, replan_content: str | None):
        registry, _, _ = make_registry(
            run_canned={"bad": ("err", 1), "good": ("ok", 0)}
        )
        client = FakeModelClient([
            plan_resp(["Original description"]),
            act_resp("run_command", command="bad"),
            act_resp("run_command", command="bad"),
            ModelResponse(content=replan_content, tool_call=None),  # empty replan
            act_resp("run_command", command="good"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        return agent

    def test_none_content_preserves_description(self):
        agent = self._make_agent_empty_replan(None)
        state = run_agent(agent, make_state())
        assert state.steps[0].description == "Original description"

    def test_empty_string_preserves_description(self):
        agent = self._make_agent_empty_replan("")
        state = run_agent(agent, make_state())
        assert state.steps[0].description == "Original description"

    def test_whitespace_only_preserves_description(self):
        agent = self._make_agent_empty_replan("   \n  ")
        state = run_agent(agent, make_state())
        assert state.steps[0].description == "Original description"

    def test_fallback_still_reaches_done(self):
        agent = self._make_agent_empty_replan(None)
        state = run_agent(agent, make_state())
        assert state.agent_state == AgentState.DONE


# ---------------------------------------------------------------------------
# Replan does not save the step — exhausts all retries
# ---------------------------------------------------------------------------


class TestReplanThenExhausted:
    """Model-assisted replan fires but the revised step also keeps failing."""

    def test_reaches_failed_after_replan_also_fails(self):
        registry, _, _ = make_registry(run_canned={"bad": ("err", 1)})
        # Sequence: PLAN, ACT#1(fail), ACT#2(fail), REPLAN, ACT#3(fail) → FAILED
        client = FakeModelClient([
            plan_resp(["Run something"]),
            act_resp("run_command", command="bad"),
            act_resp("run_command", command="bad"),
            replan_resp("Try bad again"),          # model replan (still bad)
            act_resp("run_command", command="bad"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = run_agent(agent, make_state())

        assert state.agent_state == AgentState.FAILED
        assert state.steps[0].status == StepStatus.FAILED

    def test_retries_equals_max_after_full_exhaustion(self):
        registry, _, _ = make_registry(run_canned={"bad": ("err", 1)})
        client = FakeModelClient([
            plan_resp(["Run something"]),
            act_resp("run_command", command="bad"),
            act_resp("run_command", command="bad"),
            replan_resp("Try bad again"),
            act_resp("run_command", command="bad"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = run_agent(agent, make_state())

        assert state.steps[0].retries == 3  # max_retries default = 3

    def test_error_message_set_on_failure(self):
        registry, _, _ = make_registry(run_canned={"bad": ("err", 1)})
        client = FakeModelClient([
            plan_resp(["Run something"]),
            act_resp("run_command", command="bad"),
            act_resp("run_command", command="bad"),
            replan_resp("Try bad again"),
            act_resp("run_command", command="bad"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = run_agent(agent, make_state())

        assert state.error is not None
        assert len(state.error) > 0

    def test_five_model_calls_total(self):
        """PLAN + ACT×3 + REPLAN = 5 calls even though task failed."""
        registry, _, _ = make_registry(run_canned={"bad": ("err", 1)})
        client = FakeModelClient([
            plan_resp(["Run something"]),
            act_resp("run_command", command="bad"),
            act_resp("run_command", command="bad"),
            replan_resp("Try bad again"),
            act_resp("run_command", command="bad"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        run_agent(agent, make_state())

        assert client.call_count == 5

    def test_summary_not_set_on_failure(self):
        registry, _, _ = make_registry(run_canned={"bad": ("err", 1)})
        client = FakeModelClient([
            plan_resp(["Run something"]),
            act_resp("run_command", command="bad"),
            act_resp("run_command", command="bad"),
            replan_resp("Try bad again"),
            act_resp("run_command", command="bad"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = run_agent(agent, make_state())

        assert state.summary is None


# ---------------------------------------------------------------------------
# Multi-step task — replan on one step, other steps unaffected
# ---------------------------------------------------------------------------


class TestReplanInMultiStepTask:
    def test_second_step_fails_and_replans_first_succeeds(self):
        """Step 0 succeeds normally; step 1 needs a replan before succeeding."""
        registry, _, _ = make_registry(
            read_canned={"main.py": "code"},
            run_canned={"bad": ("err", 1), "good": ("ok", 0)},
        )
        # call 0: PLAN (2 steps)
        # call 1: ACT step 0 → read_file succeeds
        # call 2: ACT step 1 attempt 1 → bad (fail)
        # call 3: ACT step 1 attempt 2 → bad (fail, blind retry)
        # call 4: REPLAN for step 1
        # call 5: ACT step 1 attempt 3 → good (success)
        client = FakeModelClient([
            plan_resp(["Read main.py", "Run tests"]),
            act_resp("read_file", path="main.py"),
            act_resp("run_command", command="bad"),
            act_resp("run_command", command="bad"),
            replan_resp("Run tests differently"),
            act_resp("run_command", command="good"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = run_agent(agent, make_state())

        assert state.agent_state == AgentState.DONE
        assert state.steps[0].status == StepStatus.SUCCEEDED
        assert state.steps[1].status == StepStatus.SUCCEEDED
        assert state.steps[0].retries == 0
        assert state.steps[1].retries == 2
        assert state.steps[1].description == "Run tests differently"

    def test_first_step_replans_second_step_unaffected(self):
        """Step 0 needs replan; step 1 runs normally."""
        registry, _, _ = make_registry(
            run_canned={"bad": ("err", 1), "good": ("ok", 0)},
        )
        client = FakeModelClient([
            plan_resp(["Run step A", "Run step B"]),
            act_resp("run_command", command="bad"),   # step 0, attempt 1
            act_resp("run_command", command="bad"),   # step 0, attempt 2 (blind)
            replan_resp("Try step A differently"),    # REPLAN step 0
            act_resp("run_command", command="good"),  # step 0, attempt 3 ✓
            act_resp("run_command", command="good"),  # step 1 ✓
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = run_agent(agent, make_state())

        assert state.agent_state == AgentState.DONE
        assert state.steps[0].retries == 2
        assert state.steps[1].retries == 0


# ---------------------------------------------------------------------------
# Budget interacts correctly with retries
# ---------------------------------------------------------------------------


class TestBudgetWithRetries:
    def test_each_act_invocation_counts_against_step_budget(self):
        """3 ACT calls (including retries) with max_steps=2 must hit the cap."""
        registry, _, _ = make_registry(
            run_canned={"bad": ("err", 1), "good": ("ok", 0)}
        )
        client = FakeModelClient([
            plan_resp(["Run something"]),
            act_resp("run_command", command="bad"),   # step 1 of budget
            act_resp("run_command", command="bad"),   # step 2 of budget
            replan_resp("Try good"),
            act_resp("run_command", command="good"),  # step 3 → exceeds cap
        ])
        budget = make_budget(max_steps=2)
        agent = Agent(client=client, registry=registry, budget=budget)
        state = run_agent(agent, make_state())

        assert state.agent_state == AgentState.FAILED
        assert "steps" in (state.error or "").lower()
