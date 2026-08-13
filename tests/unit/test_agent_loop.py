"""Integration tests for the agent loop control flow.

Every test runs a full agent.run() with:
  - FakeModelClient   — pre-programmed model responses, no API calls
  - FakeReadFile / FakeRunCommand — canned tool results, no filesystem or sandbox
  - BudgetGuard with an injected clock — no real time dependency

``asyncio.run()`` is used directly so no pytest-asyncio plugin is required.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from relay.orchestrator.agent import Agent, _parse_plan
from relay.orchestrator.budget import BudgetExceeded, BudgetGuard
from relay.orchestrator.model_client import ModelResponse, ToolCallRequest
from relay.orchestrator.states import AgentState
from relay.orchestrator.types import Step, StepStatus, TaskState
from relay.tools.registry import ToolRegistry
from tests.fakes.model_client import FakeModelClient
from tests.fakes.tools import FakeReadFile, FakeRunCommand


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def make_budget(max_steps: int = 20, max_cost: float = 5.0, max_seconds: float = 60.0) -> BudgetGuard:
    tick = [0.0]
    return BudgetGuard(
        max_cost_usd=max_cost,
        max_steps=max_steps,
        max_seconds=max_seconds,
        _clock=lambda: tick[0],
    )


def make_registry(
    read_canned: dict | None = None,
    run_canned: dict | None = None,
) -> tuple[ToolRegistry, FakeReadFile, FakeRunCommand]:
    fake_read = FakeReadFile(canned=read_canned or {})
    fake_run = FakeRunCommand(canned=run_canned or {})
    reg = ToolRegistry()
    reg.register(fake_read)
    reg.register(fake_run)
    return reg, fake_read, fake_run


def make_state(task: str = "do something", repo: Path | None = None) -> TaskState:
    return TaskState(
        task=task,
        repo=repo or Path("."),
        session_id="test-session",
    )


def plan_response(steps: list[str]) -> ModelResponse:
    import json
    return ModelResponse(content=json.dumps(steps), tool_call=None)


def act_response(tool: str, **args) -> ModelResponse:
    return ModelResponse(content=None, tool_call=ToolCallRequest(tool=tool, args=args))


def run(agent: Agent, state: TaskState) -> TaskState:
    return asyncio.run(agent.run(state))


# ---------------------------------------------------------------------------
# _parse_plan unit tests (pure, no agent needed)
# ---------------------------------------------------------------------------


class TestParsePlan:
    def test_array_of_strings(self):
        steps = _parse_plan('["Step A", "Step B"]')
        assert [s.description for s in steps] == ["Step A", "Step B"]
        assert steps[0].index == 0
        assert steps[1].index == 1

    def test_array_of_dicts_with_description_key(self):
        steps = _parse_plan('[{"description": "Do X"}, {"description": "Do Y"}]')
        assert [s.description for s in steps] == ["Do X", "Do Y"]

    def test_strips_markdown_fence(self):
        raw = "```json\n[\"Step A\"]\n```"
        steps = _parse_plan(raw)
        assert steps[0].description == "Step A"

    def test_strips_plain_fence(self):
        raw = "```\n[\"Step A\"]\n```"
        assert _parse_plan(raw)[0].description == "Step A"

    def test_single_step(self):
        assert len(_parse_plan('["Only step"]')) == 1

    def test_empty_array_returns_empty_list(self):
        assert _parse_plan("[]") == []

    def test_invalid_json_raises(self):
        with pytest.raises((ValueError, Exception)):
            _parse_plan("not json")

    def test_non_array_raises(self):
        with pytest.raises(ValueError, match="array"):
            _parse_plan('{"description": "x"}')

    def test_all_steps_start_as_pending(self):
        steps = _parse_plan('["A", "B"]')
        assert all(s.status == StepStatus.PENDING for s in steps)


# ---------------------------------------------------------------------------
# Happy path — 2 steps, all tools succeed
# ---------------------------------------------------------------------------


class TestHappyPath:
    def _make_agent(self):
        registry, fake_read, fake_run = make_registry(
            read_canned={"main.py": "def main(): pass"},
            run_canned={"pytest": ("2 passed", 0)},
        )
        client = FakeModelClient([
            plan_response(["Read main.py", "Run the tests"]),
            act_response("read_file", path="main.py"),
            act_response("run_command", command="pytest"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        return agent, fake_read, fake_run, client

    def test_reaches_done(self):
        agent, _, _, _ = self._make_agent()
        state = run(agent, make_state("add a comment"))
        assert state.agent_state == AgentState.DONE

    def test_produces_two_succeeded_steps(self):
        agent, _, _, _ = self._make_agent()
        state = run(agent, make_state("add a comment"))
        assert len(state.steps) == 2
        assert state.steps[0].status == StepStatus.SUCCEEDED
        assert state.steps[1].status == StepStatus.SUCCEEDED

    def test_summary_is_set(self):
        agent, _, _, _ = self._make_agent()
        state = run(agent, make_state("add a comment"))
        assert state.summary is not None
        assert "2" in state.summary  # "Completed 2 of 2"

    def test_error_is_none(self):
        agent, _, _, _ = self._make_agent()
        state = run(agent, make_state("add a comment"))
        assert state.error is None

    def test_read_file_called_with_correct_path(self):
        agent, fake_read, _, _ = self._make_agent()
        run(agent, make_state("add a comment"))
        assert fake_read.calls == ["main.py"]

    def test_run_command_called_with_correct_command(self):
        agent, _, fake_run, _ = self._make_agent()
        run(agent, make_state("add a comment"))
        assert fake_run.calls == ["pytest"]

    def test_step_observations_are_set(self):
        agent, _, _, _ = self._make_agent()
        state = run(agent, make_state("add a comment"))
        assert state.steps[0].observation == "def main(): pass"
        assert state.steps[1].observation == "2 passed"

    def test_step_tool_calls_recorded(self):
        agent, _, _, _ = self._make_agent()
        state = run(agent, make_state("add a comment"))
        assert state.steps[0].tool_calls[0].tool == "read_file"
        assert state.steps[1].tool_calls[0].tool == "run_command"

    def test_model_called_exactly_three_times(self):
        # 1 PLAN + 2 ACT
        agent, _, _, client = self._make_agent()
        run(agent, make_state("add a comment"))
        assert client.call_count == 3

    def test_act_calls_receive_tools(self):
        agent, _, _, client = self._make_agent()
        run(agent, make_state("add a comment"))
        # call 0 is PLAN — no tools
        assert client.tools_for(0) is None
        # calls 1 and 2 are ACT — tools must be present
        assert client.tools_for(1) is not None
        assert client.tools_for(2) is not None

    def test_plan_call_contains_task_in_message(self):
        agent, _, _, client = self._make_agent()
        run(agent, make_state("add a comment to main.py"))
        user_content = client.messages_for(0)[1]["content"]
        assert "add a comment to main.py" in user_content

    def test_current_step_points_past_end_after_done(self):
        agent, _, _, _ = self._make_agent()
        state = run(agent, make_state())
        assert state.current_step == len(state.steps)

    def test_total_tokens_accumulates(self):
        registry, _, _ = make_registry(
            read_canned={"f.py": "x"},
            run_canned={"cmd": ("ok", 0)},
        )
        client = FakeModelClient([
            ModelResponse(content='["Read f.py"]', tool_call=None, tokens_used=10),
            ModelResponse(content=None, tool_call=ToolCallRequest("read_file", {"path": "f.py"}), tokens_used=15),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = run(agent, make_state())
        assert state.total_tokens == 25


# ---------------------------------------------------------------------------
# State transition sequence
# ---------------------------------------------------------------------------


class TestStateTransitions:
    def test_transition_sequence_single_step(self):
        """Record every agent_state value the loop passes through."""
        registry, _, _ = make_registry(run_canned={"echo hi": ("hi", 0)})
        client = FakeModelClient([
            plan_response(["Run echo"]),
            act_response("run_command", command="echo hi"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = make_state()

        seen: list[AgentState] = []
        original_step = agent._step

        async def recording_step(s: TaskState) -> TaskState:
            seen.append(s.agent_state)
            return await original_step(s)

        agent._step = recording_step  # type: ignore[method-assign]
        run(agent, state)

        assert seen == [
            AgentState.INTAKE,
            AgentState.PLAN,
            AgentState.ACT,
            AgentState.OBSERVE,
            AgentState.VERIFY,
            AgentState.SUMMARIZE,
        ]

    def test_intake_trims_whitespace(self):
        registry, _, _ = make_registry(run_canned={"cmd": ("ok", 0)})
        client = FakeModelClient([
            plan_response(["Run cmd"]),
            act_response("run_command", command="cmd"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = make_state(task="  do something  ")
        run(agent, state)
        assert state.task == "do something"

    def test_updated_at_changes_each_step(self):
        registry, _, _ = make_registry(run_canned={"cmd": ("ok", 0)})
        client = FakeModelClient([
            plan_response(["Run cmd"]),
            act_response("run_command", command="cmd"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = make_state()
        original_ts = state.updated_at
        run(agent, state)
        assert state.updated_at >= original_ts


# ---------------------------------------------------------------------------
# Retry — step fails once, then succeeds
# ---------------------------------------------------------------------------


class TestRetry:
    def test_failed_step_is_retried(self):
        registry, _, fake_run = make_registry(
            run_canned={
                "bad": ("error", 1),
                "good": ("ok", 0),
            }
        )
        client = FakeModelClient([
            plan_response(["Run something"]),
            act_response("run_command", command="bad"),   # attempt 1 → fail
            act_response("run_command", command="good"),  # attempt 2 → succeed
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = run(agent, make_state())

        assert state.agent_state == AgentState.DONE
        assert state.steps[0].status == StepStatus.SUCCEEDED
        assert state.steps[0].retries == 1

    def test_retry_transition_sequence(self):
        """VERIFY → REPLAN → ACT must appear when a step needs retrying."""
        registry, _, _ = make_registry(
            run_canned={"bad": ("err", 1), "good": ("ok", 0)}
        )
        client = FakeModelClient([
            plan_response(["Run something"]),
            act_response("run_command", command="bad"),
            act_response("run_command", command="good"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = make_state()

        seen: list[AgentState] = []
        original_step = agent._step

        async def recording_step(s: TaskState) -> TaskState:
            seen.append(s.agent_state)
            return await original_step(s)

        agent._step = recording_step  # type: ignore[method-assign]
        run(agent, state)

        assert AgentState.REPLAN in seen
        replan_idx = seen.index(AgentState.REPLAN)
        assert seen[replan_idx - 1] == AgentState.VERIFY
        assert seen[replan_idx + 1] == AgentState.ACT

    def test_both_attempts_recorded_in_tool_calls(self):
        registry, _, _ = make_registry(
            run_canned={"bad": ("err", 1), "good": ("ok", 0)}
        )
        client = FakeModelClient([
            plan_response(["Run something"]),
            act_response("run_command", command="bad"),
            act_response("run_command", command="good"),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = run(agent, make_state())
        # Both ACT attempts append to the same step's tool_calls
        assert len(state.steps[0].tool_calls) == 2
        assert state.steps[0].tool_calls[0].args["command"] == "bad"
        assert state.steps[0].tool_calls[1].args["command"] == "good"


# ---------------------------------------------------------------------------
# Exhausted retries — all attempts fail → FAILED
# ---------------------------------------------------------------------------


class TestExhaustedRetries:
    def _make_failing_agent(self, max_retries: int = 2):
        """max_retries=2 keeps the response list simple: PLAN + ACT×2.

        With the current replan policy (_REPLAN_AFTER=2), a model-assisted
        replan fires when step.retries >= 2.  At max_retries=2 that condition
        is never reached — VERIFY fires FAILED first — so no REPLAN model
        call needs to be programmed.  Tests that explicitly exercise the
        model-assisted replan path live in test_retry_replan.py.
        """
        registry, _, _ = make_registry(run_canned={"bad": ("boom", 1)})
        # PLAN + one ACT call per attempt (retries capped at max_retries)
        responses = [plan_response(["Run bad cmd"])] + [
            act_response("run_command", command="bad")
            for _ in range(max_retries)
        ]
        client = FakeModelClient(responses)
        budget = make_budget(max_steps=50)

        original_plan = Agent._plan

        async def patched_plan(self_agent, state: TaskState) -> TaskState:
            result = await original_plan(self_agent, state)
            for step in result.steps:
                step.max_retries = max_retries
            return result

        agent = Agent(client=client, registry=registry, budget=budget)
        agent._plan = patched_plan.__get__(agent)  # type: ignore[method-assign]
        return agent

    def test_reaches_failed_state(self):
        agent = self._make_failing_agent()
        state = run(agent, make_state())
        assert state.agent_state == AgentState.FAILED

    def test_failed_step_status(self):
        agent = self._make_failing_agent()
        state = run(agent, make_state())
        assert state.steps[0].status == StepStatus.FAILED

    def test_error_is_set_on_state(self):
        agent = self._make_failing_agent()
        state = run(agent, make_state())
        assert state.error is not None
        assert len(state.error) > 0

    def test_retry_count_matches_max(self):
        agent = self._make_failing_agent(max_retries=2)
        state = run(agent, make_state())
        assert state.steps[0].retries == 2

    def test_summary_is_not_set_on_failure(self):
        agent = self._make_failing_agent()
        state = run(agent, make_state())
        assert state.summary is None


# ---------------------------------------------------------------------------
# Budget — step cap mid-loop
# ---------------------------------------------------------------------------


class TestBudgetEnforcement:
    def test_step_cap_stops_loop(self):
        """A 3-step plan with max_steps=2 must fail on the third ACT."""
        registry, _, _ = make_registry(
            run_canned={"a": ("ok", 0), "b": ("ok", 0), "c": ("ok", 0)}
        )
        client = FakeModelClient([
            plan_response(["Run a", "Run b", "Run c"]),
            act_response("run_command", command="a"),
            act_response("run_command", command="b"),
            act_response("run_command", command="c"),
        ])
        budget = make_budget(max_steps=2)
        agent = Agent(client=client, registry=registry, budget=budget)
        state = run(agent, make_state())

        assert state.agent_state == AgentState.FAILED
        assert state.error is not None
        assert "steps" in state.error.lower()

    def test_cost_cap_stops_loop(self):
        registry, _, _ = make_registry(run_canned={"cmd": ("ok", 0)})
        client = FakeModelClient([
            ModelResponse(content='["Run cmd"]', tool_call=None, cost_usd=0.0),
            ModelResponse(content=None, tool_call=ToolCallRequest("run_command", {"command": "cmd"}), cost_usd=99.0),
        ])
        budget = make_budget(max_cost=1.0, max_steps=50)
        agent = Agent(client=client, registry=registry, budget=budget)
        state = run(agent, make_state())

        assert state.agent_state == AgentState.FAILED
        assert "cost" in state.error.lower()  # type: ignore[union-attr]

    def test_budget_error_stored_on_state(self):
        registry, _, _ = make_registry(run_canned={"x": ("ok", 0)})
        client = FakeModelClient([
            plan_response(["A", "B", "C"]),
            act_response("run_command", command="x"),
            act_response("run_command", command="x"),
            act_response("run_command", command="x"),
        ])
        budget = make_budget(max_steps=1)
        agent = Agent(client=client, registry=registry, budget=budget)
        state = run(agent, make_state())

        assert state.error is not None


# ---------------------------------------------------------------------------
# Malformed PLAN responses
# ---------------------------------------------------------------------------


class TestMalformedPlan:
    def test_empty_plan_reaches_failed(self):
        registry, _, _ = make_registry()
        client = FakeModelClient([
            ModelResponse(content="[]", tool_call=None),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = run(agent, make_state())
        assert state.agent_state == AgentState.FAILED
        assert state.error is not None

    def test_invalid_json_reaches_failed(self):
        registry, _, _ = make_registry()
        client = FakeModelClient([
            ModelResponse(content="not json at all", tool_call=None),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = run(agent, make_state())
        assert state.agent_state == AgentState.FAILED

    def test_empty_content_reaches_failed(self):
        registry, _, _ = make_registry()
        client = FakeModelClient([
            ModelResponse(content=None, tool_call=None),
        ])
        agent = Agent(client=client, registry=registry, budget=make_budget())
        state = run(agent, make_state())
        assert state.agent_state == AgentState.FAILED


# ---------------------------------------------------------------------------
# ACT with no tool call from model
# ---------------------------------------------------------------------------


class TestActNoToolCall:
    def test_no_tool_call_treated_as_step_failure(self):
        """If the model never returns a tool call the step exhausts its retries.

        Call sequence with default max_retries=3 and _REPLAN_AFTER=2:
          call 0  PLAN
          call 1  ACT#1  no tool_call → fail, retries=1
          call 2  ACT#2  no tool_call → fail, retries=2  (after blind retry)
          call 3  REPLAN model call   → returns revised description (still no tool)
          call 4  ACT#3  no tool_call → fail, retries=3 >= max_retries → FAILED
        """
        registry, _, _ = make_registry()
        responses = [
            plan_response(["Do the thing"]),
            ModelResponse(content="I'll do it manually", tool_call=None),  # ACT#1
            ModelResponse(content="Still no tool", tool_call=None),        # ACT#2
            ModelResponse(content="Try differently", tool_call=None),      # REPLAN
            ModelResponse(content="Giving up", tool_call=None),            # ACT#3
        ]
        client = FakeModelClient(responses)
        budget = make_budget(max_steps=50)
        agent = Agent(client=client, registry=registry, budget=budget)
        state = run(agent, make_state())

        assert state.agent_state == AgentState.FAILED
        assert state.steps[0].status == StepStatus.FAILED
