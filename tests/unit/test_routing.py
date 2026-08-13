"""Tests for the model routing and cascade escalation layer.

Test scope
----------
CascadeClient   — cheap-first, escalate on exception or unusable output
TieredModelClient — routes PLAN/ACT/REPLAN to the right client / cascade
Agent call_type  — agent passes the correct call_type on each phase call

All tests are fully synchronous-callable via asyncio.run(); no plugin needed.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from relay.models.cascade import CascadeClient
from relay.models.router import CallType
from relay.models.tiered_client import TieredModelClient
from relay.orchestrator.budget import BudgetGuard
from relay.orchestrator.model_client import ModelResponse, ToolCallRequest
from relay.orchestrator.states import AgentState
from relay.orchestrator.types import TaskState
from relay.orchestrator.agent import Agent
from relay.tools.registry import ToolRegistry
from tests.fakes.model_client import FakeModelClient, FailingModelClient
from tests.fakes.tools import FakeReadFile, FakeRunCommand


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DUMMY_MESSAGES = [{"role": "user", "content": "hello"}]
_DUMMY_TOOLS = [{"name": "run_command", "description": "run", "input_schema": {}}]


def tool_response(tool: str = "run_command", cost: float = 0.0, **args) -> ModelResponse:
    return ModelResponse(content=None, tool_call=ToolCallRequest(tool=tool, args=args), cost_usd=cost)


def text_response(content: str = "some text", cost: float = 0.0) -> ModelResponse:
    return ModelResponse(content=content, tool_call=None, cost_usd=cost)


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# CallType enum
# ---------------------------------------------------------------------------


class TestCallType:
    def test_values_are_strings(self):
        assert CallType.PLAN == "plan"
        assert CallType.ACT == "act"
        assert CallType.REPLAN == "replan"

    def test_all_three_defined(self):
        assert {CallType.PLAN, CallType.ACT, CallType.REPLAN} == {
            CallType("plan"), CallType("act"), CallType("replan")
        }


# ---------------------------------------------------------------------------
# CascadeClient._is_usable (pure logic, no IO)
# ---------------------------------------------------------------------------


class TestIsUsable:
    def test_tool_call_present_with_tools_is_usable(self):
        resp = tool_response("read_file", path="x.py")
        assert CascadeClient._is_usable(resp, tools=_DUMMY_TOOLS)

    def test_no_tool_call_with_tools_is_not_usable(self):
        resp = text_response("I'll handle it")
        assert not CascadeClient._is_usable(resp, tools=_DUMMY_TOOLS)

    def test_none_tool_call_with_tools_is_not_usable(self):
        resp = ModelResponse(content=None, tool_call=None)
        assert not CascadeClient._is_usable(resp, tools=_DUMMY_TOOLS)

    def test_non_empty_content_without_tools_is_usable(self):
        resp = text_response("step one")
        assert CascadeClient._is_usable(resp, tools=None)

    def test_empty_content_without_tools_is_not_usable(self):
        resp = text_response("")
        assert not CascadeClient._is_usable(resp, tools=None)

    def test_none_content_without_tools_is_not_usable(self):
        resp = ModelResponse(content=None, tool_call=None)
        assert not CascadeClient._is_usable(resp, tools=None)

    def test_whitespace_only_content_without_tools_is_not_usable(self):
        resp = text_response("   \n  ")
        assert not CascadeClient._is_usable(resp, tools=None)


# ---------------------------------------------------------------------------
# CascadeClient — happy path (cheap model succeeds)
# ---------------------------------------------------------------------------


class TestCascadeHappyPath:
    def test_cheap_tool_call_returned_directly(self):
        cheap = FakeModelClient([tool_response("run_command", command="make")])
        frontier = FakeModelClient([])   # IndexError if called — must not be
        cascade = CascadeClient(cheap=cheap, frontier=frontier)

        result = run(cascade.complete(_DUMMY_MESSAGES, tools=_DUMMY_TOOLS))

        assert result.tool_call is not None
        assert result.tool_call.tool == "run_command"
        assert cheap.call_count == 1
        assert frontier.call_count == 0

    def test_cheap_text_content_returned_directly(self):
        cheap = FakeModelClient([text_response("Do step A")])
        frontier = FakeModelClient([])
        cascade = CascadeClient(cheap=cheap, frontier=frontier)

        result = run(cascade.complete(_DUMMY_MESSAGES, tools=None))

        assert result.content == "Do step A"
        assert cheap.call_count == 1
        assert frontier.call_count == 0

    def test_cheap_cost_preserved_on_success(self):
        cheap = FakeModelClient([text_response("ok", cost=0.05)])
        frontier = FakeModelClient([])
        cascade = CascadeClient(cheap=cheap, frontier=frontier)

        result = run(cascade.complete(_DUMMY_MESSAGES))
        assert result.cost_usd == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# CascadeClient — escalation on cheap exception
# ---------------------------------------------------------------------------


class TestCascadeOnException:
    def test_escalates_when_cheap_raises(self):
        cheap = FailingModelClient()
        frontier = FakeModelClient([tool_response("run_command", command="x")])
        cascade = CascadeClient(cheap=cheap, frontier=frontier)

        result = run(cascade.complete(_DUMMY_MESSAGES, tools=_DUMMY_TOOLS))

        assert result.tool_call is not None
        assert cheap.call_count == 1
        assert frontier.call_count == 1

    def test_frontier_called_with_same_messages_on_escalation(self):
        cheap = FailingModelClient()
        frontier = FakeModelClient([text_response("revised")])
        cascade = CascadeClient(cheap=cheap, frontier=frontier)

        run(cascade.complete(_DUMMY_MESSAGES, tools=None))

        assert frontier.messages_for(0) == _DUMMY_MESSAGES

    def test_frontier_called_with_same_tools_on_escalation(self):
        cheap = FailingModelClient()
        frontier = FakeModelClient([tool_response("run_command")])
        cascade = CascadeClient(cheap=cheap, frontier=frontier)

        run(cascade.complete(_DUMMY_MESSAGES, tools=_DUMMY_TOOLS))

        assert frontier.tools_for(0) == _DUMMY_TOOLS

    def test_no_extra_cheap_cost_when_exception_raised(self):
        cheap = FailingModelClient()
        frontier = FakeModelClient([text_response("ok", cost=0.10)])
        cascade = CascadeClient(cheap=cheap, frontier=frontier)

        result = run(cascade.complete(_DUMMY_MESSAGES))

        # Exception means cheap had no billable response; only frontier cost counted
        assert result.cost_usd == pytest.approx(0.10)

    def test_frontier_exception_propagates(self):
        cheap = FailingModelClient(RuntimeError("cheap failed"))
        frontier = FailingModelClient(RuntimeError("frontier also failed"))
        cascade = CascadeClient(cheap=cheap, frontier=frontier)

        with pytest.raises(RuntimeError, match="frontier also failed"):
            run(cascade.complete(_DUMMY_MESSAGES, tools=_DUMMY_TOOLS))


# ---------------------------------------------------------------------------
# CascadeClient — escalation on unusable output
# ---------------------------------------------------------------------------


class TestCascadeOnUnusableOutput:
    def test_escalates_when_cheap_returns_no_tool_call_for_act(self):
        cheap = FakeModelClient([text_response("I'll handle it manually")])
        frontier = FakeModelClient([tool_response("run_command", command="make")])
        cascade = CascadeClient(cheap=cheap, frontier=frontier)

        result = run(cascade.complete(_DUMMY_MESSAGES, tools=_DUMMY_TOOLS))

        assert result.tool_call is not None
        assert cheap.call_count == 1
        assert frontier.call_count == 1

    def test_escalates_when_cheap_returns_empty_content_for_plan(self):
        cheap = FakeModelClient([text_response("")])
        frontier = FakeModelClient([text_response('["Step A"]')])
        cascade = CascadeClient(cheap=cheap, frontier=frontier)

        result = run(cascade.complete(_DUMMY_MESSAGES, tools=None))

        assert result.content == '["Step A"]'
        assert frontier.call_count == 1

    def test_escalates_when_cheap_returns_none_content_for_plan(self):
        cheap = FakeModelClient([ModelResponse(content=None, tool_call=None)])
        frontier = FakeModelClient([text_response("step list")])
        cascade = CascadeClient(cheap=cheap, frontier=frontier)

        result = run(cascade.complete(_DUMMY_MESSAGES, tools=None))
        assert frontier.call_count == 1
        assert result.content == "step list"

    def test_escalates_when_cheap_returns_whitespace_for_plan(self):
        cheap = FakeModelClient([text_response("   \n  ")])
        frontier = FakeModelClient([text_response("good plan")])
        cascade = CascadeClient(cheap=cheap, frontier=frontier)

        result = run(cascade.complete(_DUMMY_MESSAGES, tools=None))
        assert frontier.call_count == 1

    def test_frontier_not_called_when_cheap_returns_good_tool_call(self):
        cheap = FakeModelClient([tool_response("read_file", path="main.py")])
        frontier = FakeModelClient([])
        cascade = CascadeClient(cheap=cheap, frontier=frontier)

        run(cascade.complete(_DUMMY_MESSAGES, tools=_DUMMY_TOOLS))
        assert frontier.call_count == 0

    def test_costs_merged_when_cheap_unusable_and_frontier_called(self):
        cheap = FakeModelClient([text_response("oops", cost=0.02)])
        frontier = FakeModelClient([tool_response("run_command", cost=0.15)])
        cascade = CascadeClient(cheap=cheap, frontier=frontier)

        result = run(cascade.complete(_DUMMY_MESSAGES, tools=_DUMMY_TOOLS))

        assert result.cost_usd == pytest.approx(0.02 + 0.15)

    def test_tokens_merged_when_both_called(self):
        cheap = FakeModelClient([
            ModelResponse(content=None, tool_call=None, tokens_used=50)
        ])
        frontier = FakeModelClient([
            ModelResponse(content=None, tool_call=ToolCallRequest("run_command", {}), tokens_used=80)
        ])
        cascade = CascadeClient(cheap=cheap, frontier=frontier)

        result = run(cascade.complete(_DUMMY_MESSAGES, tools=_DUMMY_TOOLS))
        assert result.tokens_used == 130

    def test_frontier_result_used_not_cheap_when_escalated(self):
        # Cheap returns empty content (structurally unusable for a no-tools call)
        # so the cascade must escalate and return the frontier's response.
        cheap = FakeModelClient([text_response("")])
        frontier = FakeModelClient([text_response("correct plan")])
        cascade = CascadeClient(cheap=cheap, frontier=frontier)

        result = run(cascade.complete(_DUMMY_MESSAGES, tools=None))
        assert result.content == "correct plan"


# ---------------------------------------------------------------------------
# TieredModelClient routing
# ---------------------------------------------------------------------------


class TestTieredClientRouting:
    def _make_tiered(self, cheap_resp: ModelResponse, frontier_resp: ModelResponse):
        cheap = FakeModelClient([cheap_resp])
        frontier = FakeModelClient([frontier_resp])
        tiered = TieredModelClient(cheap=cheap, frontier=frontier)
        return tiered, cheap, frontier

    def test_plan_goes_to_frontier(self):
        tiered, cheap, frontier = self._make_tiered(
            cheap_resp=text_response("cheap plan"),
            frontier_resp=text_response('["step A"]'),
        )
        result = run(tiered.complete(_DUMMY_MESSAGES, call_type=CallType.PLAN))

        assert result.content == '["step A"]'
        assert cheap.call_count == 0
        assert frontier.call_count == 1

    def test_plan_does_not_call_cheap(self):
        _, cheap, _ = self._make_tiered(
            cheap_resp=text_response("x"),
            frontier_resp=text_response("plan"),
        )
        run(TieredModelClient(cheap=cheap, frontier=FakeModelClient([text_response("p")])).complete(
            _DUMMY_MESSAGES, call_type=CallType.PLAN
        ))
        assert cheap.call_count == 0

    def test_replan_goes_to_cheap(self):
        tiered, cheap, frontier = self._make_tiered(
            cheap_resp=text_response("revised description"),
            frontier_resp=text_response("should not be used"),
        )
        result = run(tiered.complete(_DUMMY_MESSAGES, call_type=CallType.REPLAN))

        assert result.content == "revised description"
        assert cheap.call_count == 1
        assert frontier.call_count == 0

    def test_replan_does_not_call_frontier(self):
        cheap = FakeModelClient([text_response("revised")])
        frontier = FakeModelClient([])   # IndexError if called
        tiered = TieredModelClient(cheap=cheap, frontier=frontier)

        run(tiered.complete(_DUMMY_MESSAGES, call_type=CallType.REPLAN))
        assert frontier.call_count == 0

    def test_act_tries_cheap_first(self):
        cheap = FakeModelClient([tool_response("run_command", command="make")])
        frontier = FakeModelClient([])
        tiered = TieredModelClient(cheap=cheap, frontier=frontier)

        result = run(tiered.complete(_DUMMY_MESSAGES, tools=_DUMMY_TOOLS, call_type=CallType.ACT))

        assert result.tool_call is not None
        assert cheap.call_count == 1
        assert frontier.call_count == 0

    def test_act_escalates_when_cheap_raises(self):
        cheap = FailingModelClient()
        frontier = FakeModelClient([tool_response("run_command", command="make")])
        tiered = TieredModelClient(cheap=cheap, frontier=frontier)

        result = run(tiered.complete(_DUMMY_MESSAGES, tools=_DUMMY_TOOLS, call_type=CallType.ACT))

        assert result.tool_call is not None
        assert cheap.call_count == 1
        assert frontier.call_count == 1

    def test_act_escalates_when_cheap_returns_no_tool_call(self):
        cheap = FakeModelClient([text_response("no tool, sorry")])
        frontier = FakeModelClient([tool_response("run_command")])
        tiered = TieredModelClient(cheap=cheap, frontier=frontier)

        result = run(tiered.complete(_DUMMY_MESSAGES, tools=_DUMMY_TOOLS, call_type=CallType.ACT))

        assert result.tool_call is not None
        assert cheap.call_count == 1
        assert frontier.call_count == 1

    def test_unknown_call_type_falls_back_to_frontier(self):
        cheap = FakeModelClient([text_response("cheap")])
        frontier = FakeModelClient([text_response("frontier fallback")])
        tiered = TieredModelClient(cheap=cheap, frontier=frontier)

        result = run(tiered.complete(_DUMMY_MESSAGES, call_type="unknown_phase"))

        assert result.content == "frontier fallback"
        assert cheap.call_count == 0
        assert frontier.call_count == 1

    def test_default_call_type_is_act(self):
        """Omitting call_type= should behave like CallType.ACT (cascade)."""
        cheap = FakeModelClient([tool_response("read_file", path="x.py")])
        frontier = FakeModelClient([])
        tiered = TieredModelClient(cheap=cheap, frontier=frontier)

        result = run(tiered.complete(_DUMMY_MESSAGES, tools=_DUMMY_TOOLS))  # no call_type

        assert result.tool_call is not None
        assert cheap.call_count == 1
        assert frontier.call_count == 0


# ---------------------------------------------------------------------------
# Agent passes the correct call_type per phase
# ---------------------------------------------------------------------------


def _make_registry(fail_command: str | None = None):
    """Build a registry; if fail_command is given, that command returns exit_code=1."""
    run_canned: dict = {"ok": ("done", 0)}
    if fail_command:
        run_canned[fail_command] = ("error", 1)
    reg = ToolRegistry()
    reg.register(FakeReadFile(canned={"main.py": "code"}))
    reg.register(FakeRunCommand(canned=run_canned))
    return reg


def _make_budget():
    tick = [0.0]
    return BudgetGuard(
        max_cost_usd=10.0,
        max_steps=20,
        max_seconds=60.0,
        _clock=lambda: tick[0],
    )


class TestAgentCallTypes:
    """Run a full loop and assert that each phase sent the right call_type."""

    def _run_happy_path(self):
        registry = _make_registry()
        client = FakeModelClient([
            ModelResponse(content='["Read main.py"]', tool_call=None),
            ModelResponse(content=None, tool_call=ToolCallRequest("read_file", {"path": "main.py"})),
        ])
        agent = Agent(client=client, registry=registry, budget=_make_budget())
        state = TaskState(task="do it", repo=Path("."), session_id="ct-test")
        asyncio.run(agent.run(state))
        return client

    def test_plan_call_has_plan_type(self):
        client = self._run_happy_path()
        assert client.call_type_for(0) == CallType.PLAN

    def test_act_call_has_act_type(self):
        client = self._run_happy_path()
        assert client.call_type_for(1) == CallType.ACT

    def test_replan_call_has_replan_type(self):
        """Trigger a replan and confirm its call_type."""
        client = FakeModelClient([
            ModelResponse(content='["Run something"]', tool_call=None),
            ModelResponse(content=None, tool_call=ToolCallRequest("run_command", {"command": "bad"})),
            ModelResponse(content=None, tool_call=ToolCallRequest("run_command", {"command": "bad"})),
            ModelResponse(content="Try ok instead", tool_call=None),   # REPLAN model call
            ModelResponse(content=None, tool_call=ToolCallRequest("run_command", {"command": "ok"})),
        ])
        agent = Agent(
            client=client,
            registry=_make_registry(fail_command="bad"),
            budget=_make_budget(),
        )
        state = TaskState(task="do it", repo=Path("."), session_id="ct-replan")
        asyncio.run(agent.run(state))

        # call 3 is the model-assisted replan
        assert client.call_type_for(3) == CallType.REPLAN

    def test_act_calls_receive_tools(self):
        client = self._run_happy_path()
        assert client.tools_for(0) is None   # PLAN — no tools
        assert client.tools_for(1) is not None  # ACT — tools present

    def test_plan_call_has_no_tools(self):
        client = self._run_happy_path()
        assert client.tools_for(0) is None

    def test_replan_call_has_no_tools(self):
        client = FakeModelClient([
            ModelResponse(content='["Run something"]', tool_call=None),
            ModelResponse(content=None, tool_call=ToolCallRequest("run_command", {"command": "bad"})),
            ModelResponse(content=None, tool_call=ToolCallRequest("run_command", {"command": "bad"})),
            ModelResponse(content="Try ok instead", tool_call=None),
            ModelResponse(content=None, tool_call=ToolCallRequest("run_command", {"command": "ok"})),
        ])
        agent = Agent(
            client=client,
            registry=_make_registry(fail_command="bad"),
            budget=_make_budget(),
        )
        state = TaskState(task="do it", repo=Path("."), session_id="ct-replan2")
        asyncio.run(agent.run(state))
        assert client.tools_for(3) is None   # REPLAN call has no tools


# ---------------------------------------------------------------------------
# FakeModelClient call_type recording
# ---------------------------------------------------------------------------


class TestFakeModelClientCallType:
    def test_call_type_recorded(self):
        client = FakeModelClient([text_response("x"), tool_response("run_command")])
        asyncio.run(client.complete(_DUMMY_MESSAGES, call_type=CallType.PLAN))
        asyncio.run(client.complete(_DUMMY_MESSAGES, tools=_DUMMY_TOOLS, call_type=CallType.ACT))

        assert client.call_type_for(0) == "plan"
        assert client.call_type_for(1) == "act"

    def test_default_call_type_is_act(self):
        client = FakeModelClient([text_response("x")])
        asyncio.run(client.complete(_DUMMY_MESSAGES))  # no call_type
        assert client.call_type_for(0) == "act"

    def test_call_type_for_raises_on_bad_index(self):
        client = FakeModelClient([text_response("x")])
        asyncio.run(client.complete(_DUMMY_MESSAGES))
        with pytest.raises((IndexError, KeyError)):
            client.call_type_for(99)
