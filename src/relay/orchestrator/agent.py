"""Agent loop: INTAKE → PLAN → (ACT → OBSERVE → VERIFY) → SUMMARIZE.

Retry / replan policy
---------------------
Each Step carries ``max_retries`` (default 3).  VERIFY increments
``step.retries`` on every failure and branches:

  retries < max_retries  →  REPLAN
  retries >= max_retries →  FAILED (whole task)

REPLAN itself is tiered:

  retries < _REPLAN_AFTER  →  blind retry   — go straight back to ACT,
                                               same step description.
  retries >= _REPLAN_AFTER →  model replan  — call the model with the
                                               error context and update
                                               step.description before
                                               going to ACT.

With the defaults (max_retries=3, _REPLAN_AFTER=2):
  attempt 1 fails  →  blind retry
  attempt 2 fails  →  model replan  (revised description sent to ACT)
  attempt 3 fails  →  FAILED
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from relay.models.router import CallType
from relay.orchestrator.budget import BudgetExceeded, BudgetGuard
from relay.orchestrator.model_client import ModelClient, ToolCallRequest
from relay.orchestrator.states import AgentState
from relay.orchestrator.types import Step, StepStatus, TaskState, ToolCall
from relay.tools.registry import ToolRegistry


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_PLAN_SYSTEM = """\
You are a coding agent. Break the user's task into a short, ordered list of \
concrete steps. Each step should be achievable with exactly one tool call.

Respond with ONLY a JSON array of strings — no markdown fences, no explanation.
Example: ["Read the file to understand its content", "Write the updated file"]"""

_ACT_SYSTEM = """\
You are a coding agent executing a single step of a plan. \
Call exactly one tool to complete the step. Do not explain your choice."""

_REPLAN_SYSTEM = """\
You are a coding agent. A plan step has failed and needs a different approach.

Respond with ONLY the revised step description as a single plain sentence.
Do not include numbering, bullet points, markdown, or any explanation."""

# Number of failures before REPLAN makes a model call to revise the step.
# Below this threshold REPLAN is a silent blind retry.
_REPLAN_AFTER: int = 2


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class Agent:
    """Drives the INTAKE → PLAN → (ACT → OBSERVE → VERIFY) → SUMMARIZE loop.

    Parameters
    ----------
    client:
        Anything satisfying the ``ModelClient`` protocol.  Pass a
        ``LiteLLMClient`` in production or a ``FakeModelClient`` in tests.
    registry:
        ``ToolRegistry`` pre-loaded with every tool the agent may call.
    budget:
        ``BudgetGuard`` that enforces cost / step / time caps.  A
        ``BudgetExceeded`` raised anywhere in the loop is caught in
        ``run()`` and transitions the task to ``FAILED``.
    """

    def __init__(
        self,
        client: ModelClient,
        registry: ToolRegistry,
        budget: BudgetGuard,
    ) -> None:
        self._client = client
        self._registry = registry
        self._budget = budget

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def run(self, state: TaskState) -> TaskState:
        """Execute the full loop until DONE or FAILED, then return *state*."""
        try:
            while state.agent_state not in (AgentState.DONE, AgentState.FAILED):
                self._budget.check()       # catches time cap at loop top
                state = await self._step(state)
        except BudgetExceeded as exc:
            state.agent_state = AgentState.FAILED
            state.error = str(exc)
        return state

    # ------------------------------------------------------------------
    # Dispatcher
    # ------------------------------------------------------------------

    async def _step(self, state: TaskState) -> TaskState:
        _touch(state)
        match state.agent_state:
            case AgentState.INTAKE:
                return await self._intake(state)
            case AgentState.PLAN:
                return await self._plan(state)
            case AgentState.ACT:
                return await self._act(state)
            case AgentState.OBSERVE:
                return await self._observe(state)
            case AgentState.VERIFY:
                return await self._verify(state)
            case AgentState.REPLAN:
                return await self._replan(state)
            case AgentState.SUMMARIZE:
                return await self._summarize(state)
            case _:
                state.agent_state = AgentState.FAILED
                state.error = f"Unhandled state: {state.agent_state}"
                return state

    # ------------------------------------------------------------------
    # INTAKE
    # ------------------------------------------------------------------

    async def _intake(self, state: TaskState) -> TaskState:
        """Normalise the task string; no model call."""
        state.task = state.task.strip()
        state.agent_state = AgentState.PLAN
        return state

    # ------------------------------------------------------------------
    # PLAN — one model call → list[Step]
    # ------------------------------------------------------------------

    async def _plan(self, state: TaskState) -> TaskState:
        tool_lines = "\n".join(
            f"- {t.name}: {t.description}" for t in self._registry
        )
        messages = [
            {"role": "system", "content": _PLAN_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Task: {state.task}\n\n"
                    f"Available tools:\n{tool_lines}"
                ),
            },
        ]

        response = await self._client.complete(messages, call_type=CallType.PLAN)
        _accumulate(state, response.cost_usd, response.tokens_used)
        self._budget.record_cost(response.cost_usd)  # raises BudgetExceeded if over cap

        if not response.content:
            state.agent_state = AgentState.FAILED
            state.error = "PLAN: model returned empty response"
            return state

        try:
            state.steps = _parse_plan(response.content)
        except (ValueError, json.JSONDecodeError) as exc:
            state.agent_state = AgentState.FAILED
            state.error = f"PLAN: could not parse step list — {exc}"
            return state

        if not state.steps:
            state.agent_state = AgentState.FAILED
            state.error = "PLAN: model produced an empty plan"
            return state

        state.current_step = 0
        state.agent_state = AgentState.ACT
        return state

    # ------------------------------------------------------------------
    # ACT — one model call per step → tool call → execute
    # ------------------------------------------------------------------

    async def _act(self, state: TaskState) -> TaskState:
        self._budget.record_step()   # raises BudgetExceeded if over cap

        step = state.steps[state.current_step]
        step.status = StepStatus.RUNNING
        step.error = None            # clear any error from a previous attempt

        messages = [
            {"role": "system", "content": _ACT_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Step {step.index + 1} of {len(state.steps)}: "
                    f"{step.description}"
                ),
            },
        ]

        response = await self._client.complete(
            messages, tools=self._registry.schemas(), call_type=CallType.ACT
        )
        _accumulate(state, response.cost_usd, response.tokens_used)
        self._budget.record_cost(response.cost_usd)  # raises BudgetExceeded if over cap

        if response.tool_call is None:
            # Model didn't make a tool call — treat as a step failure.
            step.error = "ACT: model returned no tool call"
            state.agent_state = AgentState.OBSERVE
            return state

        tc: ToolCallRequest = response.tool_call
        result = self._registry.call(tc.tool, **tc.args)

        step.tool_calls.append(
            ToolCall(
                tool=tc.tool,
                args=tc.args,
                result_summary=result.stdout[:120] if result.stdout else result.stderr[:120],
            )
        )

        # Write observation; flag error so VERIFY can read it deterministically.
        if result.success:
            step.observation = result.stdout
        else:
            step.observation = result.stderr
            step.error = result.stderr or f"tool {tc.tool!r} returned exit_code={result.exit_code}"

        state.agent_state = AgentState.OBSERVE
        return state

    # ------------------------------------------------------------------
    # OBSERVE — pass-through (placeholder for async tool execution)
    # ------------------------------------------------------------------

    async def _observe(self, state: TaskState) -> TaskState:
        """Observation was already written by ACT.  Transition to VERIFY."""
        state.agent_state = AgentState.VERIFY
        return state

    # ------------------------------------------------------------------
    # VERIFY — fully deterministic, no model call
    # ------------------------------------------------------------------

    async def _verify(self, state: TaskState) -> TaskState:
        step = state.steps[state.current_step]

        if step.error is not None:
            # Step failed — decide whether to retry or give up.
            step.retries += 1
            if step.retries >= step.max_retries:
                step.status = StepStatus.FAILED
                state.error = (
                    f"Step {step.index + 1} failed after {step.retries} "
                    f"attempt(s): {step.error}"
                )
                state.agent_state = AgentState.FAILED
            else:
                state.agent_state = AgentState.REPLAN
            return state

        # Step succeeded.
        step.status = StepStatus.SUCCEEDED
        state.current_step += 1

        if state.current_step >= len(state.steps):
            state.agent_state = AgentState.SUMMARIZE
        else:
            state.agent_state = AgentState.ACT

        return state

    # ------------------------------------------------------------------
    # REPLAN — blind retry on first failure; model revision on second+
    # ------------------------------------------------------------------

    async def _replan(self, state: TaskState) -> TaskState:
        """Revise the current step if it has failed enough times, then retry.

        * retries < _REPLAN_AFTER: go straight back to ACT unchanged.
        * retries >= _REPLAN_AFTER: ask the model for a revised step
          description using the error context, update step.description,
          then go to ACT.
        """
        step = state.steps[state.current_step]

        if step.retries >= _REPLAN_AFTER:
            revised = await self._call_replan(step, state)
            if revised:
                step.description = revised

        state.agent_state = AgentState.ACT
        return state

    async def _call_replan(self, step: Step, state: TaskState) -> str | None:
        """Call the model with the step's error context; return revised description."""
        messages = [
            {"role": "system", "content": _REPLAN_SYSTEM},
            {"role": "user", "content": _replan_user_message(step)},
        ]
        response = await self._client.complete(messages, call_type=CallType.REPLAN)  # no tools= — plain text reply
        _accumulate(state, response.cost_usd, response.tokens_used)
        self._budget.record_cost(response.cost_usd)
        return (response.content or "").strip() or None

    # ------------------------------------------------------------------
    # SUMMARIZE — format results, no model call
    # ------------------------------------------------------------------

    async def _summarize(self, state: TaskState) -> TaskState:
        succeeded = [s for s in state.steps if s.status == StepStatus.SUCCEEDED]
        lines = [f"Completed {len(succeeded)} of {len(state.steps)} step(s)."]
        for step in succeeded:
            lines.append(f"  [{step.index + 1}] {step.description}")
        state.summary = "\n".join(lines)
        state.agent_state = AgentState.DONE
        return state


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _touch(state: TaskState) -> None:
    """Update the task's updated_at timestamp on every state transition."""
    state.updated_at = datetime.now(tz=timezone.utc)


def _accumulate(state: TaskState, cost: float, tokens: int) -> None:
    state.total_cost_usd += cost
    state.total_tokens += tokens


def _replan_user_message(step: Step) -> str:
    """Build the user message sent to the model during a model-assisted replan."""
    last_tc = step.tool_calls[-1] if step.tool_calls else None
    parts = [
        f"Step: {step.description}",
        f"Failed attempts: {step.retries}",
    ]
    if last_tc:
        parts.append(f"Last tool: {last_tc.tool}")
        if last_tc.args:
            parts.append(f"Arguments: {last_tc.args}")
    if step.error:
        parts.append(f"Error: {step.error}")
    if step.observation:
        # Cap observation so it doesn't flood the context window
        obs = step.observation[:500]
        parts.append(f"Output:\n{obs}")
    parts.append("\nRevise this step to avoid the same error.")
    return "\n".join(parts)


_FENCE_RE = re.compile(r"^```[a-z]*\n?(.*?)```$", re.DOTALL)


def _parse_plan(raw: str) -> list[Step]:
    """Parse a model response into a list of Steps.

    Accepts a bare JSON array or one wrapped in a markdown code fence.
    Each element may be a plain string or a dict with a ``"description"`` key.
    """
    text = raw.strip()
    m = _FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()

    parsed = json.loads(text)

    if not isinstance(parsed, list):
        raise ValueError(f"Expected a JSON array, got {type(parsed).__name__}")

    steps: list[Step] = []
    for i, item in enumerate(parsed):
        if isinstance(item, str):
            desc = item
        elif isinstance(item, dict):
            desc = item.get("description") or item.get("step") or str(item)
        else:
            raise ValueError(f"Unexpected item type at index {i}: {type(item)}")
        steps.append(Step(index=i, description=desc))

    return steps
