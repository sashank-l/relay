"""Main agent loop: INTAKE → PLAN → (ACT → OBSERVE → VERIFY) → SUMMARIZE."""

from __future__ import annotations

from relay.orchestrator.states import AgentState
from relay.orchestrator.types import TaskState


class Agent:
    """Drives the state machine for a single task."""

    def __init__(self, max_steps: int = 30, max_cost_usd: float = 2.0) -> None:
        self.max_steps = max_steps
        self.max_cost_usd = max_cost_usd

    async def run(self, state: TaskState) -> None:
        """Execute the full agent loop for *state*."""
        while state.agent_state not in (AgentState.DONE, AgentState.FAILED):
            state = await self._step(state)

    async def _step(self, state: TaskState) -> TaskState:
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
                return state

    # -- phase stubs ----------------------------------------------------------

    async def _intake(self, state: TaskState) -> TaskState:
        # TODO: parse task, gather minimal relevant context
        state.agent_state = AgentState.PLAN
        return state

    async def _plan(self, state: TaskState) -> TaskState:
        # TODO: call model router (frontier tier), produce list[Step]
        state.agent_state = AgentState.ACT
        return state

    async def _act(self, state: TaskState) -> TaskState:
        # TODO: execute state.steps[state.current_step] via tool layer
        state.agent_state = AgentState.OBSERVE
        return state

    async def _observe(self, state: TaskState) -> TaskState:
        # TODO: capture tool output into state.steps[state.current_step].observation
        state.agent_state = AgentState.VERIFY
        return state

    async def _verify(self, state: TaskState) -> TaskState:
        # TODO: run tests/lint/typecheck — deterministic signals
        state.agent_state = AgentState.SUMMARIZE
        return state

    async def _replan(self, state: TaskState) -> TaskState:
        # TODO: revise plan or escalate to stronger model
        state.agent_state = AgentState.ACT
        return state

    async def _summarize(self, state: TaskState) -> TaskState:
        # TODO: write state.summary, produce final diff
        state.agent_state = AgentState.DONE
        return state
