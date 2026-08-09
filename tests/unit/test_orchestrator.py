"""Unit tests for the orchestrator state machine."""

import pytest

from relay.orchestrator.agent import Agent
from relay.orchestrator.states import AgentState
from relay.orchestrator.types import TaskState


@pytest.mark.asyncio
async def test_agent_transitions_to_done(tmp_path):
    agent = Agent()
    state = TaskState(task="test task", repo=tmp_path, session_id="test-001")
    await agent.run(state)
    assert state.agent_state == AgentState.DONE


def test_initial_state():
    from pathlib import Path
    state = TaskState(task="foo", repo=Path("."), session_id="s1")
    assert state.agent_state == AgentState.INTAKE
