"""Smoke tests for Agent + TaskState basics.

Full loop behaviour is covered in test_agent_loop.py.
These tests just guard against obvious construction/import regressions.
"""

from pathlib import Path

from relay.orchestrator.states import AgentState
from relay.orchestrator.types import TaskState


def test_initial_agent_state():
    state = TaskState(task="foo", repo=Path("."), session_id="s1")
    assert state.agent_state == AgentState.INTAKE


def test_task_state_defaults():
    state = TaskState(task="foo", repo=Path("."), session_id="s1")
    assert state.steps == []
    assert state.current_step == 0
    assert state.total_cost_usd == 0.0
    assert state.summary is None
    assert state.error is None
