"""Persist and restore TaskState after every step (enable resume + undo)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from relay.orchestrator.states import AgentState
from relay.orchestrator.types import Step, StepStatus, TaskState, ToolCall

_CHECKPOINT_DIR = Path(".relay/checkpoints")


def save(state: TaskState) -> None:
    _CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    path = _CHECKPOINT_DIR / f"{state.session_id}.json"
    path.write_text(json.dumps(_to_dict(state), indent=2))


def load(session_id: str) -> TaskState:
    path = _CHECKPOINT_DIR / f"{session_id}.json"
    data = json.loads(path.read_text())
    return _from_dict(data)


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _to_dict(state: TaskState) -> dict:
    return {
        "task": state.task,
        "repo": str(state.repo),
        "session_id": state.session_id,
        "agent_state": state.agent_state.value,
        "steps": [_step_to_dict(s) for s in state.steps],
        "current_step": state.current_step,
        "total_cost_usd": state.total_cost_usd,
        "total_tokens": state.total_tokens,
        "summary": state.summary,
        "error": state.error,
        "created_at": state.created_at.isoformat(),
        "updated_at": state.updated_at.isoformat(),
    }


def _step_to_dict(step: Step) -> dict:
    return {
        "index": step.index,
        "description": step.description,
        "status": step.status.value,
        "tool_calls": [
            {"tool": tc.tool, "args": tc.args, "result_summary": tc.result_summary}
            for tc in step.tool_calls
        ],
        "observation": step.observation,
        "retries": step.retries,
        "max_retries": step.max_retries,
        "cost_usd": step.cost_usd,
        "tokens_used": step.tokens_used,
        "error": step.error,
    }


def _from_dict(data: dict) -> TaskState:
    state = TaskState(
        task=data["task"],
        repo=Path(data["repo"]),
        session_id=data["session_id"],
    )
    state.agent_state = AgentState(data["agent_state"])
    state.steps = [_step_from_dict(s) for s in data["steps"]]
    state.current_step = data["current_step"]
    state.total_cost_usd = data["total_cost_usd"]
    state.total_tokens = data["total_tokens"]
    state.summary = data.get("summary")
    state.error = data.get("error")
    state.created_at = datetime.fromisoformat(data["created_at"])
    state.updated_at = datetime.fromisoformat(data["updated_at"])
    return state


def _step_from_dict(data: dict) -> Step:
    step = Step(index=data["index"], description=data["description"])
    step.status = StepStatus(data["status"])
    step.tool_calls = [
        ToolCall(tool=tc["tool"], args=tc["args"], result_summary=tc["result_summary"])
        for tc in data["tool_calls"]
    ]
    step.observation = data.get("observation")
    step.retries = data["retries"]
    step.max_retries = data["max_retries"]
    step.cost_usd = data["cost_usd"]
    step.tokens_used = data["tokens_used"]
    step.error = data.get("error")
    return step
