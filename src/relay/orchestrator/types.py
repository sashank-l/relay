"""Core data shapes for the orchestrator.

Everything that touches the agent loop — agent, checkpoint, planner, verifier,
telemetry — imports from here. No logic lives in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from relay.orchestrator.states import AgentState


# ---------------------------------------------------------------------------
# Step lifecycle
# ---------------------------------------------------------------------------


class StepStatus(str, Enum):
    """Lifecycle of a single plan step."""

    PENDING = "pending"      # in the plan, not yet started
    RUNNING = "running"      # ACT phase is executing it
    SUCCEEDED = "succeeded"  # VERIFY confirmed it worked
    FAILED = "failed"        # exhausted retries, gave up
    SKIPPED = "skipped"      # user rejected or conditionally bypassed


# ---------------------------------------------------------------------------
# Tool-call record
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    """Record of one tool invocation made during the ACT phase."""

    tool: str                       # tool name, e.g. "write_file"
    args: dict[str, Any]            # keyword arguments passed to the tool
    result_summary: str = ""        # one-line summary; full output lives in Step.observation


# ---------------------------------------------------------------------------
# Step — the atomic unit of a plan
# ---------------------------------------------------------------------------


@dataclass
class Step:
    """One numbered item in the agent's plan."""

    index: int                              # 0-based position in the plan
    description: str                        # human-readable description of what to do
    status: StepStatus = StepStatus.PENDING

    # Filled in during ACT
    tool_calls: list[ToolCall] = field(default_factory=list)

    # Filled in during OBSERVE — raw combined output (stdout, stderr, diffs)
    observation: str | None = None

    # Retry tracking (per-step, not per-task)
    retries: int = 0
    max_retries: int = 3

    # Cost incurred by model calls made for this step
    cost_usd: float = 0.0
    tokens_used: int = 0

    # Set when status transitions to FAILED
    error: str | None = None


# ---------------------------------------------------------------------------
# TaskState — full mutable state for one agent session
# ---------------------------------------------------------------------------


@dataclass
class TaskState:
    """Everything the orchestrator reads and writes across phases."""

    # Immutable identity
    task: str           # original user request
    repo: Path          # target repository root
    session_id: str     # unique identifier for this run

    # State machine position
    agent_state: AgentState = AgentState.INTAKE

    # The plan — populated during PLAN, mutated through ACT/OBSERVE/VERIFY
    steps: list[Step] = field(default_factory=list)
    current_step: int = 0       # index into steps[]

    # Accumulated cost for the whole session
    total_cost_usd: float = 0.0
    total_tokens: int = 0

    # Written by SUMMARIZE on success
    summary: str | None = None

    # Written on transition to FAILED
    error: str | None = None

    # Timestamps — set once at construction, updated on every state transition
    created_at: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))
