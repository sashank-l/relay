"""SQLite-backed session store for TaskState persistence.

Schema design
-------------
The ``sessions`` table uses a hybrid layout:

  Scalar columns   — session_id, agent_state, total_cost_usd, …
                     These are the fields you will actually query on
                     (list failed sessions, sum cost by date, etc.)

  state_json TEXT  — full TaskState serialised to JSON.  This is the
                     source of truth for reconstruction.

The JSON blob is what makes this schema safe to add now despite the state
shape still evolving.  When new fields are added to TaskState or Step
(e.g. ``model_tier_used``, ``git_stash_ref``) they automatically appear
in state_json with no ALTER TABLE needed.  The scalar columns only
expand when a *queryable* field is added — and that can be done lazily
with a trivial migration at that point.

What is NOT stored here (and why)
-----------------------------------
Audit logs       — append-only; warrant their own table (Phase 3)
Repo embeddings  — too large for row storage; LanceDB handles these
Git stash refs   — Phase 3 addition; will land in state_json first
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Protocol

from relay.orchestrator.states import AgentState
from relay.orchestrator.types import Step, StepStatus, TaskState, ToolCall


# ---------------------------------------------------------------------------
# Protocol — anything that saves and restores TaskState
# ---------------------------------------------------------------------------


class CheckpointStore(Protocol):
    """Interface for session persistence backends."""

    def save(self, state: TaskState) -> None:
        """Persist *state*.  Called after every agent loop step."""
        ...

    def load(self, session_id: str) -> TaskState:
        """Return the saved state for *session_id*.

        Raises
        ------
        KeyError
            If no checkpoint exists for *session_id*.
        """
        ...

    def list_sessions(self) -> list[SessionSummary]:
        """Return lightweight summaries for all stored sessions,
        ordered most-recently-updated first."""
        ...

    def delete(self, session_id: str) -> None:
        """Remove the checkpoint for *session_id* (no-op if absent)."""
        ...


# ---------------------------------------------------------------------------
# Summary row — cheap to query, no JSON parsing needed
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SessionSummary:
    """Lightweight view of a session — queryable without loading state_json."""

    session_id: str
    task: str
    agent_state: str      # raw string so callers don't need to import AgentState
    current_step: int
    total_cost_usd: float
    created_at: datetime
    updated_at: datetime


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------

_DDL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id      TEXT    PRIMARY KEY,
    task            TEXT    NOT NULL,
    repo            TEXT    NOT NULL,
    agent_state     TEXT    NOT NULL,
    current_step    INTEGER NOT NULL DEFAULT 0,
    total_cost_usd  REAL    NOT NULL DEFAULT 0.0,
    total_tokens    INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT    NOT NULL,
    updated_at      TEXT    NOT NULL,
    -- Source of truth for full reconstruction.
    -- New TaskState / Step fields land here automatically.
    state_json      TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_agent_state ON sessions(agent_state);
CREATE INDEX IF NOT EXISTS idx_sessions_updated_at  ON sessions(updated_at);
"""

_UPSERT = """
INSERT INTO sessions (
    session_id, task, repo, agent_state,
    current_step, total_cost_usd, total_tokens,
    created_at, updated_at, state_json
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(session_id) DO UPDATE SET
    agent_state    = excluded.agent_state,
    current_step   = excluded.current_step,
    total_cost_usd = excluded.total_cost_usd,
    total_tokens   = excluded.total_tokens,
    updated_at     = excluded.updated_at,
    state_json     = excluded.state_json
"""

_SELECT_JSON = "SELECT state_json FROM sessions WHERE session_id = ?"

_SELECT_SUMMARIES = """
SELECT session_id, task, agent_state, current_step,
       total_cost_usd, created_at, updated_at
FROM   sessions
ORDER  BY updated_at DESC
"""

_DELETE = "DELETE FROM sessions WHERE session_id = ?"


# ---------------------------------------------------------------------------
# SQLiteCheckpointStore
# ---------------------------------------------------------------------------


class SQLiteCheckpointStore:
    """Persists TaskState to a local SQLite database after every agent step.

    Parameters
    ----------
    db_path:
        Path to the ``.db`` file.  Parent directories and the file itself
        are created on first use.

    WAL mode is enabled so readers never block writers.  Each public method
    opens a fresh connection, commits, and closes — safe for single-threaded
    async usage (the agent loop never calls this from multiple threads).
    """

    def __init__(self, db_path: Path = Path(".relay/sessions.db")) -> None:
        self._db_path = db_path
        self._ensure_schema()

    # ------------------------------------------------------------------
    # CheckpointStore protocol
    # ------------------------------------------------------------------

    def save(self, state: TaskState) -> None:
        blob = json.dumps(_state_to_dict(state), ensure_ascii=False)
        with self._tx() as conn:
            conn.execute(_UPSERT, (
                state.session_id,
                state.task,
                str(state.repo),
                state.agent_state.value,
                state.current_step,
                state.total_cost_usd,
                state.total_tokens,
                state.created_at.isoformat(),
                state.updated_at.isoformat(),
                blob,
            ))

    def load(self, session_id: str) -> TaskState:
        with self._tx() as conn:
            row = conn.execute(_SELECT_JSON, (session_id,)).fetchone()
        if row is None:
            raise KeyError(f"No checkpoint found for session {session_id!r}")
        return _state_from_dict(json.loads(row[0]))

    def list_sessions(self) -> list[SessionSummary]:
        with self._tx() as conn:
            rows = conn.execute(_SELECT_SUMMARIES).fetchall()
        return [
            SessionSummary(
                session_id=r[0],
                task=r[1],
                agent_state=r[2],
                current_step=r[3],
                total_cost_usd=r[4],
                created_at=datetime.fromisoformat(r[5]),
                updated_at=datetime.fromisoformat(r[6]),
            )
            for r in rows
        ]

    def delete(self, session_id: str) -> None:
        with self._tx() as conn:
            conn.execute(_DELETE, (session_id,))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_schema(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._tx() as conn:
            conn.executescript(_DDL)

    @contextmanager
    def _tx(self) -> Generator[sqlite3.Connection, None, None]:
        """Open a connection, yield it, commit on success, rollback on error, always close."""
        conn = sqlite3.connect(str(self._db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Serialisation — mirrors checkpoint.py but owned here
# ---------------------------------------------------------------------------


def _state_to_dict(state: TaskState) -> dict:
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


def _state_from_dict(data: dict) -> TaskState:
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
