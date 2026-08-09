"""Model router — selects the appropriate tier for each task type."""

from __future__ import annotations

from enum import Enum


class TaskType(str, Enum):
    # Mechanical / trivial — route to local self-hosted model
    TRIVIAL_EDIT = "trivial_edit"
    LINT_FIX = "lint_fix"
    FORMATTING = "formatting"
    # Cheap API tier
    SUMMARIZATION = "summarization"
    COMMIT_MESSAGE = "commit_message"
    RETRIEVAL_RERANK = "retrieval_rerank"
    # Frontier API tier
    PLANNING = "planning"
    COMPLEX_REFACTOR = "complex_refactor"
    AMBIGUOUS_REQUIREMENTS = "ambiguous_requirements"
    # Verification — prefer deterministic tools; mid-tier fallback
    VERIFICATION = "verification"


# Model strings passed straight through to LiteLLM
_TIER_MAP: dict[TaskType, str] = {
    TaskType.TRIVIAL_EDIT: "ollama/qwen2.5-coder:14b",
    TaskType.LINT_FIX: "ollama/qwen2.5-coder:14b",
    TaskType.FORMATTING: "ollama/qwen2.5-coder:14b",
    TaskType.SUMMARIZATION: "claude-haiku-4-5",
    TaskType.COMMIT_MESSAGE: "claude-haiku-4-5",
    TaskType.RETRIEVAL_RERANK: "claude-haiku-4-5",
    TaskType.PLANNING: "claude-sonnet-4-5",
    TaskType.COMPLEX_REFACTOR: "claude-sonnet-4-5",
    TaskType.AMBIGUOUS_REQUIREMENTS: "claude-sonnet-4-5",
    TaskType.VERIFICATION: "claude-haiku-4-5",
}


def model_for(task_type: TaskType) -> str:
    """Return the LiteLLM model string for *task_type*."""
    return _TIER_MAP[task_type]
