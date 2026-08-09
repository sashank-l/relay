"""Unit tests for the model router."""

from relay.models.router import TaskType, model_for


def test_planning_routes_to_frontier():
    model = model_for(TaskType.PLANNING)
    assert "sonnet" in model or "opus" in model


def test_trivial_edit_routes_to_local():
    model = model_for(TaskType.TRIVIAL_EDIT)
    assert "ollama" in model or "local" in model
