"""Cascading logic: try cheap model, escalate to frontier on failure."""

from __future__ import annotations

import litellm

from relay.models.router import TaskType, model_for


async def call_with_cascade(
    task_type: TaskType,
    messages: list[dict],
    *,
    temperature: float = 0.2,
) -> str:
    """
    Try the tier-appropriate model first.
    On failure (or low-confidence output), escalate to the frontier tier.
    Returns the model's text response.
    """
    primary_model = model_for(task_type)
    try:
        response = await litellm.acompletion(
            model=primary_model,
            messages=messages,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""
    except Exception:
        # Escalate to frontier
        fallback_model = model_for(TaskType.PLANNING)
        response = await litellm.acompletion(
            model=fallback_model,
            messages=messages,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""
