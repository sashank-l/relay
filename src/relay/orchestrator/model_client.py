"""Model client — the narrow seam between the agent loop and any LLM backend.

The agent imports *only* this module to make model calls; it never calls
litellm directly.  This keeps the fake/real swap to a single constructor
argument on ``Agent``.

Two modes
---------
PLAN call
    The agent asks for a JSON list of step descriptions.  No tools are
    passed to the API; the response is a text content block.

ACT call
    The agent passes ``tools=registry.schemas()`` and expects the model to
    respond with a single tool call (name + arguments).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Shared data shapes
# ---------------------------------------------------------------------------


@dataclass
class ToolCallRequest:
    """A tool invocation the model is requesting in the ACT phase."""

    tool: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelResponse:
    """Normalised response returned by every ``ModelClient.complete`` call.

    Exactly one of ``content`` or ``tool_call`` is set per call:

    * PLAN call  → ``content`` is set (JSON array of step descriptions)
    * ACT call   → ``tool_call`` is set (the tool the model wants to run)
    """

    content: str | None                # text response (PLAN, SUMMARIZE)
    tool_call: ToolCallRequest | None  # tool-calling response (ACT)
    cost_usd: float = 0.0
    tokens_used: int = 0


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class ModelClient(Protocol):
    """Anything that can issue a model completion.

    ``Agent`` depends on this Protocol, not on ``LiteLLMClient``, so tests
    can pass a ``FakeModelClient`` without touching network or API keys.

    The optional ``call_type`` parameter lets routing clients (``CascadeClient``,
    ``TieredModelClient``) select the appropriate model tier.  Simple clients
    such as ``LiteLLMClient`` accept and ignore it.
    """

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        call_type: str = "act",
    ) -> ModelResponse:
        """Send *messages* to the model and return a normalised response."""
        ...


# ---------------------------------------------------------------------------
# Production implementation
# ---------------------------------------------------------------------------


class LiteLLMClient:
    """Calls a single model via LiteLLM, ignoring call_type.

    Routing is handled by ``TieredModelClient``; this class is the leaf that
    makes the actual API call.  The model string is whatever LiteLLM accepts
    (e.g. ``"claude-haiku-4-5"`` or ``"ollama/qwen2.5-coder:14b"``).
    """

    def __init__(self, model: str) -> None:
        self._model = model

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        call_type: str = "act",  # accepted but ignored — routing lives upstream
    ) -> ModelResponse:
        import litellm  # deferred — tests that inject a fake never import this

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["input_schema"],
                    },
                }
                for t in tools
            ]
            kwargs["tool_choice"] = "auto"

        response = await litellm.acompletion(**kwargs)
        message = response.choices[0].message

        tool_call: ToolCallRequest | None = None
        if getattr(message, "tool_calls", None):
            tc = message.tool_calls[0]
            tool_call = ToolCallRequest(
                tool=tc.function.name,
                args=json.loads(tc.function.arguments),
            )

        cost = 0.0
        try:
            cost = litellm.completion_cost(response) or 0.0
        except Exception:
            pass

        tokens = 0
        if getattr(response, "usage", None):
            tokens = (
                (response.usage.prompt_tokens or 0)
                + (response.usage.completion_tokens or 0)
            )

        return ModelResponse(
            content=message.content,
            tool_call=tool_call,
            cost_usd=cost,
            tokens_used=tokens,
        )
