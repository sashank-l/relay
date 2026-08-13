"""CascadeClient — try the cheap model, escalate to frontier when output is unusable.

Escalation triggers
-------------------
1. The cheap model raises any exception (rate limit, network error, timeout).
2. The cheap model returns no ``tool_call`` when ``tools=`` was provided.
   ACT calls *require* a tool call; plain-text replies are unusable.
3. The cheap model returns empty / whitespace-only ``content`` when
   ``tools=`` was *not* provided.  PLAN / REPLAN calls need text; empty is
   unusable.

Cost accounting
---------------
When escalation occurs both calls may have incurred cost.  CascadeClient
merges the costs so BudgetGuard.record_cost() sees the full spend.

Cross-package import note
-------------------------
CascadeClient imports ModelResponse from relay.orchestrator.model_client.
This is an upward dependency (models → orchestrator) that will be resolved
when ModelResponse is moved to a shared types module.  There is no import
cycle: model_client does not import from relay.models.
"""

from __future__ import annotations

from typing import Any, Protocol

# ModelResponse lives in orchestrator for now; no circular dependency exists.
from relay.orchestrator.model_client import ModelResponse


class _Client(Protocol):
    """Structural type: anything with a compatible complete() method."""

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        call_type: str = "act",
    ) -> ModelResponse: ...


class CascadeClient:
    """Try the cheap model first; escalate to the frontier model when needed.

    Parameters
    ----------
    cheap:
        The lower-cost model client to try first (e.g. Haiku / local).
    frontier:
        The higher-capability model client used as fallback (e.g. Sonnet).
    """

    def __init__(self, cheap: _Client, frontier: _Client) -> None:
        self._cheap = cheap
        self._frontier = frontier

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        call_type: str = "act",
    ) -> ModelResponse:
        cheap_response: ModelResponse | None = None

        try:
            cheap_response = await self._cheap.complete(
                messages, tools=tools, call_type=call_type
            )
        except Exception:
            # Network / API failure from cheap model — escalate immediately.
            pass

        if cheap_response is not None and self._is_usable(cheap_response, tools=tools):
            return cheap_response

        # ---- escalate -------------------------------------------------------
        frontier_response = await self._frontier.complete(
            messages, tools=tools, call_type=call_type
        )

        # Merge costs: the caller pays for both calls when escalation occurs.
        if cheap_response is not None:
            return ModelResponse(
                content=frontier_response.content,
                tool_call=frontier_response.tool_call,
                cost_usd=cheap_response.cost_usd + frontier_response.cost_usd,
                tokens_used=cheap_response.tokens_used + frontier_response.tokens_used,
            )

        return frontier_response

    # ------------------------------------------------------------------
    # Internal quality check
    # ------------------------------------------------------------------

    @staticmethod
    def _is_usable(response: ModelResponse, *, tools: list | None) -> bool:
        """Return True when the response satisfies the call's structural requirements.

        * ACT calls (tools provided) require a tool_call in the response.
        * PLAN / REPLAN calls (no tools) require non-empty text content.
        """
        if tools:
            return response.tool_call is not None
        return bool((response.content or "").strip())
