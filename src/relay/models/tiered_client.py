"""TieredModelClient — routes each agent call to the appropriate model tier.

Routing table
-------------
  PLAN    →  frontier directly
              Planning requires full reasoning; cheap models produce
              under-specified or malformed step lists.

  ACT     →  CascadeClient(cheap → frontier)
              Most tool selections are mechanical.  Try the cheap model;
              escalate if it returns no tool_call or raises an exception.

  REPLAN  →  cheap directly
              Revising a one-sentence step description is a simple task;
              the cheap tier handles it reliably and at a fraction of the cost.

  (unknown) → frontier (safe fallback)

The local / self-hosted tier (Phase 2) will be wired in here for trivial
ACT steps (formatting, rename, comment edits) once the self-hosted endpoint
is standing.  For now it is not used by the routing table.

Usage
-----
    from relay.orchestrator.model_client import LiteLLMClient
    from relay.models.tiered_client import TieredModelClient

    client = TieredModelClient(
        cheap=LiteLLMClient("claude-haiku-4-5"),
        frontier=LiteLLMClient("claude-sonnet-4-5"),
    )
    agent = Agent(client=client, registry=registry, budget=budget)
"""

from __future__ import annotations

from typing import Any, Protocol

from relay.models.cascade import CascadeClient
from relay.models.router import CallType
from relay.orchestrator.model_client import ModelResponse


class _Client(Protocol):
    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        call_type: str = "act",
    ) -> ModelResponse: ...


class TieredModelClient:
    """Route agent calls to cheap / cascade / frontier based on call_type.

    Parameters
    ----------
    cheap:
        Mid-tier API client (Haiku-class).  Used directly for REPLAN;
        tried first for ACT via the cascade.
    frontier:
        High-capability API client (Sonnet-class).  Used directly for PLAN;
        used as fallback for ACT when the cheap model's output is unusable.
    """

    def __init__(self, cheap: _Client, frontier: _Client) -> None:
        self._cheap = cheap
        self._frontier = frontier
        # ACT uses a cascade; constructed once and reused across calls.
        self._act_cascade: _Client = CascadeClient(cheap=cheap, frontier=frontier)

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        call_type: str = CallType.ACT,
    ) -> ModelResponse:
        if call_type == CallType.PLAN:
            return await self._frontier.complete(messages, tools=tools, call_type=call_type)
        if call_type == CallType.ACT:
            return await self._act_cascade.complete(messages, tools=tools, call_type=call_type)
        if call_type == CallType.REPLAN:
            return await self._cheap.complete(messages, tools=tools, call_type=call_type)
        # Unknown call type — use frontier as a safe fallback.
        return await self._frontier.complete(messages, tools=tools, call_type=call_type)
