"""Fake model clients for tests.

FakeModelClient
    Replays a fixed list of ModelResponse objects in order.  Records every
    call so tests can assert on what was sent (messages, tools, call_type).

FailingModelClient
    Always raises a configurable exception.  Used to drive cascade escalation
    tests without touching the network.
"""

from __future__ import annotations

from typing import Any

from relay.orchestrator.model_client import ModelResponse


class FakeModelClient:
    """Replay a fixed list of ``ModelResponse`` objects, one per ``complete`` call.

    If the agent makes more calls than responses were programmed, ``IndexError``
    is raised with the call number and last messages — makes missing-response
    bugs loud rather than silent.
    """

    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = responses
        self._calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        call_type: str = "act",
    ) -> ModelResponse:
        call_n = len(self._calls)
        self._calls.append({"messages": messages, "tools": tools, "call_type": call_type})

        if call_n >= len(self._responses):
            raise IndexError(
                f"FakeModelClient: call #{call_n} was made but only "
                f"{len(self._responses)} response(s) were programmed.\n"
                f"call_type={call_type!r}, last messages: {messages}"
            )
        return self._responses[call_n]

    # ------------------------------------------------------------------
    # Introspection helpers for assertions
    # ------------------------------------------------------------------

    @property
    def call_count(self) -> int:
        """Total number of ``complete`` calls received so far."""
        return len(self._calls)

    def messages_for(self, call_n: int) -> list[dict[str, Any]]:
        """Return the messages list sent on call number *call_n*."""
        return self._calls[call_n]["messages"]

    def tools_for(self, call_n: int) -> list[dict[str, Any]] | None:
        """Return the tools list sent on call number *call_n*, or None."""
        return self._calls[call_n]["tools"]

    def call_type_for(self, call_n: int) -> str:
        """Return the call_type string sent on call number *call_n*."""
        return self._calls[call_n]["call_type"]


class FailingModelClient:
    """Always raises, used to test cascade escalation without hitting the network.

    Parameters
    ----------
    exc:
        The exception to raise on every ``complete`` call.
        Defaults to a generic ``RuntimeError``.
    """

    def __init__(self, exc: Exception | None = None) -> None:
        self._exc = exc or RuntimeError("Simulated model API failure")
        self.call_count = 0

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        call_type: str = "act",
    ) -> ModelResponse:
        self.call_count += 1
        raise self._exc
