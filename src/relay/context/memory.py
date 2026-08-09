"""Conversation state management and context compaction."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Turn:
    role: str   # "user" | "assistant" | "tool"
    content: str


@dataclass
class ConversationMemory:
    turns: list[Turn] = field(default_factory=list)
    _token_budget: int = 8_000

    def add(self, role: str, content: str) -> None:
        self.turns.append(Turn(role=role, content=content))

    def messages(self) -> list[dict]:
        """Return turns as the list-of-dicts format expected by LiteLLM."""
        return [{"role": t.role, "content": t.content} for t in self.turns]

    def compact(self) -> None:
        """Summarize old turns when approaching the token budget."""
        # TODO: summarize turns[:N] via cheap model, replace with summary turn
