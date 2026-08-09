"""Cost accounting per session, per task, broken down by model tier."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelUsage:
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class SessionCost:
    session_id: str
    usages: list[ModelUsage] = field(default_factory=list)

    @property
    def total_cost_usd(self) -> float:
        return sum(u.cost_usd for u in self.usages)

    @property
    def total_tokens(self) -> int:
        return sum(u.prompt_tokens + u.completion_tokens for u in self.usages)

    def record(self, usage: ModelUsage) -> None:
        self.usages.append(usage)
