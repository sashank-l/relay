"""search_code — ripgrep exact match + semantic hybrid."""

from __future__ import annotations

from pathlib import Path

from relay.tools.base import Tool, ToolResult


class SearchCode(Tool):
    name = "search_code"
    description = "Search the codebase for a pattern (ripgrep + semantic)."

    def __init__(self, repo: Path) -> None:
        self.repo = repo

    def run(self, query: str, *, semantic: bool = True) -> ToolResult:
        # TODO: delegate to HybridRetriever
        return ToolResult(success=False, stderr="Not implemented yet")
