"""run_command — execute a shell command via the sandbox executor."""

from __future__ import annotations

from relay.tools.base import Tool, ToolResult


class RunCommand(Tool):
    name = "run_command"
    description = "Run a shell command inside the sandbox."

    def run(self, command: str, *, workdir: str = "/workspace") -> ToolResult:
        # TODO: delegate to sandbox.executor.Executor
        return ToolResult(success=False, stderr="Sandbox not wired up yet")
