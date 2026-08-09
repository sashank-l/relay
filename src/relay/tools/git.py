"""Git tools: git_diff, git_status, git_commit."""

from __future__ import annotations

from relay.tools.base import Tool, ToolResult
from relay.tools.shell import RunCommand

_shell = RunCommand()


class GitDiff(Tool):
    name = "git_diff"
    description = "Show the current git diff."

    def run(self, staged: bool = False) -> ToolResult:
        flag = "--staged" if staged else ""
        return _shell.run(f"git diff {flag}".strip())


class GitStatus(Tool):
    name = "git_status"
    description = "Show git status."

    def run(self) -> ToolResult:
        return _shell.run("git status --short")


class GitCommit(Tool):
    name = "git_commit"
    description = "Commit staged changes with a message."

    def run(self, message: str) -> ToolResult:
        return _shell.run(f'git commit -m "{message}"')
