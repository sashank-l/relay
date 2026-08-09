"""Verification tools: run_tests, run_lint, run_typecheck."""

from __future__ import annotations

from relay.tools.base import Tool, ToolResult
from relay.tools.shell import RunCommand

_shell = RunCommand()


class RunTests(Tool):
    name = "run_tests"
    description = "Run the project test suite."

    def run(self, command: str = "pytest --tb=short") -> ToolResult:
        return _shell.run(command)


class RunLint(Tool):
    name = "run_lint"
    description = "Run the project linter."

    def run(self, command: str = "ruff check .") -> ToolResult:
        return _shell.run(command)


class RunTypecheck(Tool):
    name = "run_typecheck"
    description = "Run the project type checker."

    def run(self, command: str = "mypy .") -> ToolResult:
        return _shell.run(command)
