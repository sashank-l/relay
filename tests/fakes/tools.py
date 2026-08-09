"""Fake tools for use in tests.

These return canned ``ToolResult`` values and record every call so tests can
assert on what the orchestrator asked for — without touching the filesystem,
a sandbox, or any model API.

Fake tool contract
------------------
* Constructor accepts a ``canned`` mapping so individual tests control responses.
* Every invocation is appended to ``.calls`` (the exact kwargs dict received).
* Unrecognised inputs return a configurable ``default`` rather than raising,
  so tests that don't care about a specific call still get a valid result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

from relay.tools.base import Tool, ToolResult


# ---------------------------------------------------------------------------
# FakeReadFile
# ---------------------------------------------------------------------------


@dataclass
class FakeReadFile(Tool):
    """Returns canned file contents keyed by path.

    Parameters
    ----------
    canned:
        Mapping of ``path → file content``.  A hit returns
        ``ToolResult(success=True, stdout=content, data=content)``.
        A miss returns ``ToolResult(success=False, exit_code=1)``.
    calls:
        Populated automatically — each entry is the ``path`` argument
        received, in order.
    """

    name: ClassVar[str] = "read_file"
    description: ClassVar[str] = "Read the full contents of a file. (fake)"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path of the file to read."},
        },
        "required": ["path"],
    }

    canned: dict[str, str] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)

    def run(self, *, path: str, **_: Any) -> ToolResult:
        self.calls.append(path)
        if path in self.canned:
            content = self.canned[path]
            return ToolResult(success=True, stdout=content, data=content)
        return ToolResult(
            success=False,
            stderr=f"fake read_file: no canned response for path {path!r}",
            exit_code=1,
        )


# ---------------------------------------------------------------------------
# FakeRunCommand
# ---------------------------------------------------------------------------


@dataclass
class FakeRunCommand(Tool):
    """Returns canned stdout / exit codes keyed by command string.

    Parameters
    ----------
    canned:
        Mapping of ``command → (stdout, exit_code)``.  A hit returns a
        ``ToolResult`` whose ``success`` mirrors ``exit_code == 0``.
    default:
        Returned for any command not present in ``canned``.
        Defaults to a successful empty result so tests that don't care about
        a specific command still get a plausible response.
    calls:
        Populated automatically — each entry is the ``command`` string
        received, in order.
    """

    name: ClassVar[str] = "run_command"
    description: ClassVar[str] = "Run a shell command inside the sandbox. (fake)"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to execute."},
            "workdir": {
                "type": "string",
                "description": "Working directory inside the sandbox.",
                "default": "/workspace",
            },
        },
        "required": ["command"],
    }

    canned: dict[str, tuple[str, int]] = field(default_factory=dict)
    default: ToolResult = field(
        default_factory=lambda: ToolResult(success=True, stdout="", exit_code=0)
    )
    calls: list[str] = field(default_factory=list)

    def run(self, *, command: str, **_: Any) -> ToolResult:
        self.calls.append(command)
        if command in self.canned:
            stdout, exit_code = self.canned[command]
            return ToolResult(
                success=(exit_code == 0),
                stdout=stdout,
                exit_code=exit_code,
            )
        return self.default
