"""Verification tools: run_tests, run_lint, run_typecheck.

These make direct subprocess calls — they do NOT delegate to RunCommand.

Rationale
---------
RunCommand is for arbitrary shell commands chosen by the model; those will
eventually go through the sandbox because they're untrusted.  Verification
tools run known, bounded executables (pytest, ruff, mypy) and are always
invoked with a fixed, predictable command.  They're trusted and intentionally
unsandboxed until the sandbox layer is wired up.

sys.executable is used throughout so these tools always invoke the same Python
interpreter that relay itself is running under, which guarantees they find the
correct pytest / ruff / mypy installation regardless of PATH.
"""

from __future__ import annotations

import shlex
import subprocess
import sys
from typing import Any, ClassVar

from relay.tools.base import Tool, ToolResult

# stdout is truncated to this many characters before being stored.
# Large test output is noisy and wastes context window.
_MAX_OUTPUT: int = 20_000


# ---------------------------------------------------------------------------
# Shared subprocess runner
# ---------------------------------------------------------------------------


def _run_subprocess(
    cmd: list[str],
    *,
    workdir: str,
    timeout: int,
    max_output: int = _MAX_OUTPUT,
) -> ToolResult:
    """Run *cmd* in *workdir*, return a structured ToolResult.

    Exit-code conventions used here
    --------------------------------
    124  process killed after timeout  (mirrors bash ``timeout`` utility)
    127  executable or workdir not found  (mirrors shell "command not found")
    """
    try:
        proc = subprocess.run(
            cmd,
            cwd=workdir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",   # never crash on non-UTF-8 tool output
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return ToolResult(
            success=False,
            stderr=f"Process timed out after {timeout}s: {' '.join(cmd)}",
            exit_code=124,
        )
    except FileNotFoundError as exc:
        # Raised when the executable doesn't exist OR when cwd doesn't exist
        # (Windows raises FileNotFoundError for a missing cwd).
        return ToolResult(
            success=False,
            stderr=f"Not found — bad executable or workdir: {exc}",
            exit_code=127,
        )
    except OSError as exc:
        return ToolResult(
            success=False,
            stderr=str(exc),
            exit_code=1,
        )

    stdout = proc.stdout or ""
    truncated = False
    if len(stdout) > max_output:
        stdout = stdout[:max_output]
        truncated = True

    return ToolResult(
        success=proc.returncode == 0,
        stdout=stdout,
        stderr=proc.stderr or "",
        exit_code=proc.returncode,
        truncated=truncated,
    )


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


class RunTests(Tool):
    """Run the project test suite with pytest.

    ``success`` is True only when pytest exits 0 (all collected tests pass).
    Any other exit code — failures, collection errors, no tests found (5) —
    is treated as a verification failure so the agent loop can react.
    """

    name: ClassVar[str] = "run_tests"
    description: ClassVar[str] = (
        "Run pytest in the target repository. "
        "Returns exit code 0 only when every collected test passes."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "workdir": {
                "type": "string",
                "description": "Absolute path to the repository root to run pytest from.",
            },
            "args": {
                "type": "string",
                "description": (
                    "Extra pytest arguments appended to the command, "
                    "e.g. '-x --tb=short tests/unit/'."
                ),
                "default": "--tb=short",
            },
            "timeout": {
                "type": "integer",
                "description": "Maximum seconds to wait before killing the process.",
                "default": 120,
            },
        },
        "required": ["workdir"],
    }

    def run(
        self,
        *,
        workdir: str,
        args: str = "--tb=short",
        timeout: int = 120,
        **_: Any,
    ) -> ToolResult:
        cmd = [sys.executable, "-m", "pytest"] + shlex.split(args)
        return _run_subprocess(cmd, workdir=workdir, timeout=timeout)


class RunLint(Tool):
    """Lint the project with ruff."""

    name: ClassVar[str] = "run_lint"
    description: ClassVar[str] = (
        "Lint the project with ruff. "
        "Returns exit code 0 when no lint errors are found."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "workdir": {
                "type": "string",
                "description": "Absolute path to the repository root.",
            },
            "args": {
                "type": "string",
                "description": "Paths or extra ruff arguments, e.g. 'src/'.",
                "default": ".",
            },
            "timeout": {
                "type": "integer",
                "description": "Maximum seconds to wait before killing the process.",
                "default": 60,
            },
        },
        "required": ["workdir"],
    }

    def run(
        self,
        *,
        workdir: str,
        args: str = ".",
        timeout: int = 60,
        **_: Any,
    ) -> ToolResult:
        cmd = [sys.executable, "-m", "ruff", "check"] + shlex.split(args)
        return _run_subprocess(cmd, workdir=workdir, timeout=timeout)


class RunTypecheck(Tool):
    """Type-check the project with mypy."""

    name: ClassVar[str] = "run_typecheck"
    description: ClassVar[str] = (
        "Type-check the project with mypy. "
        "Returns exit code 0 when no type errors are found."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "workdir": {
                "type": "string",
                "description": "Absolute path to the repository root.",
            },
            "args": {
                "type": "string",
                "description": "Paths or extra mypy arguments, e.g. 'src/'.",
                "default": ".",
            },
            "timeout": {
                "type": "integer",
                "description": "Maximum seconds to wait before killing the process.",
                "default": 120,
            },
        },
        "required": ["workdir"],
    }

    def run(
        self,
        *,
        workdir: str,
        args: str = ".",
        timeout: int = 120,
        **_: Any,
    ) -> ToolResult:
        cmd = [sys.executable, "-m", "mypy"] + shlex.split(args)
        return _run_subprocess(cmd, workdir=workdir, timeout=timeout)
