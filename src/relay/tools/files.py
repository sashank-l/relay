"""File I/O tools: read_file, write_file, edit_file (diff/patch-based)."""

from __future__ import annotations

import difflib
from pathlib import Path

from relay.tools.base import Tool, ToolResult


class ReadFile(Tool):
    name = "read_file"
    description = "Read the full contents of a file."

    def run(self, path: str) -> ToolResult:
        p = Path(path)
        if not p.exists():
            return ToolResult(success=False, stderr=f"File not found: {path}")
        return ToolResult(success=True, data=p.read_text())


class WriteFile(Tool):
    name = "write_file"
    description = "Write (overwrite) a file with new contents."

    def run(self, path: str, content: str) -> ToolResult:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return ToolResult(success=True)


class EditFile(Tool):
    """Patch-based edit: apply a unified diff to a file."""

    name = "edit_file"
    description = "Apply a unified diff patch to an existing file."

    def run(self, path: str, patch: str) -> ToolResult:
        # TODO: apply patch via `patch` CLI or Python difflib
        return ToolResult(success=False, stderr="Not implemented yet")

    @staticmethod
    def make_diff(original: str, modified: str, filename: str = "") -> str:
        return "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                modified.splitlines(keepends=True),
                fromfile=f"a/{filename}",
                tofile=f"b/{filename}",
            )
        )
