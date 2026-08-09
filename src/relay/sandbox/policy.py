"""Safety policy: approve/deny commands before they reach the sandbox."""

from __future__ import annotations

import re

# Commands that always require explicit human confirmation
_DESTRUCTIVE_PATTERNS: list[re.Pattern] = [
    re.compile(r"\brm\s+-rf\b"),
    re.compile(r"\bgit\s+push\s+.*--force\b"),
    re.compile(r"\bDROP\s+TABLE\b", re.IGNORECASE),
]


def is_destructive(command: str) -> bool:
    return any(p.search(command) for p in _DESTRUCTIVE_PATTERNS)


def check(command: str, *, auto_apply: bool = False) -> bool:
    """
    Return True if the command is safe to run without prompting.
    Raises PermissionError for destructive commands in auto-apply mode.
    """
    if is_destructive(command):
        if auto_apply:
            raise PermissionError(f"Destructive command blocked in auto-apply mode: {command}")
        return False  # caller must prompt the user
    return True
