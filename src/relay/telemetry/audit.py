"""Audit log — every command run and every file touched, timestamped."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


_AUDIT_DIR = Path(".relay/audit")


def log_command(session_id: str, command: str, result_exit_code: int) -> None:
    _write(session_id, {"type": "command", "command": command, "exit_code": result_exit_code})


def log_file_write(session_id: str, path: str) -> None:
    _write(session_id, {"type": "file_write", "path": path})


def _write(session_id: str, entry: dict) -> None:
    _AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = _AUDIT_DIR / f"{session_id}.jsonl"
    entry["ts"] = datetime.now(tz=timezone.utc).isoformat()
    with log_path.open("a") as f:
        f.write(json.dumps(entry) + "\n")
