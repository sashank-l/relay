"""Docker-based sandbox executor."""

from __future__ import annotations

import subprocess

from relay.config import settings
from relay.sandbox.executor import ExecResult, Executor


class DockerExecutor(Executor):
    def __init__(self) -> None:
        self._container_id: str | None = None
        self._repo_path: str | None = None

    def setup(self, repo_path: str) -> None:
        self._repo_path = repo_path
        result = subprocess.run(
            [
                "docker", "run", "-d",
                "--network", "none",           # default-deny networking
                "--read-only",
                "--tmpfs", "/tmp",
                "-v", f"{repo_path}:/workspace:ro",
                settings.sandbox_image,
                "sleep", "3600",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self._container_id = result.stdout.strip()

    def run(self, command: str, *, workdir: str = "/workspace", timeout_secs: int = 60) -> ExecResult:
        if not self._container_id:
            raise RuntimeError("Sandbox not set up — call setup() first.")
        result = subprocess.run(
            ["docker", "exec", "-w", workdir, self._container_id, "sh", "-c", command],
            capture_output=True,
            text=True,
            timeout=timeout_secs,
        )
        return ExecResult(
            exit_code=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )

    def teardown(self) -> None:
        if self._container_id:
            subprocess.run(["docker", "rm", "-f", self._container_id], check=False)
            self._container_id = None
