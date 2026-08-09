"""Abstract sandbox executor interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str

    @property
    def success(self) -> bool:
        return self.exit_code == 0


class Executor(ABC):
    """Run commands in an isolated environment."""

    @abstractmethod
    def run(
        self,
        command: str,
        *,
        workdir: str = "/workspace",
        timeout_secs: int = 60,
    ) -> ExecResult:
        """Execute *command* and return a structured result."""

    @abstractmethod
    def setup(self, repo_path: str) -> None:
        """Prepare the sandbox (mount repo, warm container, etc.)."""

    @abstractmethod
    def teardown(self) -> None:
        """Release resources."""
