"""Eval harness — run a suite of tasks and record pass/fail + cost/latency."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EvalTask:
    id: str
    description: str
    repo_url: str
    success_command: str    # e.g. "pytest tests/" — exit 0 = pass
    baseline_branch: str = "main"


@dataclass
class EvalResult:
    task_id: str
    success: bool
    steps: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    wall_secs: float = 0.0
    error: str = ""


class EvalHarness:
    def __init__(self, results_dir: Path = Path(".relay/eval-results")) -> None:
        self.results_dir = results_dir

    def run_suite(self, tasks: list[EvalTask]) -> list[EvalResult]:
        results = []
        for task in tasks:
            result = self._run_task(task)
            results.append(result)
            self._save(result)
        return results

    def _run_task(self, task: EvalTask) -> EvalResult:
        start = time.monotonic()
        # TODO: clone repo to temp dir, wire Agent, run, collect metrics
        elapsed = time.monotonic() - start
        return EvalResult(task_id=task.id, success=False, wall_secs=elapsed, error="Not implemented")

    def _save(self, result: EvalResult) -> None:
        self.results_dir.mkdir(parents=True, exist_ok=True)
        path = self.results_dir / f"{result.task_id}.json"
        path.write_text(json.dumps(result.__dict__, indent=2))
