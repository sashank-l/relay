"""relay run <task> — main entry point for executing a coding task."""

from pathlib import Path

import typer

app = typer.Typer()


@app.command()
def run(
    task: str = typer.Argument(..., help="Natural-language description of the task."),
    repo: Path = typer.Option(Path("."), "--repo", "-r", help="Path to the target repository."),
    auto_apply: bool = typer.Option(False, "--auto-apply", help="Apply diffs without prompting."),
    max_cost: float = typer.Option(2.0, "--max-cost", help="Hard cost limit in USD."),
) -> None:
    """Run the agent on a coding task."""
    typer.echo(f"Task: {task}")
    typer.echo(f"Repo: {repo}")
    # TODO: wire to Orchestrator
