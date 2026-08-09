"""relay session — manage saved agent sessions (list, resume, delete)."""

import typer

app = typer.Typer()


@app.command("list")
def list_sessions() -> None:
    """List saved sessions."""
    # TODO: load from checkpoint store


@app.command("resume")
def resume(session_id: str = typer.Argument(...)) -> None:
    """Resume an interrupted session."""
    # TODO: wire to Orchestrator.resume()


@app.command("delete")
def delete(session_id: str = typer.Argument(...)) -> None:
    """Delete a saved session."""
    # TODO: remove checkpoint files
