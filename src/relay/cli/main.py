"""CLI entry point — `relay` command."""

import typer

from relay.cli.commands import run, session

app = typer.Typer(
    name="relay",
    help="Production-grade coding agent.",
    no_args_is_help=True,
)

app.add_typer(run.app, name="run")
app.add_typer(session.app, name="session")


@app.callback()
def main() -> None:
    """relay — Level 4 coding agent."""


if __name__ == "__main__":
    app()
