"""Textual TUI — rich interactive view for agent progress."""

from textual.app import App, ComposeResult
from textual.widgets import Footer, Header, Log


class RelayApp(App):
    """Interactive TUI for relay agent sessions."""

    TITLE = "relay"
    SUB_TITLE = "coding agent"

    def compose(self) -> ComposeResult:
        yield Header()
        yield Log(id="log")
        yield Footer()
