"""ToolRegistry — the single lookup and dispatch surface for all tools.

The orchestrator's ACT phase calls ``registry.call(name, **args)`` and
receives a ``ToolResult``.  It never imports individual tool classes directly,
which means any tool can be swapped or faked without touching orchestrator
code.

Usage
-----
    registry = ToolRegistry()
    registry.register(ReadFile())
    registry.register(RunCommand())

    result = registry.call("read_file", path="src/main.py")
    schemas = registry.schemas()   # passed as tools= to the model API
"""

from __future__ import annotations

from typing import Any, Iterator

from relay.tools.base import Tool, ToolResult, UnknownToolError


class ToolRegistry:
    """Stores tool instances and dispatches calls by name.

    Thread-safety: registration is not thread-safe; call ``register`` before
    spinning up concurrent workers.
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, tool: Tool) -> None:
        """Add *tool* to the registry.

        Raises
        ------
        ValueError
            If a tool with the same name is already registered.  Use
            ``registry[name] = tool`` (``__setitem__``) to overwrite
            explicitly.
        """
        if tool.name in self._tools:
            raise ValueError(
                f"A tool named {tool.name!r} is already registered. "
                "Use registry.replace(tool) to overwrite it intentionally."
            )
        self._tools[tool.name] = tool

    def replace(self, tool: Tool) -> None:
        """Register *tool*, overwriting any existing tool with the same name.

        Intended for test setup where a fake replaces a real tool.
        """
        self._tools[tool.name] = tool

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get(self, name: str) -> Tool:
        """Return the tool registered as *name*.

        Raises
        ------
        UnknownToolError
            If no tool with *name* has been registered.
        """
        try:
            return self._tools[name]
        except KeyError:
            raise UnknownToolError(name)

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def call(self, name: str, **kwargs: Any) -> ToolResult:
        """Look up *name* and invoke it with *kwargs*.

        This is the primary entry point for the orchestrator's ACT phase.
        The model returns a tool name and an argument dict; the caller
        unpacks the dict and passes it here::

            result = registry.call(tool_call.tool, **tool_call.args)

        Raises
        ------
        UnknownToolError
            If *name* is not registered.
        """
        return self.get(name).run(**kwargs)

    # ------------------------------------------------------------------
    # Schema export — used to build the ``tools=`` list for the model API
    # ------------------------------------------------------------------

    def schemas(self) -> list[dict[str, Any]]:
        """Return an Anthropic-compatible tool schema list for all registered tools.

        Each entry has the shape::

            {
                "name": "read_file",
                "description": "Read the full contents of a file.",
                "input_schema": { "type": "object", "properties": { ... } }
            }

        LiteLLM normalises this format for OpenAI and other providers
        automatically, so the registry always emits the Anthropic shape.
        """
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }
            for tool in self._tools.values()
        ]

    # ------------------------------------------------------------------
    # Convenience / introspection
    # ------------------------------------------------------------------

    @property
    def names(self) -> list[str]:
        """Sorted list of registered tool names."""
        return sorted(self._tools)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def __repr__(self) -> str:
        return f"ToolRegistry({self.names})"
