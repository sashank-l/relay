"""Base interface that every tool must implement.

Design constraints
------------------
* ``ToolResult`` is the single return type for every tool call — callers never
  inspect free-text blobs, only structured fields.
* ``Tool`` subclasses declare their input schema via ``parameters`` so the
  registry can build the ``tools=`` list for model API calls without
  inspecting Python signatures.
* ``name`` and ``description`` are ``ClassVar`` so ``@dataclass`` subclasses
  do not treat them as instance fields.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class ToolResult:
    """Structured return value from every tool invocation.

    Attributes
    ----------
    success:
        True when the operation completed without error (exit_code == 0 for
        shell tools; operation-specific for others).
    stdout:
        Primary text output — file contents, command stdout, search hits, etc.
    stderr:
        Error / diagnostic text.  May be non-empty even when ``success=True``
        (e.g. compiler warnings alongside a passing build).
    exit_code:
        Process exit code for shell-based tools; 0 for non-shell tools that
        succeed.  Always non-zero when ``success=False``.
    data:
        Optional structured payload (dict, list, …) for tools whose output is
        machine-readable.  Prefer this over parsing ``stdout`` in the
        orchestrator.
    truncated:
        True when ``stdout`` or ``stderr`` was cut to fit the context window.
        Callers that need the full output should re-invoke with narrower scope.
    """

    success: bool
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    data: Any = None
    truncated: bool = False


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class UnknownToolError(KeyError):
    """Raised by ``ToolRegistry.get`` / ``.call`` for unregistered tool names."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"No tool registered with name {name!r}")


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class Tool(ABC):
    """Contract every tool must satisfy.

    Class variables
    ---------------
    name:
        Unique identifier used as the lookup key in ``ToolRegistry``.
        Must be snake_case to match the name sent by the model in tool-call
        responses.
    description:
        One-sentence description shown to the model in the ``tools=`` list.
    parameters:
        JSON Schema object describing the tool's input arguments.  Used by
        ``ToolRegistry.schemas()`` to build the API payload.  Override in each
        concrete tool with the actual property definitions.
    """

    name: ClassVar[str]
    description: ClassVar[str]
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # Skip validation for intermediate abstract classes (e.g. a shared
        # base for all file tools that still leaves `run` abstract).
        if inspect.isabstract(cls):
            return
        if not getattr(cls, "name", ""):
            raise TypeError(
                f"{cls.__name__} must define a non-empty 'name' class variable"
            )
        if not getattr(cls, "description", ""):
            raise TypeError(
                f"{cls.__name__} must define a non-empty 'description' class variable"
            )

    @abstractmethod
    def run(self, **kwargs: Any) -> ToolResult:
        """Execute the tool and return a structured result.

        All arguments arrive as keyword arguments so the registry can dispatch
        from an arbitrary ``dict`` without knowing each tool's signature.
        """
