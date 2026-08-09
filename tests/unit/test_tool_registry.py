"""Unit tests for ToolRegistry and the fake tool contract.

Tests are grouped by concern:
  - ToolResult contract (the shape callers depend on)
  - Tool ABC enforcement (bad subclasses rejected at class-definition time)
  - ToolRegistry operations (register, get, call, schemas, introspection)
  - FakeReadFile behaviour
  - FakeRunCommand behaviour
  - Registry + fakes working together (the integration seam)
"""

from __future__ import annotations

import pytest

from relay.tools.base import Tool, ToolResult, UnknownToolError
from relay.tools.registry import ToolRegistry
from tests.fakes.tools import FakeReadFile, FakeRunCommand


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_registry(*tools: Tool) -> ToolRegistry:
    r = ToolRegistry()
    for t in tools:
        r.register(t)
    return r


# ---------------------------------------------------------------------------
# ToolResult contract
# ---------------------------------------------------------------------------


class TestToolResult:
    def test_success_fields_present(self):
        r = ToolResult(success=True, stdout="hello", data={"k": "v"})
        assert r.success is True
        assert r.stdout == "hello"
        assert r.data == {"k": "v"}
        assert r.stderr == ""
        assert r.exit_code == 0
        assert r.truncated is False

    def test_failure_fields_present(self):
        r = ToolResult(success=False, stderr="oops", exit_code=1)
        assert r.success is False
        assert r.exit_code == 1
        assert r.truncated is False

    def test_truncated_flag(self):
        r = ToolResult(success=True, stdout="...", truncated=True)
        assert r.truncated is True

    def test_data_accepts_any_type(self):
        assert ToolResult(success=True, data=42).data == 42
        assert ToolResult(success=True, data=["a", "b"]).data == ["a", "b"]
        assert ToolResult(success=True, data=None).data is None


# ---------------------------------------------------------------------------
# Tool ABC enforcement
# ---------------------------------------------------------------------------


class TestToolABC:
    def test_missing_name_raises_at_definition(self):
        with pytest.raises(TypeError, match="name"):
            class BadTool(Tool):
                description = "has description but no name"
                def run(self, **kwargs): ...  # type: ignore[override]

    def test_missing_description_raises_at_definition(self):
        with pytest.raises(TypeError, match="description"):
            class BadTool(Tool):
                name = "bad_tool"
                def run(self, **kwargs): ...  # type: ignore[override]

    def test_abstract_intermediate_class_is_exempt(self):
        """An abstract subclass that leaves run() abstract must not be rejected."""
        from abc import abstractmethod

        class GroupBase(Tool):
            # name/description deliberately absent — still abstract
            @abstractmethod
            def run(self, **kwargs): ...  # type: ignore[override]

        # If we get here without TypeError, the test passes.

    def test_valid_concrete_tool_accepted(self):
        class GoodTool(Tool):
            name = "good_tool"
            description = "A well-formed tool."
            def run(self, **kwargs) -> ToolResult:  # type: ignore[override]
                return ToolResult(success=True)

        t = GoodTool()
        assert t.name == "good_tool"

    def test_default_parameters_schema(self):
        class MinimalTool(Tool):
            name = "minimal"
            description = "Minimal tool."
            def run(self, **kwargs) -> ToolResult:  # type: ignore[override]
                return ToolResult(success=True)

        assert MinimalTool.parameters["type"] == "object"
        assert "properties" in MinimalTool.parameters


# ---------------------------------------------------------------------------
# UnknownToolError
# ---------------------------------------------------------------------------


class TestUnknownToolError:
    def test_is_key_error(self):
        err = UnknownToolError("missing_tool")
        assert isinstance(err, KeyError)

    def test_carries_name(self):
        err = UnknownToolError("missing_tool")
        assert err.name == "missing_tool"

    def test_message_contains_name(self):
        err = UnknownToolError("missing_tool")
        assert "missing_tool" in str(err)


# ---------------------------------------------------------------------------
# ToolRegistry — registration
# ---------------------------------------------------------------------------


class TestRegistryRegistration:
    def test_register_single_tool(self):
        r = ToolRegistry()
        r.register(FakeReadFile())
        assert "read_file" in r

    def test_register_multiple_tools(self):
        r = make_registry(FakeReadFile(), FakeRunCommand())
        assert len(r) == 2

    def test_duplicate_name_raises(self):
        r = ToolRegistry()
        r.register(FakeReadFile())
        with pytest.raises(ValueError, match="already registered"):
            r.register(FakeReadFile())

    def test_replace_overwrites_silently(self):
        r = ToolRegistry()
        r.register(FakeReadFile(canned={"a.py": "old"}))
        r.replace(FakeReadFile(canned={"a.py": "new"}))
        result = r.call("read_file", path="a.py")
        assert result.stdout == "new"

    def test_empty_registry_has_zero_length(self):
        assert len(ToolRegistry()) == 0


# ---------------------------------------------------------------------------
# ToolRegistry — lookup
# ---------------------------------------------------------------------------


class TestRegistryLookup:
    def test_get_returns_correct_tool(self):
        r = make_registry(FakeReadFile())
        tool = r.get("read_file")
        assert tool.name == "read_file"

    def test_get_unknown_raises_unknown_tool_error(self):
        r = ToolRegistry()
        with pytest.raises(UnknownToolError) as exc_info:
            r.get("nonexistent")
        assert exc_info.value.name == "nonexistent"

    def test_contains_true_for_registered(self):
        r = make_registry(FakeReadFile())
        assert "read_file" in r

    def test_contains_false_for_unregistered(self):
        r = ToolRegistry()
        assert "read_file" not in r

    def test_names_sorted(self):
        r = make_registry(FakeRunCommand(), FakeReadFile())
        assert r.names == ["read_file", "run_command"]

    def test_iter_yields_all_tools(self):
        r = make_registry(FakeReadFile(), FakeRunCommand())
        names = {t.name for t in r}
        assert names == {"read_file", "run_command"}

    def test_repr_contains_names(self):
        r = make_registry(FakeReadFile())
        assert "read_file" in repr(r)


# ---------------------------------------------------------------------------
# ToolRegistry — dispatch
# ---------------------------------------------------------------------------


class TestRegistryCall:
    def test_call_dispatches_to_tool(self):
        r = make_registry(FakeReadFile(canned={"main.py": "print('hi')"}))
        result = r.call("read_file", path="main.py")
        assert result.success is True
        assert result.stdout == "print('hi')"

    def test_call_unknown_tool_raises(self):
        r = ToolRegistry()
        with pytest.raises(UnknownToolError):
            r.call("nonexistent")

    def test_call_result_is_tool_result_instance(self):
        r = make_registry(FakeRunCommand())
        result = r.call("run_command", command="echo hi")
        assert isinstance(result, ToolResult)


# ---------------------------------------------------------------------------
# ToolRegistry — schemas
# ---------------------------------------------------------------------------


class TestRegistrySchemas:
    def test_schemas_length_matches_registered_tools(self):
        r = make_registry(FakeReadFile(), FakeRunCommand())
        assert len(r.schemas()) == 2

    def test_schema_has_required_keys(self):
        r = make_registry(FakeReadFile())
        schema = r.schemas()[0]
        assert "name" in schema
        assert "description" in schema
        assert "input_schema" in schema

    def test_schema_name_matches_tool_name(self):
        r = make_registry(FakeReadFile())
        assert r.schemas()[0]["name"] == "read_file"

    def test_schema_input_schema_is_json_schema_object(self):
        r = make_registry(FakeReadFile())
        input_schema = r.schemas()[0]["input_schema"]
        assert input_schema["type"] == "object"
        assert "properties" in input_schema

    def test_empty_registry_returns_empty_schemas(self):
        assert ToolRegistry().schemas() == []


# ---------------------------------------------------------------------------
# FakeReadFile behaviour
# ---------------------------------------------------------------------------


class TestFakeReadFile:
    def test_hit_returns_success(self):
        fake = FakeReadFile(canned={"src/app.py": "x = 1"})
        result = fake.run(path="src/app.py")
        assert result.success is True
        assert result.stdout == "x = 1"
        assert result.data == "x = 1"

    def test_miss_returns_failure(self):
        fake = FakeReadFile()
        result = fake.run(path="missing.py")
        assert result.success is False
        assert result.exit_code == 1
        assert "missing.py" in result.stderr

    def test_records_calls_in_order(self):
        fake = FakeReadFile(canned={"a.py": "", "b.py": ""})
        fake.run(path="a.py")
        fake.run(path="b.py")
        fake.run(path="a.py")
        assert fake.calls == ["a.py", "b.py", "a.py"]

    def test_miss_still_recorded_in_calls(self):
        fake = FakeReadFile()
        fake.run(path="ghost.py")
        assert "ghost.py" in fake.calls

    def test_multiple_paths_independent(self):
        fake = FakeReadFile(canned={"x.py": "xxx", "y.py": "yyy"})
        assert fake.run(path="x.py").stdout == "xxx"
        assert fake.run(path="y.py").stdout == "yyy"

    def test_extra_kwargs_ignored(self):
        fake = FakeReadFile(canned={"f.py": "ok"})
        result = fake.run(path="f.py", encoding="utf-8")  # unexpected kwarg
        assert result.success is True

    def test_parameters_schema_declares_path(self):
        assert "path" in FakeReadFile.parameters["properties"]
        assert "path" in FakeReadFile.parameters["required"]


# ---------------------------------------------------------------------------
# FakeRunCommand behaviour
# ---------------------------------------------------------------------------


class TestFakeRunCommand:
    def test_hit_success(self):
        fake = FakeRunCommand(canned={"pytest": ("3 passed", 0)})
        result = fake.run(command="pytest")
        assert result.success is True
        assert result.stdout == "3 passed"
        assert result.exit_code == 0

    def test_hit_failure(self):
        fake = FakeRunCommand(canned={"bad_cmd": ("error text", 1)})
        result = fake.run(command="bad_cmd")
        assert result.success is False
        assert result.exit_code == 1
        assert result.stdout == "error text"

    def test_miss_returns_default(self):
        default = ToolResult(success=True, stdout="default output")
        fake = FakeRunCommand(default=default)
        result = fake.run(command="anything")
        assert result.stdout == "default output"

    def test_default_is_success_when_unset(self):
        fake = FakeRunCommand()
        result = fake.run(command="unknown")
        assert result.success is True

    def test_records_calls_in_order(self):
        fake = FakeRunCommand(canned={"a": ("", 0), "b": ("", 0)})
        fake.run(command="a")
        fake.run(command="b")
        fake.run(command="a")
        assert fake.calls == ["a", "b", "a"]

    def test_miss_still_recorded(self):
        fake = FakeRunCommand()
        fake.run(command="mystery")
        assert "mystery" in fake.calls

    def test_extra_kwargs_ignored(self):
        fake = FakeRunCommand(canned={"ls": ("file.txt", 0)})
        result = fake.run(command="ls", workdir="/tmp")
        assert result.success is True

    def test_parameters_schema_declares_command(self):
        assert "command" in FakeRunCommand.parameters["properties"]
        assert "command" in FakeRunCommand.parameters["required"]

    def test_parameters_schema_declares_workdir(self):
        assert "workdir" in FakeRunCommand.parameters["properties"]


# ---------------------------------------------------------------------------
# Registry + fakes end-to-end seam
# ---------------------------------------------------------------------------


class TestRegistryWithFakes:
    def test_orchestrator_pattern(self):
        """Simulate what the ACT phase does: look up tool by name, call with args dict."""
        fake_read = FakeReadFile(canned={"config.py": "DEBUG = True"})
        fake_run = FakeRunCommand(canned={"pytest -x": ("1 passed", 0)})
        registry = make_registry(fake_read, fake_run)

        # ACT phase unpacks a ToolCall's args dict
        read_result = registry.call("read_file", **{"path": "config.py"})
        run_result = registry.call("run_command", **{"command": "pytest -x"})

        assert read_result.success and read_result.data == "DEBUG = True"
        assert run_result.success and run_result.stdout == "1 passed"

    def test_call_log_survives_registry_dispatch(self):
        """The fake's call log is updated even when called through the registry."""
        fake = FakeReadFile(canned={"a.py": "x"})
        registry = make_registry(fake)
        registry.call("read_file", path="a.py")
        assert fake.calls == ["a.py"]

    def test_schemas_include_fake_tool_properties(self):
        registry = make_registry(FakeReadFile(), FakeRunCommand())
        schemas = registry.schemas()
        names = {s["name"] for s in schemas}
        assert names == {"read_file", "run_command"}
        for s in schemas:
            assert s["input_schema"]["type"] == "object"

    def test_replace_fake_mid_test(self):
        """registry.replace() lets a test swap one fake for another."""
        registry = make_registry(FakeReadFile(canned={"f.py": "v1"}))
        assert registry.call("read_file", path="f.py").stdout == "v1"

        registry.replace(FakeReadFile(canned={"f.py": "v2"}))
        assert registry.call("read_file", path="f.py").stdout == "v2"
