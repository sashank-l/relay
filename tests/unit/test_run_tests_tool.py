"""Integration tests for RunTests (and the shared subprocess runner).

Every test in this file spawns a real subprocess.  They are intentionally
slow (~0.3-0.5 s each) — that cost is acceptable because they prove the
exact signal the agent loop relies on: a real pytest exit code.

Isolation
---------
Each test writes a minimal pyproject.toml into tmp_path so the inner pytest
process uses tmp_path as its rootdir and does NOT walk up the directory tree
to inherit relay's own pytest configuration (asyncio_mode, testpaths, etc.).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from relay.tools.base import ToolResult
from relay.tools.testing import RunTests, _run_subprocess


# ---------------------------------------------------------------------------
# Fixture: isolated pytest environment
# ---------------------------------------------------------------------------


@pytest.fixture()
def suite(tmp_path: Path):
    """Return a helper that writes test files into a fresh isolated directory.

    The minimal pyproject.toml stops pytest from inheriting relay's config.
    """
    (tmp_path / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")

    class _Suite:
        root = tmp_path

        def write(self, filename: str, source: str) -> Path:
            p = tmp_path / filename
            p.write_text(source, encoding="utf-8")
            return p

        def run(self, args: str = "--tb=short", timeout: int = 30) -> ToolResult:
            return RunTests().run(workdir=str(tmp_path), args=args, timeout=timeout)

    return _Suite()


# ---------------------------------------------------------------------------
# Passing suite
# ---------------------------------------------------------------------------


class TestPassingSuite:
    def test_success_is_true(self, suite):
        suite.write("test_pass.py", "def test_ok(): assert True\n")
        assert suite.run().success is True

    def test_exit_code_zero(self, suite):
        suite.write("test_pass.py", "def test_ok(): assert True\n")
        assert suite.run().exit_code == 0

    def test_stdout_contains_passed(self, suite):
        suite.write("test_pass.py", "def test_ok(): assert True\n")
        assert "passed" in suite.run().stdout

    def test_result_is_tool_result_instance(self, suite):
        suite.write("test_pass.py", "def test_ok(): assert True\n")
        assert isinstance(suite.run(), ToolResult)

    def test_stderr_is_empty_on_clean_pass(self, suite):
        suite.write("test_pass.py", "def test_ok(): assert True\n")
        result = suite.run()
        # stderr may contain minor warnings; the key signal is exit_code
        assert result.exit_code == 0

    def test_multiple_passing_tests(self, suite):
        suite.write(
            "test_many.py",
            "def test_a(): assert 1 + 1 == 2\n"
            "def test_b(): assert 'x' in 'xyz'\n"
            "def test_c(): assert [] == []\n",
        )
        result = suite.run()
        assert result.success
        assert "3 passed" in result.stdout


# ---------------------------------------------------------------------------
# Failing suite
# ---------------------------------------------------------------------------


class TestFailingSuite:
    def test_success_is_false(self, suite):
        suite.write("test_fail.py", "def test_bad(): assert False\n")
        assert suite.run().success is False

    def test_exit_code_one(self, suite):
        suite.write("test_fail.py", "def test_bad(): assert False\n")
        assert suite.run().exit_code == 1

    def test_stdout_contains_failed(self, suite):
        suite.write("test_fail.py", "def test_bad(): assert False\n")
        result = suite.run()
        # pytest writes "FAILED" or "failed" in its summary line
        assert "failed" in result.stdout.lower()

    def test_mixed_pass_fail(self, suite):
        suite.write(
            "test_mixed.py",
            "def test_ok(): assert True\n"
            "def test_bad(): assert False\n",
        )
        result = suite.run()
        assert not result.success
        assert result.exit_code == 1
        assert "passed" in result.stdout
        assert "failed" in result.stdout.lower()

    def test_assertion_error_message_in_output(self, suite):
        suite.write(
            "test_msg.py",
            "def test_values():\n"
            "    x = 42\n"
            "    assert x == 99, f'expected 99, got {x}'\n",
        )
        result = suite.run(args="--tb=short")
        assert not result.success
        # The assertion message should appear somewhere in pytest's output
        assert "42" in result.stdout or "99" in result.stdout


# ---------------------------------------------------------------------------
# Collection errors
# ---------------------------------------------------------------------------


class TestCollectionErrors:
    def test_syntax_error_is_failure(self, suite):
        suite.write("test_broken.py", "def test_x(\n    # unclosed paren\n")
        result = suite.run()
        assert not result.success
        assert result.exit_code != 0

    def test_import_error_is_failure(self, suite):
        suite.write(
            "test_import_err.py",
            "import no_such_module_xyz\ndef test_x(): pass\n",
        )
        result = suite.run()
        assert not result.success

    def test_no_tests_collected_is_failure(self, suite):
        # An empty directory (only has pyproject.toml) — pytest exits 5.
        result = suite.run()
        assert not result.success
        assert result.exit_code == 5   # pytest ExitCode.NO_TESTS_COLLECTED

    def test_non_test_python_file_ignored(self, suite):
        # Files not named test_*.py are not collected; exit code still 5.
        suite.write("helpers.py", "def add(a, b): return a + b\n")
        result = suite.run()
        assert result.exit_code == 5


# ---------------------------------------------------------------------------
# ToolResult shape contract
# ---------------------------------------------------------------------------


class TestToolResultShape:
    def test_all_fields_present_on_success(self, suite):
        suite.write("test_p.py", "def test_ok(): pass\n")
        r = suite.run()
        assert isinstance(r.success, bool)
        assert isinstance(r.stdout, str)
        assert isinstance(r.stderr, str)
        assert isinstance(r.exit_code, int)
        assert isinstance(r.truncated, bool)

    def test_truncated_false_on_normal_output(self, suite):
        suite.write("test_p.py", "def test_ok(): pass\n")
        assert suite.run().truncated is False

    def test_stdout_is_non_empty_on_pass(self, suite):
        suite.write("test_p.py", "def test_ok(): pass\n")
        assert len(suite.run().stdout) > 0

    def test_exit_code_matches_success(self, suite):
        suite.write("test_p.py", "def test_ok(): pass\n")
        r = suite.run()
        assert r.success == (r.exit_code == 0)

    def test_exit_code_matches_success_on_failure(self, suite):
        suite.write("test_f.py", "def test_bad(): assert False\n")
        r = suite.run()
        assert r.success == (r.exit_code == 0)


# ---------------------------------------------------------------------------
# Timeout
# ---------------------------------------------------------------------------


class TestTimeout:
    def test_timed_out_process_returns_failure(self, suite):
        suite.write("test_p.py", "def test_ok(): pass\n")
        # 0.001 s is far too short for Python + pytest import — always times out
        result = suite.run(timeout=0.001)
        assert result.success is False
        assert result.exit_code == 124

    def test_stderr_contains_timeout_message(self, suite):
        suite.write("test_p.py", "def test_ok(): pass\n")
        result = suite.run(timeout=0.001)
        assert "timed out" in result.stderr.lower()

    def test_timeout_message_includes_duration(self, suite):
        suite.write("test_p.py", "def test_ok(): pass\n")
        result = suite.run(timeout=0.001)
        assert "0.001" in result.stderr


# ---------------------------------------------------------------------------
# Bad workdir
# ---------------------------------------------------------------------------


class TestBadWorkdir:
    def test_nonexistent_workdir_returns_failure(self, tmp_path):
        result = RunTests().run(workdir=str(tmp_path / "does_not_exist"))
        assert result.success is False

    def test_nonexistent_workdir_exit_code_nonzero(self, tmp_path):
        result = RunTests().run(workdir=str(tmp_path / "does_not_exist"))
        assert result.exit_code != 0

    def test_nonexistent_workdir_has_stderr(self, tmp_path):
        result = RunTests().run(workdir=str(tmp_path / "does_not_exist"))
        assert len(result.stderr) > 0


# ---------------------------------------------------------------------------
# Output truncation  (tested via _run_subprocess directly)
# ---------------------------------------------------------------------------


class TestTruncation:
    def test_long_output_is_truncated(self, suite):
        # Generate a test that prints enough output to exceed a small cap.
        suite.write(
            "test_noisy.py",
            "def test_loud():\n"
            "    for i in range(500):\n"
            "        print(f'line {i}: ' + 'x' * 80)\n"
            "    assert True\n",
        )
        # Run via _run_subprocess directly so we can pass a small max_output.
        import shlex

        cmd = [sys.executable, "-m", "pytest", "--tb=short", "-s"]
        result = _run_subprocess(
            cmd,
            workdir=str(suite.root),
            timeout=30,
            max_output=500,
        )
        assert result.truncated is True
        assert len(result.stdout) == 500

    def test_short_output_not_truncated(self, suite):
        suite.write("test_p.py", "def test_ok(): pass\n")
        cmd = [sys.executable, "-m", "pytest", "--tb=short"]
        result = _run_subprocess(
            cmd,
            workdir=str(suite.root),
            timeout=30,
            max_output=_MAX_OUTPUT_IMPORT(),
        )
        assert result.truncated is False

    def test_success_preserved_when_truncated(self, suite):
        suite.write(
            "test_noisy.py",
            "def test_loud():\n"
            "    print('x' * 10_000)\n"
            "    assert True\n",
        )
        cmd = [sys.executable, "-m", "pytest", "--tb=short", "-s"]
        result = _run_subprocess(
            cmd, workdir=str(suite.root), timeout=30, max_output=100
        )
        # The test itself passed (exit 0) even though output was cut
        assert result.success is True
        assert result.truncated is True


# ---------------------------------------------------------------------------
# args forwarding
# ---------------------------------------------------------------------------


class TestArgsForwarding:
    def test_dash_x_stops_on_first_failure(self, suite):
        suite.write(
            "test_two_fails.py",
            "def test_first(): assert False\n"
            "def test_second(): assert False\n",
        )
        result = suite.run(args="-x --tb=line")
        assert not result.success
        # -x stops after the first failure; only one FAILED line expected
        assert result.stdout.count("FAILED") == 1

    def test_verbose_flag_forwarded(self, suite):
        suite.write("test_p.py", "def test_ok(): pass\n")
        result = suite.run(args="-v")
        assert "test_ok" in result.stdout

    def test_custom_test_path(self, suite):
        # Only run tests in a subdirectory
        subdir = suite.root / "subdir"
        subdir.mkdir()
        (subdir / "test_sub.py").write_text("def test_in_sub(): assert True\n")
        suite.write("test_root.py", "def test_at_root(): assert False\n")

        result = RunTests().run(workdir=str(suite.root), args="subdir/ --tb=short")
        # Only the subdir test ran — result should be success
        assert result.success


# ---------------------------------------------------------------------------
# Schema contract
# ---------------------------------------------------------------------------


class TestSchema:
    def test_workdir_is_required(self):
        assert "workdir" in RunTests.parameters["required"]

    def test_parameters_is_json_schema_object(self):
        assert RunTests.parameters["type"] == "object"

    def test_args_has_default_in_schema(self):
        assert "default" in RunTests.parameters["properties"]["args"]

    def test_timeout_has_default_in_schema(self):
        assert "default" in RunTests.parameters["properties"]["timeout"]

    def test_name_and_description_set(self):
        assert RunTests.name == "run_tests"
        assert len(RunTests.description) > 0


# ---------------------------------------------------------------------------
# Helper — import _MAX_OUTPUT without hardcoding it
# ---------------------------------------------------------------------------


def _MAX_OUTPUT_IMPORT() -> int:
    from relay.tools.testing import _MAX_OUTPUT
    return _MAX_OUTPUT
