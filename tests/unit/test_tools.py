"""Unit tests for the tool layer."""

from relay.tools.files import EditFile, ReadFile, WriteFile


def test_write_then_read(tmp_path):
    path = str(tmp_path / "hello.txt")
    WriteFile().run(path=path, content="hello")
    result = ReadFile().run(path=path)
    assert result.success
    assert result.data == "hello"


def test_read_missing_file():
    result = ReadFile().run(path="/nonexistent/path.txt")
    assert not result.success


def test_make_diff():
    diff = EditFile.make_diff("foo\n", "bar\n", "test.txt")
    assert "-foo" in diff
    assert "+bar" in diff
