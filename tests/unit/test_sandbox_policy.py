"""Unit tests for sandbox safety policy."""

import pytest

from relay.sandbox.policy import check, is_destructive


def test_rm_rf_is_destructive():
    assert is_destructive("rm -rf /tmp/foo")


def test_normal_command_is_safe():
    assert not is_destructive("pytest --tb=short")


def test_destructive_blocked_in_auto_apply():
    with pytest.raises(PermissionError):
        check("rm -rf .", auto_apply=True)


def test_destructive_returns_false_without_auto_apply():
    assert check("rm -rf .", auto_apply=False) is False
