"""Smoke tests: the package imports and the CLI answers."""

from __future__ import annotations

import importlib.metadata

import pytest

import edgevision
from edgevision.cli import EXIT_OK, EXIT_USAGE, main


def test_version_matches_distribution_metadata() -> None:
    assert edgevision.__version__ == importlib.metadata.version("edge-vision-bench")


def test_cli_version_command_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["version"]) == EXIT_OK
    assert capsys.readouterr().out.strip() == f"edgevision {edgevision.__version__}"


def test_cli_without_command_prints_help_and_returns_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([]) == EXIT_USAGE
    assert "usage: edgevision" in capsys.readouterr().out
