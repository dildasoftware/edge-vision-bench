"""Smoke tests: the package imports and the CLI answers."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

import numpy as np
import pytest
from tiny_onnx import write_manifest, yolo_like_model

import edgevision
from edgevision.cli import EXIT_INTEGRITY, EXIT_OK, EXIT_USAGE, main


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


@pytest.mark.req("REQ-SEC-002")
def test_cli_verify_model_reports_ok_and_tampering(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = yolo_like_model(tmp_path / "m.onnx", np.zeros((1, 6, 4), dtype=np.float32))
    write_manifest(model, head="raw", class_names=["a", "b"])
    assert main(["verify-model", str(model)]) == EXIT_OK
    assert capsys.readouterr().out.startswith("OK m.onnx sha256=")

    data = bytearray(model.read_bytes())
    data[-1] ^= 0xFF
    model.write_bytes(bytes(data))
    assert main(["verify-model", str(model), "--manifest", str(tmp_path / "manifest.json")]) == (
        EXIT_INTEGRITY
    )
    assert "FAIL" in capsys.readouterr().err
