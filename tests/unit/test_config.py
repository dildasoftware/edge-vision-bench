"""Configuration loading and precedence (plan §2.3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from edgevision.config import AppConfig, load_config, parse_override
from edgevision.domain.errors import ConfigError

ROOT = Path(__file__).resolve().parents[2]


def test_shipped_default_config_is_valid() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    assert cfg.source.mode == "live"
    assert cfg.detector.kind == "onnx"
    assert (cfg.detector.conf_threshold, cfg.detector.iou_threshold, cfg.detector.max_det) == (
        0.25,
        0.5,
        1000,
    )
    assert cfg.supervisor.stuck_read_factor == 3.0


def test_precedence_defaults_then_file_then_overrides(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("source:\n  read_timeout_s: 2.0\n  mode: offline\n", encoding="utf-8")
    cfg = load_config(path, ["source.read_timeout_s=7", "detector.kind=fake"])
    assert cfg.source.read_timeout_s == 7.0  # override beats file
    assert cfg.source.mode == "offline"  # file beats default
    assert cfg.source.open_timeout_s == 5.0  # default


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (["source.colour=red"], "source.colour"),
        (["source.mode=sometimes"], "source.mode"),
        (["source.read_timeout_s=-1"], "read_timeout_s"),
        (["detector.model_path=null"], "model_path is required"),
        (["source.reconnect_base_s=5", "source.reconnect_cap_s=1"], "reconnect_cap_s"),
    ],
)
def test_invalid_values_are_rejected_with_the_key_in_the_message(
    overrides: list[str], match: str
) -> None:
    with pytest.raises(ConfigError, match=match):
        load_config(None, overrides)


@pytest.mark.parametrize("bad", ["no-equals", "=value", "a..b=1", "a=[unclosed"])
def test_malformed_overrides(bad: str) -> None:
    with pytest.raises(ConfigError):
        parse_override(bad)


def test_override_values_are_yaml_scalars() -> None:
    assert parse_override("a.b=3") == (["a", "b"], 3)
    assert parse_override("a=null") == (["a"], None)
    assert parse_override('a="rtsp://h:1/x?y=1"') == (["a"], "rtsp://h:1/x?y=1")
    assert parse_override("a=") == (["a"], None)


def test_file_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("source: [1, 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(bad)
    scalar = tmp_path / "scalar.yaml"
    scalar.write_text("42\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(scalar)
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    assert load_config(empty) == AppConfig()


def test_override_into_a_scalar_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("source: 5\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="not a section"):
        load_config(path, ["source.mode=live"])


def test_sha256_identifies_the_effective_configuration() -> None:
    a = load_config(None, ["detector.kind=fake"])
    b = load_config(None, ["detector.kind=fake"])
    c = load_config(None, ["detector.kind=fake", "source.read_timeout_s=6"])
    assert a.sha256() == b.sha256() != c.sha256()
    assert len(a.sha256()) == 64
