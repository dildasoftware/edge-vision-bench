"""Budget contract (REQ-PERF-002, REQ-PERF-003)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from edgevision.bench.budgets import Budgets, evaluate, load_budgets
from edgevision.domain.errors import ConfigError

REPO = Path(__file__).resolve().parents[2]


def summary(**accuracy: dict[str, Any]) -> dict[str, Any]:
    return {
        "variants": {
            "fp32@4t": {"micro": {"p90_ms": 40.0}, "live": {"detect_e2e_p95_ms": 55.0}},
            "int8@4t": {"micro": {"p90_ms": 30.0}},
        },
        "accuracy": accuracy,
    }


def by_name(checks: list[Any]) -> dict[str, Any]:
    return {c.name: c for c in checks}


@pytest.mark.req("REQ-PERF-002")
def test_unset_limits_are_never_reported_as_a_pass() -> None:
    checks = by_name(evaluate(summary(), Budgets()))
    assert checks["fp32@4t: model p90"].status == "unset"
    assert checks["fp32@4t: detect e2e p95"].status == "unset"
    assert checks["fp32@4t: detect e2e p95"].value == 55.0


@pytest.mark.req("REQ-PERF-002")
def test_latency_limits_pass_fail_and_no_data() -> None:
    checks = by_name(evaluate(summary(), Budgets(detect_e2e_p95_ms=50, model_p90_ms=35)))
    assert checks["fp32@4t: detect e2e p95"].status == "fail"
    assert checks["fp32@4t: model p90"].status == "fail"
    assert checks["int8@4t: model p90"].status == "pass"
    assert checks["int8@4t: detect e2e p95"].status == "no-data"  # no live run for int8


@pytest.mark.req("REQ-PERF-003")
def test_map_drop_and_published_tolerance() -> None:
    acc = {
        "fp32": {"map50_95_points": 40.5, "precision": "fp32", "head": "end2end",
                 "map_drop_points": None},
        "int8": {"map50_95_points": 38.8, "precision": "int8", "head": "end2end",
                 "map_drop_points": 1.7},
    }  # fmt: skip
    budgets = Budgets(published_map50_95={"end2end": 40.1})
    checks = by_name(evaluate(summary(**acc), budgets))
    assert checks["int8: mAP drop vs FP32"].status == "fail"
    assert checks["fp32: |mAP - published 40.1|"].status == "pass"
    assert checks["fp32: |mAP - published 40.1|"].value == pytest.approx(0.4)
    assert not any("published" in name for name in checks if name.startswith("int8"))


def test_committed_budgets_file() -> None:
    budgets = load_budgets(REPO / "configs" / "budgets.yaml")
    # Fixed with the owner after the first measurement on the target laptop (plan S5).
    assert budgets.detect_e2e_p95_ms is None
    assert budgets.model_p90_ms is None
    assert budgets.max_map_drop_points == 1.5
    assert budgets.published_map50_95 == {"raw": 40.9, "end2end": 40.1}


def test_bad_budget_files(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_budgets(tmp_path / "nope.yaml")
    bad = tmp_path / "b.yaml"
    bad.write_text("detect_e2e_p95_ms: -3\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid budgets"):
        load_budgets(bad)
    empty = tmp_path / "e.yaml"
    empty.write_text("", encoding="utf-8")
    assert load_budgets(empty) == Budgets()
