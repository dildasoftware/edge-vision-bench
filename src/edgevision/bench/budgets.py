"""Budget contract: measured numbers against agreed limits (REQ-PERF-002, REQ-PERF-003).

``configs/budgets.yaml`` holds the limits. A limit left ``null`` is reported as UNSET, never as
a pass: the latency budget is fixed with the owner after the first measurement on the target
laptop (plan S5).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from edgevision.domain.errors import ConfigError

Status = Literal["pass", "fail", "unset", "no-data"]


class Budgets(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    detect_e2e_p95_ms: float | None = Field(None, gt=0)
    model_p90_ms: float | None = Field(None, gt=0)
    max_map_drop_points: float | None = Field(1.5, gt=0)
    fp32_map_tolerance_points: float | None = Field(1.0, gt=0)
    published_map50_95: dict[str, float] = Field(default_factory=dict)  # head -> published value


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    status: Status
    value: float | None
    limit: float | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_budgets(path: Path) -> Budgets:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return Budgets.model_validate(data)
    except FileNotFoundError as exc:
        raise ConfigError(f"budgets file not found: {path}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"invalid budgets file {path}: {exc}") from exc


def _upper(name: str, value: float | None, limit: float | None, detail: str) -> Check:
    if limit is None:
        return Check(name, "unset", value, None, detail + " (limit not set yet)")
    if value is None:
        return Check(name, "no-data", None, limit, detail + " (not measured)")
    return Check(name, "pass" if value <= limit else "fail", value, limit, detail)


def evaluate(summary: dict[str, Any], budgets: Budgets) -> list[Check]:
    """`summary` is the report summary (see `bench.report.summarise`)."""
    checks: list[Check] = []
    for key, variant in summary.get("variants", {}).items():
        micro = variant.get("micro") or {}
        live = variant.get("live") or {}
        checks.append(
            _upper(
                f"{key}: model p90", micro.get("p90_ms"), budgets.model_p90_ms, "micro benchmark"
            )
        )
        checks.append(
            _upper(
                f"{key}: detect e2e p95",
                live.get("detect_e2e_p95_ms"),
                budgets.detect_e2e_p95_ms,
                "live pipeline",
            )
        )
    for name, acc in summary.get("accuracy", {}).items():
        drop = acc.get("map_drop_points")
        if drop is not None:
            checks.append(
                _upper(
                    f"{name}: mAP drop vs FP32", drop, budgets.max_map_drop_points, "REQ-PERF-003"
                )
            )
        published = budgets.published_map50_95.get(acc.get("head", ""))
        if acc.get("precision") == "fp32" and published is not None:
            gap = abs(acc["map50_95_points"] - published)
            checks.append(
                _upper(
                    f"{name}: |mAP - published {published}|",
                    round(gap, 2),
                    budgets.fp32_map_tolerance_points,
                    "pipeline correctness",
                )
            )
    return checks
