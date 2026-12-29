"""Benchmark plan and the ABAB run order (plan Experiment B).

Each variant is a model file, optionally crossed with several ONNX Runtime thread counts. Runs
are interleaved (A B A B ... for two variants, round-robin for more), so warm-up and thermal
drift spread over all variants instead of penalising whichever runs last. ``quick`` shrinks every
limit for a dry run; such results are labelled as not valid benchmarks.

Modes: ``micro`` (session.run only), ``offline`` (whole pipeline, every frame) and ``live``
(whole pipeline, source paced at ``pipeline.live_fps``, stale frames dropped).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from edgevision.domain.errors import ConfigError

Mode = Literal["micro", "offline", "live"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class VariantSpec(_Strict):
    name: str
    model: Path
    baseline: str | None = None  # name of the FP32 variant this one is compared with


class PipelineSpec(_Strict):
    source: str = "synthetic:?n_frames=1024"
    frames: int = Field(1024, gt=0)
    live_fps: float = Field(30.0, gt=0)


class AccuracySpec(_Strict):
    images: Path
    annotations: Path
    max_images: int | None = Field(None, gt=0)


def _default_threads() -> list[int | None]:
    return [None]


def _default_modes() -> list[Mode]:
    return ["micro", "offline", "live"]


class BenchmarkPlan(_Strict):
    name: str
    provider: Literal["cpu", "cuda", "auto"] = "cpu"
    threads: list[int | None] = Field(default_factory=_default_threads)
    runs_per_variant: int = Field(5, gt=0)
    warmup_calls: int = Field(50, ge=0)
    min_samples: int = Field(1024, gt=0)
    min_seconds: float = Field(60.0, ge=0)
    cooldown_s: float = Field(60.0, ge=0)
    modes: list[Mode] = Field(default_factory=_default_modes)
    variants: list[VariantSpec]
    pipeline: PipelineSpec = PipelineSpec()
    accuracy: AccuracySpec | None = None
    budgets: Path | None = None
    quick: bool = False

    @model_validator(mode="after")
    def _check(self) -> BenchmarkPlan:
        names = [v.name for v in self.variants]
        if len(set(names)) != len(names):
            raise ValueError("variant names must be unique")
        for variant in self.variants:
            if variant.baseline is not None and variant.baseline not in names:
                raise ValueError(f"{variant.name}: unknown baseline {variant.baseline!r}")
        if not self.threads:
            raise ValueError("threads must list at least one value (null = default)")
        return self

    def quick_version(self) -> BenchmarkPlan:
        """Tiny limits for a dry run of the whole tool chain."""
        return self.model_copy(
            update={
                "runs_per_variant": min(self.runs_per_variant, 2),
                "warmup_calls": min(self.warmup_calls, 5),
                "min_samples": 32,
                "min_seconds": 0.0,
                "cooldown_s": 0.0,
                "pipeline": self.pipeline.model_copy(
                    update={"frames": min(self.pipeline.frames, 64)}
                ),
                "accuracy": (
                    None
                    if self.accuracy is None
                    else self.accuracy.model_copy(
                        update={"max_images": self.accuracy.max_images or 50}
                    )
                ),
                "quick": True,
            }
        )


@dataclass(frozen=True, slots=True)
class RunUnit:
    """One measured run: a variant at a thread count, in one mode, the n-th repetition."""

    order: int
    variant: str
    model: Path
    threads: int | None
    mode: Mode
    repetition: int

    @property
    def key(self) -> str:
        threads = "default" if self.threads is None else f"{self.threads}t"
        return f"{self.variant}@{threads}"


def abab_schedule(plan: BenchmarkPlan) -> list[RunUnit]:
    """Interleave variants within each repetition: A B A B ... (round-robin for > 2)."""
    units: list[RunUnit] = []
    for mode in plan.modes:
        for repetition in range(plan.runs_per_variant):
            for threads in plan.threads:
                for variant in plan.variants:
                    units.append(
                        RunUnit(len(units), variant.name, variant.model, threads, mode, repetition)
                    )
    return units


def load_plan(path: Path) -> BenchmarkPlan:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"benchmark plan not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"benchmark plan is not valid YAML: {exc}") from exc
    try:
        return BenchmarkPlan.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"invalid benchmark plan {path}:\n{exc}") from exc
