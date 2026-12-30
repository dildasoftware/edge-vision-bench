"""Benchmark plan validation and the ABAB run order (plan S5)."""

from __future__ import annotations

from pathlib import Path

import pytest

from edgevision.bench.plan import BenchmarkPlan, abab_schedule, load_plan
from edgevision.domain.errors import ConfigError

REPO = Path(__file__).resolve().parents[2]


def plan(**overrides: object) -> BenchmarkPlan:
    data: dict[str, object] = {
        "name": "t",
        "variants": [
            {"name": "a", "model": "a.onnx"},
            {"name": "b", "model": "b.onnx", "baseline": "a"},
        ],
    }
    data.update(overrides)
    return BenchmarkPlan.model_validate(data)


def test_defaults_follow_the_protocol() -> None:
    p = plan()
    assert (p.runs_per_variant, p.min_samples, p.min_seconds, p.warmup_calls) == (5, 1024, 60, 50)
    assert p.modes == ["micro", "offline", "live"]
    assert p.threads == [None]
    assert not p.quick


@pytest.mark.req("REQ-REP-001")
def test_schedule_interleaves_variants_abab() -> None:
    units = abab_schedule(plan(modes=["micro"], runs_per_variant=3))
    assert [u.variant for u in units] == ["a", "b", "a", "b", "a", "b"]
    assert [u.repetition for u in units] == [0, 0, 1, 1, 2, 2]
    assert [u.order for u in units] == list(range(6))


def test_schedule_crosses_threads_inside_each_repetition() -> None:
    units = abab_schedule(plan(modes=["micro", "live"], runs_per_variant=2, threads=[1, 4]))
    assert len(units) == 2 * 2 * 2 * 2
    first = [(u.mode, u.repetition, u.threads, u.variant) for u in units[:4]]
    assert first == [("micro", 0, 1, "a"), ("micro", 0, 1, "b"), ("micro", 0, 4, "a"),
                     ("micro", 0, 4, "b")]  # fmt: skip
    assert {u.mode for u in units[8:]} == {"live"}
    assert units[0].key == "a@1t"
    assert plan(threads=[None]).threads == [None]
    assert abab_schedule(plan(modes=["micro"], runs_per_variant=1))[0].key == "a@default"


def test_quick_version_shrinks_limits_and_keeps_the_rest() -> None:
    p = plan(
        pipeline={"source": "images:x?limit=500", "frames": 500, "live_fps": 12.5},
        accuracy={"images": "imgs", "annotations": "ann.json"},
    )
    q = p.quick_version()
    assert q.quick
    assert (q.runs_per_variant, q.min_samples, q.min_seconds, q.cooldown_s) == (2, 32, 0, 0)
    assert q.pipeline.frames == 64
    assert q.pipeline.live_fps == 12.5  # regression: a rebuilt PipelineSpec reset it to 30
    assert q.pipeline.source == "images:x?limit=500"
    assert q.accuracy is not None
    assert q.accuracy.max_images == 50
    assert q.variants == p.variants


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"variants": [{"name": "a", "model": "x"}, {"name": "a", "model": "y"}]}, "unique"),
        ({"variants": [{"name": "a", "model": "x", "baseline": "zz"}]}, "unknown baseline"),
        ({"threads": []}, "at least one"),
        ({"modes": ["gpu"]}, "modes"),
        ({"runs_per_variant": 0}, "runs_per_variant"),
        ({"surprise": 1}, "surprise"),
    ],
)
def test_invalid_plans_are_rejected(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        plan(**overrides)


def test_load_plan_reports_problems_as_config_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_plan(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML"):
        load_plan(bad)
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("name: x\nvariants: []\nruns_per_variant: -1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid benchmark plan"):
        load_plan(invalid)


@pytest.mark.parametrize(
    "name",
    [
        "bench_cpu.yaml",
        "bench_cpu_threads.yaml",
        "bench_cpu_mixed.yaml",
        "bench_smoke_coco128.yaml",
    ],
)
def test_committed_plans_load(name: str) -> None:
    p = load_plan(REPO / "configs" / name)
    assert p.variants
    baselines = {v.baseline for v in p.variants} - {None}
    assert baselines <= {v.name for v in p.variants}


def test_official_plan_meets_the_acceptance_criteria() -> None:
    """Plan S5: >= 5 runs per variant, >= 1,024 samples and >= 60 s per run."""
    p = load_plan(REPO / "configs" / "bench_cpu.yaml")
    assert p.runs_per_variant >= 5
    assert p.min_samples >= 1024
    assert p.min_seconds >= 60
    assert p.budgets == Path("configs/budgets.yaml")
