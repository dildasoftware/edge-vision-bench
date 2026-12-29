"""Latency statistics and bootstrap confidence intervals."""

from __future__ import annotations

import math

import numpy as np
import pytest

from edgevision.telemetry.stats import bootstrap_ci, summarize


def test_summarize_matches_numpy_linear_percentiles() -> None:
    summary = summarize(np.arange(1, 101))
    assert summary.count == 100
    assert summary.mean == pytest.approx(50.5)
    assert summary.p50 == pytest.approx(50.5)
    assert summary.p95 == pytest.approx(95.05)
    assert summary.p99 == pytest.approx(99.01)
    assert (summary.min, summary.max) == (1.0, 100.0)


def test_summarize_rejects_empty_and_non_finite_samples() -> None:
    with pytest.raises(ValueError, match="empty"):
        summarize([])
    with pytest.raises(ValueError, match="NaN"):
        summarize([1.0, math.nan])


def _lognormal(median: float, size: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).lognormal(mean=math.log(median), sigma=0.2, size=size)


def test_bootstrap_ci_contains_the_true_ratio_of_medians() -> None:
    slow = _lognormal(20.0, 3000, seed=1)
    fast = _lognormal(10.0, 3000, seed=2)
    ci = bootstrap_ci(slow, fast, n_resamples=1000, seed=3)
    assert ci.contains(2.0)
    assert ci.low < ci.point < ci.high
    assert ci.high - ci.low < 0.1
    assert ci.confidence == 0.95


def test_bootstrap_ci_is_deterministic_for_a_seed() -> None:
    a = _lognormal(12.0, 500, seed=4)
    b = _lognormal(10.0, 500, seed=5)
    assert bootstrap_ci(a, b, seed=9) == bootstrap_ci(a, b, seed=9)


def test_bootstrap_ci_of_identical_samples_is_centred_on_one() -> None:
    # Two *independent* samples of the same distribution can legitimately give a 95 % CI that
    # misses 1.0 (that is what a 95 % interval does 5 % of the time), so the sanity check uses
    # the same sample on both sides: the point estimate is exactly 1 and the CI contains it.
    samples = _lognormal(10.0, 2000, seed=6)
    ci = bootstrap_ci(samples, samples, n_resamples=1000, seed=8)
    assert ci.point == 1.0
    assert ci.contains(1.0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"numerator": [1.0], "denominator": [1.0, 2.0]}, "at least two"),
        ({"numerator": [1.0, 2.0], "denominator": [1.0, 2.0], "confidence": 1.0}, "confidence"),
        ({"numerator": [1.0, 2.0], "denominator": [1.0, 2.0], "n_resamples": 10}, "n_resamples"),
        ({"numerator": [1.0, 2.0], "denominator": [0.0, 0.0]}, "positive"),
    ],
)
def test_bootstrap_ci_rejects_invalid_input(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        bootstrap_ci(**kwargs)  # type: ignore[arg-type]
