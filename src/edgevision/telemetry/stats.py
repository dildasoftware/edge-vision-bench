"""Latency statistics (plan §2.3; benchmark protocol in docs/PLAN.md, Sprint 5).

Percentiles use NumPy's default linear interpolation. The speed-up confidence interval is a
percentile bootstrap of the ratio of medians.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class LatencySummary:
    """Summary of latency samples (same unit as the input, usually milliseconds)."""

    count: int
    mean: float
    p50: float
    p95: float
    p99: float
    min: float
    max: float


@dataclass(frozen=True, slots=True)
class RatioCI:
    """Point estimate and confidence interval of median(numerator) / median(denominator)."""

    point: float
    low: float
    high: float
    confidence: float

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high


def _as_samples(samples: npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    array = np.asarray(samples, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return array


def summarize(samples: npt.ArrayLike) -> LatencySummary:
    """Return count, mean, p50/p95/p99, min and max of the samples."""
    array = _as_samples(samples, "samples")
    p50, p95, p99 = np.percentile(array, [50.0, 95.0, 99.0])
    return LatencySummary(
        count=int(array.size),
        mean=float(array.mean()),
        p50=float(p50),
        p95=float(p95),
        p99=float(p99),
        min=float(array.min()),
        max=float(array.max()),
    )


def bootstrap_ci(
    numerator: npt.ArrayLike,
    denominator: npt.ArrayLike,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
    chunk_size: int = 256,
) -> RatioCI:
    """Percentile-bootstrap CI for median(numerator) / median(denominator).

    Used for speed-ups such as median(FP32 latency) / median(INT8 latency). Resampling is done in
    chunks so memory stays bounded for large sample sets. The same seed gives the same result.
    """
    a = _as_samples(numerator, "numerator")
    b = _as_samples(denominator, "denominator")
    if a.size < 2 or b.size < 2:
        raise ValueError("each sample set needs at least two values")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    if n_resamples < 100:
        raise ValueError("n_resamples must be at least 100")
    if np.median(b) <= 0:
        raise ValueError("the denominator median must be positive")

    rng = np.random.default_rng(seed)
    ratios = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, chunk_size):
        k = min(chunk_size, n_resamples - start)
        resampled_a = a[rng.integers(0, a.size, size=(k, a.size))]
        resampled_b = b[rng.integers(0, b.size, size=(k, b.size))]
        ratios[start : start + k] = np.median(resampled_a, axis=1) / np.median(resampled_b, axis=1)

    alpha = 1.0 - confidence
    low, high = np.quantile(ratios, [alpha / 2.0, 1.0 - alpha / 2.0])
    return RatioCI(
        point=float(np.median(a) / np.median(b)),
        low=float(low),
        high=float(high),
        confidence=confidence,
    )
