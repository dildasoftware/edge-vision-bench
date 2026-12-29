"""Exponential backoff (plan §2.2: 0.5 s -> 8 s cap, ±20 % jitter)."""

from __future__ import annotations

import random
from typing import Any

import pytest

from edgevision.pipeline.backoff import ExponentialBackoff


def test_sequence_without_jitter_doubles_up_to_the_cap() -> None:
    backoff = ExponentialBackoff(base_s=0.5, cap_s=8.0, jitter=0.0)
    assert [backoff.next_delay() for _ in range(6)] == [0.5, 1.0, 2.0, 4.0, 8.0, 8.0]
    assert backoff.attempt == 6


def test_reset_starts_again_from_base() -> None:
    backoff = ExponentialBackoff(jitter=0.0)
    for _ in range(3):
        backoff.next_delay()
    backoff.reset()
    assert backoff.attempt == 0
    assert backoff.next_delay() == 0.5


def test_jitter_stays_within_twenty_percent() -> None:
    backoff = ExponentialBackoff(base_s=0.5, cap_s=8.0, jitter=0.2, rng=random.Random(42))
    for attempt in range(1000):
        expected = min(8.0, 0.5 * 2.0**attempt)
        delay = backoff.next_delay()
        assert expected * 0.8 <= delay <= expected * 1.2


def test_same_seed_gives_same_sequence() -> None:
    first = ExponentialBackoff(rng=random.Random(7))
    second = ExponentialBackoff(rng=random.Random(7))
    assert [first.next_delay() for _ in range(10)] == [second.next_delay() for _ in range(10)]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"base_s": 0.0},
        {"base_s": 2.0, "cap_s": 1.0},
        {"factor": 0.5},
        {"jitter": 1.0},
        {"jitter": -0.1},
    ],
)
def test_invalid_parameters_are_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"require|must"):
        ExponentialBackoff(**kwargs)
