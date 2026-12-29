"""Clocks (plan §2.1, principle 4)."""

from __future__ import annotations

import time

import pytest

from edgevision.core.clock import FakeClock, MonotonicClock
from edgevision.ports.interfaces import Clock


def test_both_clocks_satisfy_the_clock_port() -> None:
    assert isinstance(MonotonicClock(), Clock)
    assert isinstance(FakeClock(), Clock)


def test_fake_clock_starts_positive_advances_and_jumps_on_sleep() -> None:
    clock = FakeClock(start_ns=5)
    assert clock.now_ns() == 5
    clock.advance(10)
    assert clock.now_ns() == 15
    clock.sleep_until_ns(100)
    assert clock.now_ns() == 100
    clock.sleep_until_ns(50)  # a past deadline does not move time backwards
    assert clock.now_ns() == 100


def test_fake_clock_rejects_non_positive_start_and_negative_advance() -> None:
    with pytest.raises(ValueError, match="positive"):
        FakeClock(start_ns=0)
    with pytest.raises(ValueError, match="backwards"):
        FakeClock().advance(-1)


def test_monotonic_clock_is_positive_increasing_and_sleeps_until_deadline() -> None:
    clock = MonotonicClock()
    start = clock.now_ns()
    assert start > 0
    clock.sleep_until_ns(start + 20_000_000)  # 20 ms
    assert clock.now_ns() - start >= 20_000_000
    before = time.perf_counter_ns()
    clock.sleep_until_ns(start)  # already passed: returns immediately
    assert time.perf_counter_ns() - before < 5_000_000
