"""Clocks (plan §2.1, principle 4: no module reads the time directly)."""

from __future__ import annotations

import threading
import time

_NS_PER_S = 1_000_000_000


class MonotonicClock:
    """Real clock backed by `time.perf_counter_ns` (monotonic, high resolution)."""

    def now_ns(self) -> int:
        return time.perf_counter_ns()

    def sleep_until_ns(self, deadline_ns: int) -> None:
        """Sleep until `deadline_ns`; returns immediately if the deadline has passed."""
        while True:
            remaining = deadline_ns - time.perf_counter_ns()
            if remaining <= 0:
                return
            time.sleep(remaining / _NS_PER_S)


class FakeClock:
    """Deterministic clock for tests. `sleep_until_ns` jumps time forward instead of waiting."""

    def __init__(self, start_ns: int = _NS_PER_S) -> None:
        if start_ns <= 0:
            raise ValueError("start_ns must be positive (0 means 'not stamped' in FrameTrace)")
        self._now = start_ns
        self._lock = threading.Lock()

    def now_ns(self) -> int:
        with self._lock:
            return self._now

    def advance(self, delta_ns: int) -> None:
        if delta_ns < 0:
            raise ValueError("a monotonic clock cannot go backwards")
        with self._lock:
            self._now += delta_ns

    def sleep_until_ns(self, deadline_ns: int) -> None:
        with self._lock:
            self._now = max(self._now, deadline_ns)
